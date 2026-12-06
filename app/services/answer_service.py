from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid

from app.core.config import Settings
from app.core.errors import CompanyAIError
from app.core.logging import get_logger
from app.db.models import Conversation, Message
from app.schemas.chat import ChatResponse


class AnswerService:
    def __init__(self, state, graph, session_factory, settings: Settings):
        self.state = state
        self.graph = graph
        self.session_factory = session_factory
        self.settings = settings
        self.log = get_logger("answer")

    async def answer(self, question: str, conversation_id: str | None = None) -> ChatResponse:
        normalized = question.strip()
        cache_key = (
            hashlib.sha256(normalized.lower().encode()).hexdigest(),
            self.state.corpus_version,
        )
        cached = self.state.answer_cache.get(cache_key)
        if cached is not None:
            return cached.model_copy(
                update={"conversation_id": conversation_id or cached.conversation_id}
            )

        thread_id = conversation_id or str(uuid.uuid4())
        lock = self.state.thread_locks.setdefault(thread_id, asyncio.Lock())
        async with lock:
            cached = self.state.answer_cache.get(cache_key)
            if cached is not None:
                return cached.model_copy(update={"conversation_id": thread_id})

            started = time.perf_counter()
            await asyncio.to_thread(self._ensure_conversation, thread_id, normalized)
            try:
                result = await self.graph.ainvoke(
                    {"question": normalized},
                    {
                        "configurable": {"thread_id": thread_id},
                        "recursion_limit": 8,
                    },
                )
            except CompanyAIError:
                raise
            except Exception as exc:  # noqa: BLE001
                self.log.error("graph_failed", error=str(exc), thread_id=thread_id)
                raise CompanyAIError(
                    "upstream_unavailable",
                    "The answer service is temporarily unavailable",
                    503,
                ) from exc

            latency_ms = int((time.perf_counter() - started) * 1000)
            response = ChatResponse(
                conversation_id=thread_id,
                answer=result.get("answer", ""),
                citations=result.get("citations", []),
                grounded=bool(result.get("grounded", False)),
                latency_ms=latency_ms,
            )
            await asyncio.to_thread(self._persist, thread_id, normalized, response)
            self.state.answer_cache[cache_key] = response
            self.log.info(
                "answered",
                thread_id=thread_id,
                grounded=response.grounded,
                citations=len(response.citations),
                latency_ms=latency_ms,
            )
            return response

    def _ensure_conversation(self, conversation_id: str, question: str) -> None:
        with self.session_factory() as session:
            if session.get(Conversation, conversation_id) is None:
                session.add(Conversation(id=conversation_id, title=question[:120]))
                session.commit()

    def _persist(self, conversation_id: str, question: str, response: ChatResponse) -> None:
        with self.session_factory() as session:
            session.add(
                Message(
                    conversation_id=conversation_id,
                    role="user",
                    content=question,
                )
            )
            session.add(
                Message(
                    conversation_id=conversation_id,
                    role="assistant",
                    content=response.answer,
                    sources_json=json.dumps([c.model_dump() for c in response.citations]),
                    grounded=response.grounded,
                    latency_ms=response.latency_ms,
                )
            )
            session.commit()
