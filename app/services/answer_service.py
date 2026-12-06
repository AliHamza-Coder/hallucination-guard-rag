from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid

from app.core.config import Settings
from app.core.errors import CompanyAIError
from app.core.logging import get_logger
from app.schemas.chat import ChatResponse


class AnswerService:
    def __init__(self, state, graph, conversations, settings: Settings):
        self.state = state
        self.graph = graph
        self.conversations = conversations
        self.settings = settings
        self.log = get_logger("answer")

    async def answer(self, question: str, conversation_id: str | None = None) -> ChatResponse:
        normalized = question.strip()
        thread_id = conversation_id or str(uuid.uuid4())
        lock = self.state.thread_locks.setdefault(thread_id, asyncio.Lock())

        # The lock covers the whole turn, not just the model call: history must
        # be read after the previous turn is persisted, or two concurrent turns
        # would both answer against stale context.
        async with lock:
            await asyncio.to_thread(self.conversations.ensure, thread_id, normalized)
            history = await asyncio.to_thread(
                self.conversations.load_history,
                thread_id,
                self.settings.history_turns,
                self.settings.history_token_budget,
            )
            history_digest = hashlib.sha256(
                json.dumps(history, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
            cache_key = (
                hashlib.sha256(normalized.lower().encode()).hexdigest(),
                self.state.corpus_version,
                history_digest,
            )

            cached = self.state.answer_cache.get(cache_key)
            if cached is not None:
                response = cached.model_copy(update={"conversation_id": thread_id})
                await asyncio.to_thread(
                    self.conversations.add_turn, thread_id, normalized, response
                )
                return response

            started = time.perf_counter()
            try:
                result = await self.graph.ainvoke(
                    {"question": normalized, "history": history},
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
            await asyncio.to_thread(
                self.conversations.add_turn, thread_id, normalized, response
            )
            self.state.answer_cache[cache_key] = response
            self.log.info(
                "answered",
                thread_id=thread_id,
                grounded=response.grounded,
                citations=len(response.citations),
                rewritten=bool(result.get("rewritten", False)),
                latency_ms=latency_ms,
            )
            return response
