from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from collections.abc import AsyncIterator

from app.core.config import Settings
from app.core.errors import CompanyAIError
from app.core.logging import get_logger
from app.schemas.chat import ChatResponse

STAGE_BY_NODE = {
    "rewrite": "rewriting",
    "retrieve": "retrieving",
    "answer": "answering",
    "ground_check": "verifying",
    "no_answer": "refusing",
}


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
            cached, history = await self._prepare(normalized, thread_id)
            if cached is not None:
                return cached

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

            response = self._response(thread_id, result, started)
            await self._persist(thread_id, normalized, response, result, history)
            return response

    async def answer_events(
        self, question: str, conversation_id: str | None = None
    ) -> AsyncIterator[dict]:
        """Stream pipeline stages, then one final verified answer.

        Answer tokens are deliberately not streamed before the grounding gate:
        this product must not display text the gate has not verified yet.
        """
        normalized = question.strip()
        thread_id = conversation_id or str(uuid.uuid4())
        lock = self.state.thread_locks.setdefault(thread_id, asyncio.Lock())

        async with lock:
            cached, history = await self._prepare(normalized, thread_id)
            if cached is not None:
                yield {"type": "final", "data": cached.model_dump()}
                return

            started = time.perf_counter()
            merged: dict = {}
            try:
                async for update in self.graph.astream(
                    {"question": normalized, "history": history},
                    {
                        "configurable": {"thread_id": thread_id},
                        "recursion_limit": 8,
                    },
                    stream_mode="updates",
                ):
                    for node, values in update.items():
                        if isinstance(values, dict):
                            merged.update(values)
                        stage = STAGE_BY_NODE.get(node)
                        if stage:
                            yield {"type": "stage", "stage": stage}
            except CompanyAIError as exc:
                yield {"type": "error", "code": exc.code, "message": exc.message}
                return
            except Exception as exc:  # noqa: BLE001
                self.log.error("graph_failed", error=str(exc), thread_id=thread_id)
                yield {
                    "type": "error",
                    "code": "upstream_unavailable",
                    "message": "The answer service is temporarily unavailable",
                }
                return

            response = self._response(thread_id, merged, started)
            await self._persist(thread_id, normalized, response, merged, history)
            yield {"type": "final", "data": response.model_dump()}

    async def _prepare(
        self, question: str, thread_id: str
    ) -> tuple[ChatResponse | None, list[dict[str, str]]]:
        await asyncio.to_thread(self.conversations.ensure, thread_id, question)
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
            hashlib.sha256(question.lower().encode()).hexdigest(),
            self.state.corpus_version,
            history_digest,
        )
        cached = self.state.answer_cache.get(cache_key)
        if cached is None:
            return None, history

        response = cached.model_copy(update={"conversation_id": thread_id})
        await asyncio.to_thread(
            self.conversations.add_turn, thread_id, question, response
        )
        return response, history

    def _response(self, thread_id: str, result: dict, started: float) -> ChatResponse:
        latency_ms = int((time.perf_counter() - started) * 1000)
        return ChatResponse(
            conversation_id=thread_id,
            answer=result.get("answer", ""),
            citations=result.get("citations", []),
            grounded=bool(result.get("grounded", False)),
            latency_ms=latency_ms,
        )

    async def _persist(
        self,
        thread_id: str,
        question: str,
        response: ChatResponse,
        result: dict,
        history: list[dict[str, str]],
    ) -> None:
        await asyncio.to_thread(
            self.conversations.add_turn, thread_id, question, response
        )
        history_digest = hashlib.sha256(
            json.dumps(history, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        cache_key = (
            hashlib.sha256(question.lower().encode()).hexdigest(),
            self.state.corpus_version,
            history_digest,
        )
        self.state.answer_cache[cache_key] = response
        self.log.info(
            "answered",
            thread_id=thread_id,
            grounded=response.grounded,
            citations=len(response.citations),
            rewritten=bool(result.get("rewritten", False)),
            latency_ms=response.latency_ms,
        )
