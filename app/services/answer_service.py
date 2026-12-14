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
from app.core.tenancy import corpus_version
from app.schemas.chat import ChatResponse
from app.services.tenant_service import DEFAULT_TENANT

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

    async def answer(
        self,
        question: str,
        conversation_id: str | None = None,
        *,
        tenant_id: str = DEFAULT_TENANT,
    ) -> ChatResponse:
        normalized = question.strip()
        thread_id = conversation_id or str(uuid.uuid4())
        lock = self.state.thread_locks.setdefault(
            (tenant_id, thread_id), asyncio.Lock()
        )

        # The lock covers the whole turn, not just the model call: history must
        # be read after the previous turn is persisted, or two concurrent turns
        # would both answer against stale context.
        async with lock:
            cached, history = await self._prepare(
                normalized, thread_id, tenant_id
            )
            if cached is not None:
                return cached

            started = time.perf_counter()
            try:
                result = await self.graph.ainvoke(
                    {
                        "tenant_id": tenant_id,
                        "question": normalized,
                        "history": history,
                    },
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
            await self._persist(
                thread_id, normalized, response, result, history, tenant_id
            )
            return response

    async def answer_events(
        self,
        question: str,
        conversation_id: str | None = None,
        *,
        tenant_id: str = DEFAULT_TENANT,
    ) -> AsyncIterator[dict]:
        """Stream pipeline stages, then one final verified answer.

        Answer tokens are deliberately not streamed before the grounding gate:
        this product must not display text the gate has not verified yet.
        """
        normalized = question.strip()
        thread_id = conversation_id or str(uuid.uuid4())
        lock = self.state.thread_locks.setdefault(
            (tenant_id, thread_id), asyncio.Lock()
        )

        async with lock:
            try:
                cached, history = await self._prepare(
                    normalized, thread_id, tenant_id
                )
            except CompanyAIError as exc:
                yield {"type": "error", "code": exc.code, "message": exc.message}
                return
            if cached is not None:
                yield {"type": "final", "data": cached.model_dump()}
                return

            started = time.perf_counter()
            merged: dict = {}
            try:
                async for update in self.graph.astream(
                    {
                        "tenant_id": tenant_id,
                        "question": normalized,
                        "history": history,
                    },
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
            await self._persist(
                thread_id, normalized, response, merged, history, tenant_id
            )
            yield {"type": "final", "data": response.model_dump()}

    async def _prepare(
        self,
        question: str,
        thread_id: str,
        tenant_id: str,
    ) -> tuple[ChatResponse | None, list[dict[str, str]]]:
        await asyncio.to_thread(
            self.conversations.ensure,
            thread_id,
            question,
            tenant_id=tenant_id,
        )
        history = await asyncio.to_thread(
            self.conversations.load_history,
            thread_id,
            self.settings.history_turns,
            self.settings.history_token_budget,
            tenant_id=tenant_id,
        )
        cache_key = self._cache_key(question, tenant_id, history)
        cached = self.state.answer_cache.get(cache_key)
        if cached is None:
            return None, history

        response = cached.model_copy(update={"conversation_id": thread_id})
        await asyncio.to_thread(
            self.conversations.add_turn,
            thread_id,
            question,
            response,
            tenant_id=tenant_id,
        )
        return response, history

    def _cache_key(
        self,
        question: str,
        tenant_id: str,
        history: list[dict[str, str]],
    ) -> tuple[str, str, int, str]:
        history_digest = hashlib.sha256(
            json.dumps(history, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        return (
            tenant_id,
            hashlib.sha256(question.lower().encode()).hexdigest(),
            corpus_version(self.state, tenant_id),
            history_digest,
        )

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
        tenant_id: str,
    ) -> None:
        await asyncio.to_thread(
            self.conversations.add_turn,
            thread_id,
            question,
            response,
            tenant_id=tenant_id,
        )
        self.state.answer_cache[self._cache_key(question, tenant_id, history)] = (
            response
        )
        self.log.info(
            "answered",
            thread_id=thread_id,
            tenant_id=tenant_id,
            grounded=response.grounded,
            citations=len(response.citations),
            rewritten=bool(result.get("rewritten", False)),
            latency_ms=response.latency_ms,
        )
