from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

from app.core.logging import get_logger
from app.retrieval.base import SearchHit


class Reranker(Protocol):
    """Reorder candidate hits for a query. Must not invent or drop documents."""

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]: ...


class NoopReranker:
    """Default: preserve the fused order."""

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        return hits[:top_k]


class CrossEncoderReranker:
    """Local ONNX cross-encoder (fastembed), no provider key or per-token cost.

    The model is loaded lazily because the first run downloads ~80 MB. A failed
    load or a malformed score list falls back to the fused order: reranking is a
    quality improvement, not a correctness gate, so it must never fail a query.
    """

    def __init__(
        self,
        model_name: str,
        cache_dir: Path,
        model: Any | None = None,
    ):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self._model = model
        self._lock = threading.Lock()
        self.log = get_logger("reranker")

    def _ensure_model(self) -> Any:
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.log.info(
                "loading_reranker_model",
                model=self.model_name,
                cache_dir=str(self.cache_dir),
            )
            self._model = TextCrossEncoder(
                model_name=self.model_name,
                cache_dir=str(self.cache_dir),
            )
        return self._model

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        if not hits:
            return []
        try:
            with self._lock:
                model = self._ensure_model()
                scores = [float(score) for score in model.rerank(query, [h.content for h in hits])]
        except Exception as exc:  # noqa: BLE001 - reranking must never fail retrieval
            self.log.warning("rerank_failed", error=str(exc), model=self.model_name)
            return hits[:top_k]

        if len(scores) != len(hits):
            self.log.warning(
                "rerank_score_mismatch", scores=len(scores), hits=len(hits)
            )
            return hits[:top_k]

        ranked = sorted(zip(hits, scores, strict=True), key=lambda pair: pair[1], reverse=True)
        return [replace(hit, score=score) for hit, score in ranked[:top_k]]


def build_reranker(settings) -> Reranker:
    if not settings.rerank_enabled:
        return NoopReranker()
    return CrossEncoderReranker(
        model_name=settings.rerank_model,
        cache_dir=settings.rerank_cache_dir,
    )
