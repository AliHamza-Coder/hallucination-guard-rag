from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from openai import OpenAI

from app.core.config import Settings
from app.core.errors import CompanyAIError
from app.core.logging import get_logger


class Embedder(Protocol):
    """Anything that turns text into fixed-size dense vectors."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def embed_one(self, text: str) -> list[float]: ...


class OpenAIEmbedder:
    def __init__(self, settings: Settings, client: OpenAI | None = None):
        self.settings = settings
        self.client = client or OpenAI(
            api_key=settings.openai_api_key, max_retries=0, timeout=30.0
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), 100):
            batch = texts[start : start + 100]
            out.extend(self._embed_batch(batch))
        return out

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                response = self.client.embeddings.create(
                    model=self.settings.embedding_model,
                    input=batch,
                    dimensions=self.settings.embedding_dim,
                )
                return [item.embedding for item in response.data]
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.5 * (2**attempt))
        raise last_exc  # type: ignore[misc]


class LocalEmbedder:
    """CPU embeddings through fastembed (ONNX), no provider key or per-token cost.

    The model is loaded lazily and inferred under a lock because the underlying
    ONNX session is not guaranteed to be thread-safe. Vectors are L2-normalized
    so cosine and L2 ranking agree; sqlite-vec uses L2.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.Lock()
        self._model: Any = None
        self.log = get_logger("embeddings")

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with self._lock:
            model = self._ensure_model()
            vectors = [np.asarray(v, dtype=np.float32) for v in model.embed(texts)]
        return [self._normalize(vector) for vector in vectors]

    def embed_one(self, text: str) -> list[float]:
        with self._lock:
            model = self._ensure_model()
            try:
                vector = next(iter(model.query_embed([text])))
            except AttributeError:  # very old fastembed, or model without prefixes
                vector = next(iter(model.embed([text])))
        return self._normalize(np.asarray(vector, dtype=np.float32))

    def _ensure_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            cache_dir = str(self.settings.embedding_cache_dir)
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            self.log.info(
                "loading_local_embedding_model",
                model=self.settings.embedding_model,
                cache_dir=cache_dir,
            )
            started = time.perf_counter()
            self._model = TextEmbedding(
                model_name=self.settings.embedding_model,
                cache_dir=cache_dir,
            )
            self.log.info(
                "local_embedding_model_loaded",
                model=self.settings.embedding_model,
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
        return self._model

    def _normalize(self, vector: np.ndarray) -> list[float]:
        expected = self.settings.embedding_dim
        if vector.shape[0] != expected:
            raise CompanyAIError(
                "embedding_dim_mismatch",
                (
                    f"Embedding model returned {vector.shape[0]} dimensions but "
                    f"EMBEDDING_DIM={expected}; set EMBEDDING_DIM to match "
                    f"{self.settings.embedding_model}"
                ),
                500,
            )
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector = vector / norm
        return vector.astype(np.float32).tolist()


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_backend == "openai":
        return OpenAIEmbedder(settings)
    return LocalEmbedder(settings)
