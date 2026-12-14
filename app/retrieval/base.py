from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass
class SearchHit:
    chunk_id: str
    document_id: str
    filename: str
    content: str
    score: float
    vector: list[float] | None = None


@dataclass
class VectorRow:
    chunk_id: str
    content: str
    embedding: list[float]


class VectorStore(Protocol):
    def sync_document(
        self,
        document_id: str,
        desired_chunk_ids: Sequence[str],
        additions: Sequence[VectorRow],
    ) -> None: ...

    def delete_document(self, document_id: str) -> None: ...

    def search(
        self, vector: Sequence[float], k: int, tenant_id: str = "default"
    ) -> list[SearchHit]: ...

    def keyword_search(
        self, query: str, k: int, tenant_id: str = "default"
    ) -> list[SearchHit]: ...

    def stats(self) -> dict: ...
