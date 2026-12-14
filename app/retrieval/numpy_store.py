from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from app.retrieval.base import SearchHit, VectorRow
from app.retrieval.sqlite_common import (
    connect,
    delete_fts,
    ensure_common_tables,
    fts_search,
    load_hits,
    sync_fts,
)


class NumpyCosineStore:
    """Fallback exact cosine scan over chunk BLOBs, plus FTS5 keyword search."""

    def __init__(self, db_path: str | Path, dim: int):
        self.dim = dim
        self._lock = threading.Lock()
        self._conn = connect(db_path)
        ensure_common_tables(self._conn)

    def sync_document(
        self,
        document_id: str,
        desired_chunk_ids: Sequence[str],
        additions: Sequence[VectorRow],
    ) -> None:
        with self._lock:
            sync_fts(
                self._conn,
                document_id,
                desired_chunk_ids,
                {row.chunk_id: row.content for row in additions},
            )
            self._conn.commit()

    def delete_document(self, document_id: str) -> None:
        with self._lock:
            delete_fts(self._conn, document_id)

    def search(
        self, vector: Sequence[float], k: int, tenant_id: str = "default"
    ) -> list[SearchHit]:
        query = np.asarray(vector, dtype=np.float32)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.id, c.embedding
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE d.status = 'ready' AND d.tenant_id = ?
                """,
                (tenant_id,),
            ).fetchall()
        if not rows:
            return []
        ids = [row[0] for row in rows]
        matrix = np.vstack(
            [np.frombuffer(row[1], dtype=np.float32) for row in rows]
        )
        norms = np.linalg.norm(matrix, axis=1) * (np.linalg.norm(query) or 1.0)
        sims = (matrix @ query) / np.where(norms == 0, 1.0, norms)
        order = np.argsort(-sims)[:k]
        top_ids = [ids[i] for i in order]
        scores = {ids[i]: float(sims[i]) for i in order}
        with self._lock:
            hits = load_hits(
                self._conn, top_ids, scores, tenant_id=tenant_id
            )
            self._conn.commit()
            return hits

    def keyword_search(
        self, query: str, k: int, tenant_id: str = "default"
    ) -> list[SearchHit]:
        with self._lock:
            rows = fts_search(self._conn, query, k, tenant_id=tenant_id)
            hits = load_hits(
                self._conn,
                [r[0] for r in rows],
                dict(rows),
                tenant_id=tenant_id,
            )
            self._conn.commit()
            return hits

    def stats(self) -> dict:
        with self._lock:
            return {
                "backend": "numpy",
                "vectors": self._conn.execute(
                    "SELECT count(*) FROM chunks"
                ).fetchone()[0],
                "keywords": self._conn.execute(
                    "SELECT count(*) FROM chunks_fts"
                ).fetchone()[0],
            }
