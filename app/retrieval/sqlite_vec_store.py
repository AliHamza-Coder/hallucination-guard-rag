from __future__ import annotations

import re
import threading
from collections.abc import Sequence
from pathlib import Path

import sqlite_vec

from app.core.errors import CompanyAIError
from app.retrieval.base import SearchHit, VectorRow
from app.retrieval.sqlite_common import (
    connect,
    delete_fts,
    ensure_common_tables,
    fts_search,
    load_hits,
    sync_fts,
)


class SqliteVecStore:
    """Exact KNN through sqlite-vec, plus FTS5 keyword search."""

    def __init__(self, db_path: str | Path, dim: int):
        self.dim = dim
        self._lock = threading.Lock()
        self._conn = connect(db_path)
        self._conn.enable_load_extension(True)
        sqlite_vec.load(self._conn)
        self._conn.enable_load_extension(False)
        ensure_common_tables(self._conn)
        self._guard_existing_dim(dim)
        self._conn.execute(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec "
            f"USING vec0(chunk_id TEXT PRIMARY KEY, embedding FLOAT[{dim}])"
        )
        self._conn.commit()

    def _guard_existing_dim(self, dim: int) -> None:
        """Recreate an empty index on a dimension change; refuse to mix dims."""
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='chunks_vec'"
        ).fetchone()
        if not row or not row[0]:
            return
        match = re.search(r"FLOAT\[(\d+)\]", row[0])
        if not match or int(match.group(1)) == dim:
            return
        stored = self._conn.execute("SELECT count(*) FROM chunks_vec").fetchone()[0]
        if stored:
            raise CompanyAIError(
                "embedding_dim_mismatch",
                (
                    f"The vector index stores {match.group(1)}-dim vectors but "
                    f"EMBEDDING_DIM={dim}; delete data/app.db or re-index the corpus"
                ),
                500,
            )
        self._conn.execute("DROP TABLE chunks_vec")
        self._conn.commit()

    def sync_document(
        self,
        document_id: str,
        desired_chunk_ids: Sequence[str],
        additions: Sequence[VectorRow],
    ) -> None:
        with self._lock:
            try:
                desired = set(desired_chunk_ids)
                old = {
                    row[0]
                    for row in self._conn.execute(
                        "SELECT chunk_id FROM chunk_index_map WHERE document_id=?",
                        (document_id,),
                    )
                }
                for chunk_id in old - desired:
                    self._conn.execute(
                        "DELETE FROM chunks_vec WHERE chunk_id=?", (chunk_id,)
                    )
                for row in additions:
                    self._conn.execute(
                        "DELETE FROM chunks_vec WHERE chunk_id=?", (row.chunk_id,)
                    )
                    self._conn.execute(
                        "INSERT INTO chunks_vec(chunk_id, embedding) VALUES (?, ?)",
                        (row.chunk_id, sqlite_vec.serialize_float32(row.embedding)),
                    )
                sync_fts(
                    self._conn,
                    document_id,
                    desired_chunk_ids,
                    {row.chunk_id: row.content for row in additions},
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def delete_document(self, document_id: str) -> None:
        with self._lock:
            try:
                chunk_ids = [
                    row[0]
                    for row in self._conn.execute(
                        "SELECT chunk_id FROM chunk_index_map WHERE document_id=?",
                        (document_id,),
                    )
                ]
                for chunk_id in chunk_ids:
                    self._conn.execute(
                        "DELETE FROM chunks_vec WHERE chunk_id=?", (chunk_id,)
                    )
                delete_fts(self._conn, document_id)
            except Exception:
                self._conn.rollback()
                raise

    def search(
        self, vector: Sequence[float], k: int, tenant_id: str = "default"
    ) -> list[SearchHit]:
        with self._lock:
            total = self._conn.execute(
                "SELECT count(*) FROM chunks_vec"
            ).fetchone()[0]
            if not total:
                return []
            # sqlite-vec cannot filter by tenant inside the KNN query, so scan
            # all stored vectors and tenant-filter in load_hits before slicing.
            rows = self._conn.execute(
                "SELECT chunk_id, distance FROM chunks_vec "
                "WHERE embedding MATCH ? AND k = ?",
                (sqlite_vec.serialize_float32(list(vector)), max(k, total)),
            ).fetchall()
            ids = [row[0] for row in rows]
            scores = {row[0]: 1.0 / (1.0 + float(row[1])) for row in rows}
            hits = load_hits(self._conn, ids, scores, tenant_id=tenant_id)
            self._conn.commit()
            return hits[:k]

    def keyword_search(
        self, query: str, k: int, tenant_id: str = "default"
    ) -> list[SearchHit]:
        with self._lock:
            rows = fts_search(self._conn, query, k, tenant_id=tenant_id)
            hits = load_hits(
                self._conn,
                [row[0] for row in rows],
                dict(rows),
                tenant_id=tenant_id,
            )
            self._conn.commit()
            return hits

    def stats(self) -> dict:
        with self._lock:
            return {
                "backend": "sqlite-vec",
                "vectors": self._conn.execute(
                    "SELECT count(*) FROM chunks_vec"
                ).fetchone()[0],
                "keywords": self._conn.execute(
                    "SELECT count(*) FROM chunks_fts"
                ).fetchone()[0],
            }
