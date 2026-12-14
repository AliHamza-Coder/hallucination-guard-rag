from __future__ import annotations

import re
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from app.retrieval.base import SearchHit

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=10.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def ensure_common_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunk_index_map (
            chunk_id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
        USING fts5(chunk_id UNINDEXED, content, tokenize='unicode61')
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS ix_chunk_index_map_doc ON chunk_index_map(document_id)"
    )
    conn.commit()


def _fts_query(query: str) -> str:
    tokens = _TOKEN_RE.findall(query)
    return " OR ".join(f'"{t}"' for t in tokens[:32])


def sync_fts(
    conn: sqlite3.Connection,
    document_id: str,
    desired_chunk_ids: Sequence[str],
    contents: dict[str, str],
) -> None:
    desired = set(desired_chunk_ids)
    old = {
        row[0]
        for row in conn.execute(
            "SELECT chunk_id FROM chunk_index_map WHERE document_id=?", (document_id,)
        )
    }
    stale = old - desired
    for chunk_id in stale:
        conn.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (chunk_id,))
        conn.execute("DELETE FROM chunk_index_map WHERE chunk_id=?", (chunk_id,))
    for chunk_id, content in contents.items():
        conn.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (chunk_id,))
        conn.execute(
            "INSERT INTO chunks_fts(chunk_id, content) VALUES (?, ?)", (chunk_id, content)
        )
        conn.execute(
            "INSERT OR REPLACE INTO chunk_index_map(chunk_id, document_id) VALUES (?, ?)",
            (chunk_id, document_id),
        )


def delete_fts(conn: sqlite3.Connection, document_id: str) -> None:
    chunk_ids = [
        row[0]
        for row in conn.execute(
            "SELECT chunk_id FROM chunk_index_map WHERE document_id=?", (document_id,)
        )
    ]
    for chunk_id in chunk_ids:
        conn.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (chunk_id,))
        conn.execute("DELETE FROM chunk_index_map WHERE chunk_id=?", (chunk_id,))
    conn.commit()


def fts_search(
    conn: sqlite3.Connection,
    query: str,
    k: int,
    tenant_id: str = "default",
) -> list[tuple[str, float]]:
    match = _fts_query(query)
    if not match:
        return []
    rows = conn.execute(
        """
        SELECT chunk_id, bm25(chunks_fts) AS rank
        FROM chunks_fts
        WHERE chunks_fts MATCH ?
          AND chunk_id IN (
              SELECT m.chunk_id
              FROM chunk_index_map m
              JOIN chunks c ON c.id = m.chunk_id
              JOIN documents d ON d.id = c.document_id
              WHERE d.status = 'ready' AND d.tenant_id = ?
          )
        ORDER BY rank ASC
        LIMIT ?
        """,
        (match, tenant_id, k),
    ).fetchall()
    return [(row[0], -float(row[1])) for row in rows]


def load_hits(
    conn: sqlite3.Connection,
    chunk_ids: Sequence[str],
    scores: dict[str, float] | None = None,
    include_vectors: bool = True,
    tenant_id: str = "default",
) -> list[SearchHit]:
    if not chunk_ids:
        return []
    placeholders = ",".join("?" for _ in chunk_ids)
    rows = conn.execute(
        f"""
        SELECT c.id, c.document_id, d.filename, c.content, c.embedding
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE c.id IN ({placeholders}) AND d.status = 'ready'
          AND d.tenant_id = ?
        """,
        [*chunk_ids, tenant_id],
    ).fetchall()
    meta = {row[0]: row for row in rows}
    hits: list[SearchHit] = []
    for cid in chunk_ids:
        row = meta.get(cid)
        if row is None:
            continue
        vector = None
        if include_vectors:
            vector = np.frombuffer(row[4], dtype=np.float32).tolist()
        hits.append(
            SearchHit(
                chunk_id=row[0],
                document_id=row[1],
                filename=row[2],
                content=row[3],
                score=(scores or {}).get(cid, 0.0),
                vector=vector,
            )
        )
    return hits


class LockedConnection:
    """Serialize access to one SQLite connection across threads."""

    def __init__(self, db_path: str | Path):
        self._conn = connect(db_path)
        self._lock = threading.Lock()

    def __enter__(self):
        self._lock.acquire()
        return self._conn

    def __exit__(self, exc_type, exc, tb):
        self._lock.release()
        return False
