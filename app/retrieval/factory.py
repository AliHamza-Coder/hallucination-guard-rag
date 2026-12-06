from __future__ import annotations

from pathlib import Path

from app.core.logging import get_logger
from app.retrieval.numpy_store import NumpyCosineStore
from app.retrieval.sqlite_vec_store import SqliteVecStore


def build_store(db_path: str | Path, dim: int):
    """Prefer sqlite-vec; fall back to numpy if the extension cannot load."""
    log = get_logger()
    try:
        return SqliteVecStore(db_path, dim)
    except Exception as exc:  # pragma: no cover - environment dependent
        log.warning("sqlite_vec_unavailable", error=str(exc))
        return NumpyCosineStore(db_path, dim)
