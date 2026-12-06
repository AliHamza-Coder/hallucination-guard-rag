from __future__ import annotations

from pathlib import Path

from app.ingestion.extractors import extract_document


def extract_pdf(path: Path) -> tuple[str, dict]:
    """Backward-compatible PDF entry point used by older call sites and tests."""
    return extract_document(path, "pdf")
