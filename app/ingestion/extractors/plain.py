from __future__ import annotations

from pathlib import Path


def extract_plain(path: Path) -> tuple[str, dict]:
    """Read TXT/Markdown as UTF-8, replacing undecodable bytes."""
    return path.read_text(encoding="utf-8", errors="replace"), {}
