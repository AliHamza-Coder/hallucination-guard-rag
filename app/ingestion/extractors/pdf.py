from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader


def extract_pdf(path: Path) -> tuple[str, dict]:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages).strip(), {"pages": len(reader.pages)}
