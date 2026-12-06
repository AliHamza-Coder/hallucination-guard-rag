from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from app.core.errors import CompanyAIError


def extract_pdf(path: Path) -> tuple[str, dict]:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n\n".join(pages).strip()
    if len(text) < 20:
        raise CompanyAIError(
            "no_extractable_text",
            "No extractable text found (scanned PDFs need OCR, which is not supported)",
            422,
        )
    return text, {"pages": len(reader.pages)}
