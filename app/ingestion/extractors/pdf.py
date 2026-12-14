from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader


def extract_pdf(
    path: Path,
    *,
    ocr_enabled: bool = False,
    ocr_dpi: int = 200,
) -> tuple[str, dict]:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n\n".join(pages).strip()
    meta: dict = {"pages": len(reader.pages), "ocr_pages": 0}

    # Only pay for OCR when the document has essentially no text layer.
    if ocr_enabled and len(text) < 20:
        from app.ingestion.extractors.ocr import ocr_pdf

        text, ocr_pages = ocr_pdf(path, dpi=ocr_dpi)
        meta["ocr_pages"] = ocr_pages

    return text, meta
