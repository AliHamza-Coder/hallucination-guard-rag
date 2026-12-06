from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from app.core.errors import CompanyAIError
from app.ingestion.extractors.office import extract_docx
from app.ingestion.extractors.pdf import extract_pdf
from app.ingestion.extractors.plain import extract_plain

Extractor = Callable[[Path], tuple[str, dict]]

EXTRACTORS: dict[str, Extractor] = {
    "pdf": extract_pdf,
    "docx": extract_docx,
    "txt": extract_plain,
    "md": extract_plain,
}


def extract_document(path: Path, file_type: str) -> tuple[str, dict]:
    """Dispatch to the extractor for ``file_type`` and guard empty output."""
    extractor = EXTRACTORS.get(file_type)
    if extractor is None:
        raise CompanyAIError(
            "invalid_file_type",
            f"Unsupported file type: {file_type}",
        )
    try:
        text, meta = extractor(path)
    except CompanyAIError:
        raise
    except Exception as exc:  # noqa: BLE001 - parser failures are domain errors
        raise CompanyAIError(
            "extraction_failed",
            f"Could not read {file_type.upper()} file",
            422,
        ) from exc

    if len(text.strip()) < 20:
        raise CompanyAIError(
            "no_extractable_text",
            f"No extractable text found in {file_type.upper()} file "
            "(scanned documents need OCR, which is not supported)",
            422,
        )
    return text, meta
