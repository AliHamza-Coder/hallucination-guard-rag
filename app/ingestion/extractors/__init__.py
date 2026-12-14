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


def extract_document(
    path: Path,
    file_type: str,
    *,
    ocr_enabled: bool = False,
    ocr_dpi: int = 200,
) -> tuple[str, dict]:
    """Dispatch to the extractor for ``file_type`` and guard empty output."""
    extractor = EXTRACTORS.get(file_type)
    if extractor is None:
        raise CompanyAIError(
            "invalid_file_type",
            f"Unsupported file type: {file_type}",
        )
    try:
        if file_type == "pdf":
            text, meta = extract_pdf(path, ocr_enabled=ocr_enabled, ocr_dpi=ocr_dpi)
        else:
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
        hint = (
            "set OCR_ENABLED=true and install the OCR extra for scanned documents"
            if not ocr_enabled
            else "OCR produced no usable text"
        )
        raise CompanyAIError(
            "no_extractable_text",
            f"No extractable text found in {file_type.upper()} file ({hint})",
            422,
        )
    return text, meta
