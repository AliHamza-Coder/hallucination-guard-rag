from __future__ import annotations

from pathlib import Path

from app.core.errors import CompanyAIError

_INSTALL_HINT = (
    "OCR requires the optional extra and the Tesseract binary: "
    "run `make install-ocr` and install `tesseract-ocr` for your platform"
)


def ocr_pdf(path: Path, dpi: int = 200) -> tuple[str, int]:
    """Render each PDF page locally and OCR it. No page image leaves the host."""
    try:
        import pymupdf
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise CompanyAIError("ocr_unavailable", _INSTALL_HINT, 422) from exc

    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise CompanyAIError("ocr_unavailable", _INSTALL_HINT, 422) from exc

    try:
        document = pymupdf.open(str(path))
    except Exception as exc:  # noqa: BLE001
        raise CompanyAIError("extraction_failed", "Could not open PDF for OCR", 422) from exc

    pages: list[str] = []
    page_count = document.page_count
    try:
        for page_index in range(page_count):
            page = document.load_page(page_index)
            pixmap = page.get_pixmap(dpi=dpi)
            size: tuple[int, int] = (int(pixmap.width), int(pixmap.height))
            image = Image.frombytes("RGB", size, bytes(pixmap.samples))
            try:
                pages.append(pytesseract.image_to_string(image))
            except pytesseract.TesseractNotFoundError as exc:
                raise CompanyAIError("ocr_unavailable", _INSTALL_HINT, 422) from exc
    finally:
        document.close()

    return "\n\n".join(pages).strip(), page_count
