from __future__ import annotations

from pathlib import Path

import pytest
from fpdf import FPDF

from app.core.errors import CompanyAIError
from app.ingestion.extractors import extract_document


def _blank_pdf(tmp_path: Path) -> Path:
    pdf = FPDF()
    pdf.add_page()
    path = tmp_path / "scanned.pdf"
    path.write_bytes(bytes(pdf.output()))
    return path


def test_ocr_disabled_rejects_scanned_pdf(tmp_path):
    path = _blank_pdf(tmp_path)
    with pytest.raises(CompanyAIError) as exc:
        extract_document(path, "pdf")
    assert exc.value.code == "no_extractable_text"
    assert "OCR_ENABLED" in exc.value.message


def test_ocr_enabled_uses_the_ocr_fallback(tmp_path, monkeypatch):
    path = _blank_pdf(tmp_path)

    def fake_ocr(pdf_path: Path, dpi: int = 200):
        assert pdf_path == path
        assert dpi == 150
        return "Scanned refund policy: refunds take 30 days.", 1

    monkeypatch.setattr("app.ingestion.extractors.ocr.ocr_pdf", fake_ocr)

    text, meta = extract_document(path, "pdf", ocr_enabled=True, ocr_dpi=150)

    assert "refunds take 30 days" in text
    assert meta["ocr_pages"] == 1
    assert meta["pages"] == 1


def test_ocr_failure_is_a_domain_error(tmp_path, monkeypatch):
    path = _blank_pdf(tmp_path)

    def broken_ocr(pdf_path: Path, dpi: int = 200):
        raise CompanyAIError("ocr_unavailable", "install tesseract", 422)

    monkeypatch.setattr("app.ingestion.extractors.ocr.ocr_pdf", broken_ocr)

    with pytest.raises(CompanyAIError) as exc:
        extract_document(path, "pdf", ocr_enabled=True)
    assert exc.value.code == "ocr_unavailable"


def test_text_layer_pdf_is_not_ocred(tmp_path, monkeypatch, pdf_bytes):
    path = tmp_path / "text.pdf"
    path.write_bytes(pdf_bytes)

    def fail_ocr(pdf_path: Path, dpi: int = 200):
        raise AssertionError("OCR must not run when a text layer exists")

    monkeypatch.setattr("app.ingestion.extractors.ocr.ocr_pdf", fail_ocr)

    text, meta = extract_document(path, "pdf", ocr_enabled=True)
    assert "30 days" in text
    assert meta["ocr_pages"] == 0
