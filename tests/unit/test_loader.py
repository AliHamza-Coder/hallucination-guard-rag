from app.core.errors import CompanyAIError
from app.ingestion.loader import extract_pdf


def test_loader_extracts_fixture(tmp_path, pdf_bytes):
    p = tmp_path / "f.pdf"
    p.write_bytes(pdf_bytes)
    text, meta = extract_pdf(p)
    assert "company policy" in text.lower()
    assert meta["pages"] == 1


def test_loader_rejects_empty_pdf(tmp_path):
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    p = tmp_path / "empty.pdf"
    pdf.output(str(p))
    try:
        extract_pdf(p)
    except CompanyAIError as exc:
        assert exc.code == "no_extractable_text"
    else:  # pragma: no cover
        raise AssertionError("expected no_extractable_text")
