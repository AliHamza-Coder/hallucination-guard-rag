import pytest

from app.core.errors import CompanyAIError
from app.ingestion.extractors import extract_document, extract_plain


def test_extracts_pdf(tmp_path, pdf_bytes):
    path = tmp_path / "policy.pdf"
    path.write_bytes(pdf_bytes)
    text, meta = extract_document(path, "pdf")
    assert "refunds are processed within 30 days" in text.lower()
    assert meta["pages"] == 1


def test_extracts_docx_paragraphs_headings_and_tables(tmp_path, docx_bytes):
    path = tmp_path / "policy.docx"
    path.write_bytes(docx_bytes)
    text, meta = extract_document(path, "docx")
    assert "# Refund Policy" in text
    assert "## Shipping" in text
    assert "Refunds are processed within 30 days." in text
    assert "Region | Window" in text
    assert "EU | 14 days" in text
    assert meta == {"paragraphs": 3, "tables": 1}


def test_extracts_txt_and_md(tmp_path, txt_bytes):
    txt = tmp_path / "notes.txt"
    txt.write_bytes(txt_bytes)
    assert "30 days" in extract_document(txt, "txt")[0]

    md = tmp_path / "notes.md"
    md.write_text("# Refunds\n\nRefunds are processed within 30 days.", encoding="utf-8")
    text, _ = extract_document(md, "md")
    assert "# Refunds" in text


def test_plain_reader_replaces_undecodable_bytes(tmp_path):
    path = tmp_path / "latin1.txt"
    path.write_bytes(b"caf\xe9 refunds are processed within 30 days")
    text, _ = extract_plain(path)
    assert "refunds are processed within 30 days" in text


def test_unknown_type_is_rejected(tmp_path, txt_bytes):
    path = tmp_path / "file.exe"
    path.write_bytes(txt_bytes)
    with pytest.raises(CompanyAIError) as exc:
        extract_document(path, "exe")
    assert exc.value.code == "invalid_file_type"


def test_empty_docx_is_rejected(tmp_path):
    from docx import Document

    path = tmp_path / "empty.docx"
    Document().save(str(path))
    with pytest.raises(CompanyAIError) as exc:
        extract_document(path, "docx")
    assert exc.value.code == "no_extractable_text"


def test_malformed_docx_is_an_extraction_error(tmp_path):
    path = tmp_path / "broken.docx"
    path.write_bytes(b"PK\x03\x04 definitely not a zip")
    with pytest.raises(CompanyAIError) as exc:
        extract_document(path, "docx")
    assert exc.value.code == "extraction_failed"
