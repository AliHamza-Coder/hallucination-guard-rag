import pytest

from app.core.errors import CompanyAIError
from app.core.security import sanitize_filename, validate_upload


def test_rejects_bad_magic(settings):
    with pytest.raises(CompanyAIError) as e:
        validate_upload("x.pdf", "application/pdf", b"PK\x03\x04", 10, settings)
    assert e.value.code == "invalid_file_type"


def test_rejects_wrong_extension(settings):
    with pytest.raises(CompanyAIError) as e:
        validate_upload("x.exe", "application/pdf", b"%PDF-1.4", 10, settings)
    assert e.value.code == "invalid_file_type"


def test_rejects_too_large(settings):
    with pytest.raises(CompanyAIError) as e:
        validate_upload(
            "x.pdf",
            "application/pdf",
            b"%PDF-1.4",
            (settings.max_upload_mb + 1) * 1024 * 1024,
            settings,
        )
    assert e.value.code == "file_too_large"


def test_rejects_docx_with_wrong_magic(settings):
    with pytest.raises(CompanyAIError) as e:
        validate_upload(
            "x.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            b"not a zip",
            10,
            settings,
        )
    assert e.value.code == "invalid_file_type"


def test_accepts_plain_text_types(settings):
    validate_upload("notes.txt", "text/plain", b"refunds take 30 days", 21, settings)
    validate_upload("notes.md", "text/markdown", b"# Refunds", 9, settings)


def test_rejects_a_disabled_type(settings):
    pdf_only = settings.model_copy(update={"enabled_file_types": "pdf"})
    with pytest.raises(CompanyAIError) as e:
        validate_upload("notes.txt", "text/plain", b"refunds take 30 days", 21, pdf_only)
    assert e.value.code == "invalid_file_type"


def test_rejects_traversal():
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename(None) == "upload.pdf"
