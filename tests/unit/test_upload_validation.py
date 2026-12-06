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


def test_rejects_traversal():
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename(None) == "upload.pdf"
