import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.filetypes import file_type_from_name


def _settings(**overrides) -> Settings:
    values = {
        "_env_file": None,
        "groq_api_key": "g",
        "openai_api_key": "o",
        "app_api_key": "a",
    }
    values.update(overrides)
    return Settings(**values)


def test_unknown_enabled_type_is_rejected():
    with pytest.raises(ValidationError):
        _settings(enabled_file_types="pdf,exe")


def test_enabled_types_are_normalized_and_deduplicated():
    s = _settings(enabled_file_types=" PDF, docx ,txt,pdf ")
    assert s.file_types == ("pdf", "docx", "txt")


def test_empty_enabled_types_is_rejected():
    with pytest.raises(ValidationError):
        _settings(enabled_file_types=" , ")


def test_default_enabled_types():
    assert _settings().file_types == ("pdf", "docx", "txt", "md")


def test_file_type_from_name():
    assert file_type_from_name("Policy.PDF") == "pdf"
    assert file_type_from_name("notes.md") == "md"
    assert file_type_from_name("archive.tar.gz") is None
    assert file_type_from_name("noextension") is None


def test_session_secret_derives_from_api_key_when_unset():
    s = _settings(app_api_key="secret-key")
    assert s.session_secret
    assert s.session_secret != "secret-key"
    explicit = _settings(app_api_key="secret-key", ui_session_secret="explicit")
    assert explicit.session_secret == "explicit"
