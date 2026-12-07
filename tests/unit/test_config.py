import pytest
from pydantic import ValidationError

from app.core.config import Settings

_REQUIRED = {"groq_api_key": "g", "app_api_key": "a"}


def test_missing_secret_fails(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("APP_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_defaults_to_free_local_embeddings():
    s = Settings(_env_file=None, **_REQUIRED)
    assert s.groq_model == "openai/gpt-oss-120b"
    assert s.embedding_backend == "local"
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.embedding_dim == 384
    assert s.embedding_cache_dir.as_posix() == "data/models"
    assert s.openai_api_key == ""
    assert s.rrf_k == 60
    assert s.final_top == 5


def test_openai_backend_requires_a_key():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **_REQUIRED, embedding_backend="openai")


def test_openai_backend_resolves_hosted_defaults():
    s = Settings(
        _env_file=None,
        **_REQUIRED,
        embedding_backend="openai",
        openai_api_key="o",
    )
    assert s.embedding_model == "text-embedding-3-small"
    assert s.embedding_dim == 1536


def test_local_backend_ignores_an_openai_key():
    s = Settings(_env_file=None, **_REQUIRED, openai_api_key="unused")
    assert s.embedding_backend == "local"
    assert s.embedding_dim == 384


def test_explicit_embedding_settings_are_kept():
    s = Settings(
        _env_file=None,
        **_REQUIRED,
        embedding_backend="local",
        embedding_model="custom/model",
        embedding_dim=256,
    )
    assert s.embedding_model == "custom/model"
    assert s.embedding_dim == 256
