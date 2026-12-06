import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_missing_secret_fails(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("APP_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_defaults():
    s = Settings(_env_file=None, groq_api_key="g", openai_api_key="o", app_api_key="a")
    assert s.groq_model == "openai/gpt-oss-120b"
    assert s.embedding_dim == 1536
    assert s.rrf_k == 60
    assert s.final_top == 5
