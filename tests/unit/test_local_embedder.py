import sys
import types

import numpy as np
import pytest

from app.core.config import Settings
from app.core.errors import CompanyAIError
from app.llm.embeddings import LocalEmbedder, OpenAIEmbedder, build_embedder


class FakeTextEmbedding:
    instances: list["FakeTextEmbedding"] = []

    def __init__(self, model_name: str = "", cache_dir: str | None = None):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.query_texts: list[str] = []
        FakeTextEmbedding.instances.append(self)

    def embed(self, texts):
        for _text in texts:
            yield np.array([1.0, 2.0, 2.0], dtype=np.float32)

    def query_embed(self, texts):
        for text in texts:
            self.query_texts.append(text)
            yield np.array([0.0, 3.0, 4.0], dtype=np.float32)


def _settings(tmp_path, **overrides):
    values = {
        "embedding_backend": "local",
        "embedding_dim": 3,
        "embedding_cache_dir": tmp_path / "models",
    }
    values.update(overrides)
    return Settings(
        _env_file=None,
        groq_api_key="g",
        app_api_key="a",
        **values,
    )


def _fake_fastembed(monkeypatch):
    FakeTextEmbedding.instances.clear()
    monkeypatch.setitem(
        sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=FakeTextEmbedding)
    )


def test_local_embedder_normalizes_documents(monkeypatch, tmp_path):
    _fake_fastembed(monkeypatch)
    embedder = LocalEmbedder(_settings(tmp_path))

    vectors = embedder.embed(["refunds", "warranty"])

    assert len(vectors) == 2
    for vector in vectors:
        assert len(vector) == 3
        assert pytest.approx(np.linalg.norm(vector), abs=1e-6) == 1.0
    assert (tmp_path / "models").is_dir()


def test_local_embedder_uses_query_embedding_for_questions(monkeypatch, tmp_path):
    _fake_fastembed(monkeypatch)
    embedder = LocalEmbedder(_settings(tmp_path))

    vector = embedder.embed_one("how long do refunds take?")

    assert pytest.approx(vector, abs=1e-6) == [0.0, 0.6, 0.8]
    model = FakeTextEmbedding.instances[-1]
    assert model.query_texts == ["how long do refunds take?"]


def test_local_embedder_rejects_a_dimension_mismatch(monkeypatch, tmp_path):
    _fake_fastembed(monkeypatch)
    embedder = LocalEmbedder(_settings(tmp_path, embedding_dim=4))

    with pytest.raises(CompanyAIError) as exc:
        embedder.embed_one("refunds")

    assert exc.value.code == "embedding_dim_mismatch"
    assert "EMBEDDING_DIM=4" in exc.value.message


def test_build_embedder_selects_the_backend(monkeypatch, tmp_path):
    _fake_fastembed(monkeypatch)
    assert isinstance(build_embedder(_settings(tmp_path)), LocalEmbedder)

    hosted = Settings(
        _env_file=None,
        groq_api_key="g",
        app_api_key="a",
        embedding_backend="openai",
        openai_api_key="o",
    )
    assert isinstance(build_embedder(hosted), OpenAIEmbedder)
