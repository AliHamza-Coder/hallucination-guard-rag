import numpy as np

from app.db.base import make_engine, session_factory, sqlite_path_from_url
from app.db.models import Base, Chunk, Document
from app.retrieval.base import VectorRow
from app.retrieval.factory import build_store
from app.services.rag_service import RagService


class StubEmbedder:
    def embed_one(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]

    def embed(self, texts):
        return [self.embed_one(t) for t in texts]


def _seed(settings, tmp_path):
    settings.embedding_dim = 3
    engine = make_engine(settings.database_url)
    Base.metadata.create_all(engine)
    sf = session_factory(engine)
    with sf() as s:
        doc = Document(
            filename="q.pdf",
            source_path="x",
            sha256="q",
            size_bytes=1,
            mime="application/pdf",
            status="ready",
        )
        s.add(doc)
        s.flush()
        a = Chunk(
            document_id=doc.id,
            ordinal=0,
            content="ISO-9001 certification requirements",
            token_count=4,
            content_hash="a",
            embedding=np.array([0.0, 1.0, 0.0], dtype=np.float32).tobytes(),
            embedding_model=settings.embedding_model,
            dim=3,
        )
        b = Chunk(
            document_id=doc.id,
            ordinal=1,
            content="our quality process and procedures",
            token_count=5,
            content_hash="b",
            embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32).tobytes(),
            embedding_model=settings.embedding_model,
            dim=3,
        )
        s.add_all([a, b])
        s.commit()
        ids = (doc.id, a.id, b.id, a.content, b.content)
    store = build_store(sqlite_path_from_url(settings.database_url), 3)
    store.sync_document(
        ids[0],
        [ids[1], ids[2]],
        [
            VectorRow(ids[1], ids[3], [0.0, 1.0, 0.0]),
            VectorRow(ids[2], ids[4], [1.0, 0.0, 0.0]),
        ],
    )
    return sf, store, ids


def test_hybrid_finds_identifier_via_keyword(settings):
    sf, store, ids = _seed(settings, None)
    rag = RagService(sf, store, StubEmbedder(), settings)
    hits = rag.retrieve("ISO-9001")
    chunk_ids = [h.chunk_id for h in hits]
    assert ids[1] in chunk_ids
    assert ids[2] in chunk_ids


def test_embedding_model_mismatch_is_rejected(settings):
    sf, store, _ = _seed(settings, None)
    settings.embedding_model = "some-other-model"
    rag = RagService(sf, store, StubEmbedder(), settings)
    try:
        rag.retrieve("ISO-9001")
    except Exception as exc:
        assert getattr(exc, "code", "") == "embedding_model_mismatch"
    else:  # pragma: no cover
        raise AssertionError("expected embedding_model_mismatch")
