from __future__ import annotations

from app.db.base import make_engine, session_factory, sqlite_path_from_url
from app.db.models import Base, Chunk, Document
from app.retrieval.base import SearchHit, VectorRow
from app.retrieval.factory import build_store
from app.retrieval.reranker import CrossEncoderReranker, NoopReranker, build_reranker
from app.services.rag_service import RagService


class StubEmbedder:
    def embed_one(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]

    def embed(self, texts):
        return [self.embed_one(t) for t in texts]


class ReverseReranker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        self.calls.append((query, top_k))
        return list(reversed(hits))[:top_k]


class FakeScores:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.queries: list[str] = []

    def rerank(self, query: str, documents):
        self.queries.append(query)
        return iter(self.scores)


def _seed(settings):
    settings.embedding_dim = 3
    engine = make_engine(settings.database_url)
    Base.metadata.create_all(engine)
    sf = session_factory(engine)
    with sf() as s:
        doc = Document(
            filename="q.pdf",
            source_path="x",
            sha256="rerank-seed",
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
            content_hash="ra",
            embedding=b"\x00" * 12,
            embedding_model=settings.embedding_model,
            dim=3,
        )
        b = Chunk(
            document_id=doc.id,
            ordinal=1,
            content="our quality process and procedures",
            token_count=5,
            content_hash="rb",
            embedding=b"\x00" * 12,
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


def test_noop_reranker_preserves_order():
    hits = [
        SearchHit("a", "d", "f", "one", 0.9),
        SearchHit("b", "d", "f", "two", 0.8),
    ]
    assert NoopReranker().rerank("q", hits, 5) == hits


def test_rag_service_applies_reranker_when_enabled(settings):
    settings.rerank_enabled = True
    sf, store, ids = _seed(settings)
    reranker = ReverseReranker()
    rag = RagService(sf, store, StubEmbedder(), settings, reranker=reranker)
    hits = rag.retrieve("ISO-9001")
    assert reranker.calls, "reranker should be used when enabled"
    fused_order = [h.chunk_id for h in hits]
    assert fused_order and set(fused_order) <= {ids[1], ids[2]}


def test_rag_service_skips_reranker_when_disabled(settings):
    settings.rerank_enabled = False
    sf, store, _ = _seed(settings)
    reranker = ReverseReranker()
    rag = RagService(sf, store, StubEmbedder(), settings, reranker=reranker)
    rag.retrieve("ISO-9001")
    assert reranker.calls == []


def test_cross_encoder_reranker_sorts_by_score(tmp_path):
    hits = [
        SearchHit("a", "d", "f", "low", 0.1),
        SearchHit("b", "d", "f", "high", 0.2),
        SearchHit("c", "d", "f", "mid", 0.15),
    ]
    reranker = CrossEncoderReranker(
        "fake", tmp_path, model=FakeScores([-5.0, 2.0, 0.0])
    )
    ranked = reranker.rerank("q", hits, 2)
    assert [h.chunk_id for h in ranked] == ["b", "c"]
    assert ranked[0].score == 2.0


def test_cross_encoder_falls_back_on_bad_scores(tmp_path):
    hits = [SearchHit("a", "d", "f", "one", 0.1)]
    reranker = CrossEncoderReranker("fake", tmp_path, model=FakeScores([1.0, 2.0]))
    assert reranker.rerank("q", hits, 5) == hits


def test_build_reranker_respects_flag(settings):
    assert isinstance(build_reranker(settings), NoopReranker)
    settings.rerank_enabled = True
    assert isinstance(build_reranker(settings), CrossEncoderReranker)
