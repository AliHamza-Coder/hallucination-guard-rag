from app.db.base import sqlite_path_from_url
from app.db.models import Document
from app.ingestion.indexer import Indexer
from app.retrieval.factory import build_store


def _make_doc(settings, session_f, pdf_bytes, sha="sha-index"):
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    path = settings.uploads_dir / "doc.pdf"
    path.write_bytes(pdf_bytes)
    with session_f() as s:
        doc = Document(
            filename="policy.pdf",
            source_path=str(path),
            sha256=sha,
            size_bytes=len(pdf_bytes),
            mime="application/pdf",
            status="pending",
        )
        s.add(doc)
        s.commit()
        return doc.id


def test_index_is_idempotent(settings, session_f, pdf_bytes, fake_embedder):
    store = build_store(sqlite_path_from_url(settings.database_url), settings.embedding_dim)
    indexer = Indexer(session_f, store, fake_embedder, settings)
    doc_id = _make_doc(settings, session_f, pdf_bytes)

    first = indexer.index_document(doc_id)
    calls_after_first = fake_embedder.calls
    second = indexer.index_document(doc_id)

    assert first.chunks >= 1
    assert second.chunks == first.chunks
    assert second.embedded == 0
    assert fake_embedder.calls == calls_after_first


def test_document_marked_ready(settings, session_f, pdf_bytes, fake_embedder):
    store = build_store(sqlite_path_from_url(settings.database_url), settings.embedding_dim)
    indexer = Indexer(session_f, store, fake_embedder, settings)
    doc_id = _make_doc(settings, session_f, pdf_bytes)

    indexer.index_document(doc_id)
    with session_f() as s:
        assert s.get(Document, doc_id).status == "ready"
