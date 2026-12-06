from app.db.base import sqlite_path_from_url
from app.db.models import Document, Job
from app.ingestion.indexer import Indexer
from app.ingestion.worker import Worker
from app.retrieval.factory import build_store


def _indexer(settings, session_f, fake_embedder):
    store = build_store(sqlite_path_from_url(settings.database_url), settings.embedding_dim)
    return Indexer(session_f, store, fake_embedder, settings)


def _queue_doc(session_f, settings, pdf_bytes, sha="sha-worker"):
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    path = settings.uploads_dir / "w.pdf"
    path.write_bytes(pdf_bytes)
    with session_f() as s:
        doc = Document(
            filename="w.pdf",
            source_path=str(path),
            sha256=sha,
            size_bytes=len(pdf_bytes),
            mime="application/pdf",
            status="pending",
        )
        s.add(doc)
        s.flush()
        job = Job(document_id=doc.id, status="queued")
        s.add(job)
        s.commit()
        return doc.id, job.id


async def test_worker_processes_job(settings, session_f, pdf_bytes, fake_embedder):
    doc_id, job_id = _queue_doc(session_f, settings, pdf_bytes)
    worker = Worker(session_f, _indexer(settings, session_f, fake_embedder), poll_s=0.01)

    assert await worker.run_once() is True

    with session_f() as s:
        assert s.get(Job, job_id).status == "succeeded"
        assert s.get(Document, doc_id).status == "ready"
    assert await worker.run_once() is False


async def test_worker_retries_then_fails(settings, session_f, pdf_bytes, fake_embedder):
    doc_id, job_id = _queue_doc(session_f, settings, pdf_bytes, sha="sha-bad")
    with session_f() as s:
        doc = s.get(Document, doc_id)
        doc.source_path = "/nonexistent/file.pdf"
        s.commit()

    worker = Worker(session_f, _indexer(settings, session_f, fake_embedder), poll_s=0.01)
    for _ in range(3):
        assert await worker.run_once() is True

    with session_f() as s:
        job = s.get(Job, job_id)
        assert job.status == "failed"
        assert job.attempts == 3
        assert job.error
        assert s.get(Document, doc_id).status == "failed"

    assert await worker.run_once() is False
