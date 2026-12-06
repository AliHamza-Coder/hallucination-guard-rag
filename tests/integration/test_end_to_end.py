from __future__ import annotations

from fastapi.testclient import TestClient

from app.ingestion.indexer import Indexer
from app.ingestion.worker import Worker
from app.main import create_app
from tests.conftest import FakeChatLLM, KeywordEmbedder

HEADERS = {"X-API-Key": "test-key"}


async def test_upload_index_then_ask(settings, pdf_bytes):
    """The whole seam: HTTP upload -> queued job -> indexer -> hybrid RAG -> cited answer."""
    small = settings.model_copy(update={"embedding_dim": 3})
    app = create_app(small, embedder=KeywordEmbedder(), llm=FakeChatLLM())

    with TestClient(app) as client:
        upload = client.post(
            "/ingest",
            files={"file": ("policy.pdf", pdf_bytes, "application/pdf")},
            headers=HEADERS,
        )
        assert upload.status_code == 202, upload.text
        job_id = upload.json()["job_id"]
        assert client.get(f"/jobs/{job_id}", headers=HEADERS).json()["status"] == "queued"

        indexer = Indexer(
            app.state.session_factory, app.state.store, app.state.embedder, small
        )
        worker = Worker(app.state.session_factory, indexer, poll_s=0.01)
        assert await worker.run_once() is True

        job = client.get(f"/jobs/{job_id}", headers=HEADERS).json()
        assert job["status"] == "succeeded", job
        app.state.corpus_version += 1

        answer = client.post(
            "/chat", json={"question": "How long are refunds?"}, headers=HEADERS
        )
        assert answer.status_code == 200, answer.text
        body = answer.json()
        assert body["grounded"] is True
        assert body["citations"][0]["filename"] == "policy.pdf"
        assert "30 days" in body["answer"]

        # Deleting the document must empty the vector and keyword indexes.
        docs = client.get("/documents", headers=HEADERS).json()
        assert len(docs) == 1
        assert client.delete(f"/documents/{docs[0]['id']}", headers=HEADERS).status_code == 204
        stats = client.get("/ready").json()["store"]
        assert stats["vectors"] == 0 and stats["keywords"] == 0
