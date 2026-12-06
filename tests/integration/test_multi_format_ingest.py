from __future__ import annotations

from fastapi.testclient import TestClient

from app.ingestion.indexer import Indexer
from app.ingestion.worker import Worker
from app.main import create_app
from tests.conftest import FakeChatLLM, KeywordEmbedder

HEADERS = {"X-API-Key": "test-key"}
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
MD_MIME = "text/markdown"


async def _run_flow(settings, filename: str, payload: bytes, mime: str) -> None:
    small = settings.model_copy(update={"embedding_dim": 3})
    app = create_app(small, embedder=KeywordEmbedder(), llm=FakeChatLLM())

    with TestClient(app) as client:
        upload = client.post(
            "/ingest",
            files={"file": (filename, payload, mime)},
            headers=HEADERS,
        )
        assert upload.status_code == 202, upload.text
        job_id = upload.json()["job_id"]

        indexer = Indexer(
            app.state.session_factory, app.state.store, app.state.embedder, small
        )
        worker = Worker(app.state.session_factory, indexer, poll_s=0.01)
        assert await worker.run_once() is True
        job = client.get(f"/jobs/{job_id}", headers=HEADERS).json()
        assert job["status"] == "succeeded", job
        app.state.corpus_version += 1

        document_id = upload.json()["document_id"]
        with app.state.session_factory() as session:
            from app.db.models import Document

            document = session.get(Document, document_id)
            assert document is not None
            assert document.source_path.endswith(f".{filename.rsplit('.', 1)[-1]}")

        answer = client.post(
            "/chat", json={"question": "How long are refunds?"}, headers=HEADERS
        )
        assert answer.status_code == 200, answer.text
        body = answer.json()
        assert body["grounded"] is True, body
        assert body["citations"][0]["filename"] == filename
        assert "30 days" in body["answer"]


async def test_docx_upload_index_then_ask(settings, docx_bytes):
    await _run_flow(settings, "policy.docx", docx_bytes, DOCX_MIME)


async def test_txt_upload_index_then_ask(settings, txt_bytes):
    await _run_flow(settings, "policy.txt", txt_bytes, "text/plain")


async def test_markdown_upload_index_then_ask(settings, txt_bytes):
    await _run_flow(settings, "policy.md", txt_bytes, MD_MIME)


def test_docx_upload_is_accepted_with_generic_mime(settings, docx_bytes):
    small = settings.model_copy(update={"embedding_dim": 3})
    app = create_app(small, embedder=KeywordEmbedder(), llm=FakeChatLLM())
    with TestClient(app) as client:
        response = client.post(
            "/ingest",
            files={"file": ("policy.docx", docx_bytes, "application/octet-stream")},
            headers=HEADERS,
        )
        assert response.status_code == 202, response.text


def test_disabled_file_type_is_rejected(settings, txt_bytes):
    pdf_only = settings.model_copy(update={"enabled_file_types": "pdf"})
    app = create_app(pdf_only, embedder=KeywordEmbedder(), llm=FakeChatLLM())
    with TestClient(app) as client:
        response = client.post(
            "/ingest",
            files={"file": ("notes.txt", txt_bytes, "text/plain")},
            headers=HEADERS,
        )
        assert response.status_code == 400
        assert response.json()["code"] == "invalid_file_type"
