from __future__ import annotations

HEADERS = {"X-API-Key": "test-key"}


def test_settings_requires_auth(client):
    assert client.get("/settings").status_code == 401


def test_settings_reports_runtime_and_an_empty_knowledge_base(client):
    response = client.get("/settings", headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["tenant_id"] == "default"
    assert body["data_source"] == "Local uploads"
    assert body["file_types"] == ["pdf", "docx", "txt", "md"]
    assert body["max_upload_mb"] == 25
    assert body["embedding_backend"] == "local"
    assert body["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert body["embedding_dim"] == 384
    assert body["ocr_enabled"] is False
    assert body["rerank_enabled"] is False
    assert body["claim_verify_enabled"] is False
    assert body["multi_tenancy_enabled"] is False
    assert body["worker_enabled"] is False
    assert body["knowledge_base"] == {
        "documents": 0,
        "chunks": 0,
        "ready": 0,
        "processing": 0,
        "failed": 0,
        "total_bytes": 0,
    }


def test_settings_counts_documents_and_chunks(client):
    from app.db.models import Chunk, Document

    session_factory = client.app.state.session_factory
    with session_factory() as session:
        document = Document(
            tenant_id="default",
            filename="handbook.pdf",
            source_path="/tmp/handbook.pdf",
            sha256="a" * 64,
            size_bytes=1200,
            mime="application/pdf",
            status="ready",
        )
        session.add(document)
        session.flush()
        session.add(
            Chunk(
                tenant_id="default",
                document_id=document.id,
                ordinal=0,
                content="Refunds take 30 days.",
                token_count=5,
                content_hash="b" * 64,
                embedding=b"\x00" * 16,
                embedding_model="test",
                dim=4,
            )
        )
        session.commit()

    body = client.get("/settings", headers=HEADERS).json()
    assert body["knowledge_base"] == {
        "documents": 1,
        "chunks": 1,
        "ready": 1,
        "processing": 0,
        "failed": 0,
        "total_bytes": 1200,
    }


def test_settings_never_exposes_secrets(client, settings):
    response = client.get("/settings", headers=HEADERS)
    assert response.status_code == 200
    assert settings.app_api_key not in response.text
