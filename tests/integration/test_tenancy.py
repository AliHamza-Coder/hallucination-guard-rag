from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.tenant_service import create_tenant


class TenantEmbedder:
    dim = 3

    def embed(self, texts):
        return [self.embed_one(text) for text in texts]

    def embed_one(self, text: str) -> list[float]:
        lowered = text.lower()
        if "refund" in lowered:
            return [1.0, 0.0, 0.0]
        if "shipping" in lowered:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


class TenantLLM:
    """Answers from whatever context reached the prompt; never invents."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        self.calls += 1
        lowered = system.lower()
        if system.lstrip().startswith("You rewrite follow-up questions"):
            return user
        if "internal company knowledge assistant" in lowered:
            question = user.lower()
            if "refund" in question and "refunds are processed within 30 days" in lowered:
                return "Refunds are processed within 30 days [c1]."
            if "shipping" in question and "shipping is free for all orders" in lowered:
                return "Shipping is free for all orders [c1]."
            return "That is not in the knowledge base."
        if "refunds are processed within 30 days" in lowered:
            return "SUPPORTED"
        if "shipping is free for all orders" in lowered:
            return "SUPPORTED"
        return "UNSUPPORTED"


def _seed_tenant(session_f, store, tenant_id, filename, content, vector, sha):
    from app.db.models import Chunk, Document
    from app.retrieval.base import VectorRow

    with session_f() as session:
        doc = Document(
            filename=filename,
            source_path=f"{tenant_id}/{filename}",
            sha256=sha,
            size_bytes=1,
            mime="application/pdf",
            status="ready",
            tenant_id=tenant_id,
        )
        session.add(doc)
        session.flush()
        chunk = Chunk(
            document_id=doc.id,
            ordinal=0,
            content=content,
            token_count=7,
            content_hash=f"hash-{tenant_id}",
            embedding=np.array(vector, dtype=np.float32).tobytes(),
            embedding_model="BAAI/bge-small-en-v1.5",
            dim=3,
            tenant_id=tenant_id,
        )
        session.add(chunk)
        session.commit()
        document_id, chunk_id = doc.id, chunk.id

    store.sync_document(
        document_id,
        [chunk_id],
        [VectorRow(chunk_id, content, vector)],
    )
    return document_id, chunk_id


@pytest.fixture
def tenancy_client(settings):
    small = settings.model_copy(
        update={
            "embedding_dim": 3,
            "embedding_model": "BAAI/bge-small-en-v1.5",
            "multi_tenancy_enabled": True,
        }
    )
    app = create_app(small, embedder=TenantEmbedder(), llm=TenantLLM())
    with TestClient(app) as client:
        session_f = client.app.state.session_factory
        tenant_a = create_tenant(session_f, "Tenant A", "key-a")
        tenant_b = create_tenant(session_f, "Tenant B", "key-b")
        state = client.app.state
        _seed_tenant(
            session_f,
            state.store,
            tenant_a.id,
            "refund-policy.pdf",
            "Refunds are processed within 30 days.",
            [1.0, 0.0, 0.0],
            "sha-a",
        )
        _seed_tenant(
            session_f,
            state.store,
            tenant_b.id,
            "shipping-policy.pdf",
            "Shipping is free for all orders.",
            [0.0, 1.0, 0.0],
            "sha-b",
        )
        yield client


def _ask(client, key, question, conversation_id=None):
    body = {"question": question}
    if conversation_id:
        body["conversation_id"] = conversation_id
    return client.post("/chat", json=body, headers={"X-API-Key": key})


def test_documents_are_listed_per_tenant(tenancy_client):
    a = tenancy_client.get("/documents", headers={"X-API-Key": "key-a"}).json()
    b = tenancy_client.get("/documents", headers={"X-API-Key": "key-b"}).json()

    assert [d["filename"] for d in a] == ["refund-policy.pdf"]
    assert [d["filename"] for d in b] == ["shipping-policy.pdf"]


def test_retrieval_and_answers_do_not_cross_tenants(tenancy_client):
    a = _ask(tenancy_client, "key-a", "How long are refunds?").json()
    b = _ask(tenancy_client, "key-b", "How long are refunds?").json()

    assert a["grounded"] is True
    assert a["citations"][0]["filename"] == "refund-policy.pdf"
    assert b["grounded"] is False
    assert b["citations"] == []


def test_answer_cache_is_partitioned_by_tenant(tenancy_client):
    a = _ask(tenancy_client, "key-a", "How long are refunds?").json()
    b = _ask(tenancy_client, "key-b", "How long are refunds?").json()

    # A cached answer keyed only by the question would leak A's citation to B.
    assert b["conversation_id"] != a["conversation_id"]
    assert b["grounded"] is False
    assert b["citations"] == []


def test_conversations_are_scoped_to_the_tenant(tenancy_client):
    first = _ask(tenancy_client, "key-a", "How long are refunds?").json()
    conversation_id = first["conversation_id"]

    listed = tenancy_client.get(
        "/conversations", headers={"X-API-Key": "key-b"}
    ).json()
    assert conversation_id not in [item["id"] for item in listed]

    headers = {"X-API-Key": "key-b"}
    assert (
        tenancy_client.get(
            f"/conversations/{conversation_id}/messages", headers=headers
        ).status_code
        == 404
    )
    assert (
        tenancy_client.patch(
            f"/conversations/{conversation_id}", json={"title": "stolen"}, headers=headers
        ).status_code
        == 404
    )
    assert (
        tenancy_client.delete(
            f"/conversations/{conversation_id}", headers=headers
        ).status_code
        == 404
    )

    reply = _ask(tenancy_client, "key-b", "How long are refunds?", conversation_id)
    assert reply.status_code == 404

    assert (
        tenancy_client.get(
            f"/conversations/{conversation_id}/messages",
            headers={"X-API-Key": "key-a"},
        ).status_code
        == 200
    )


def test_delete_cannot_cross_tenants(tenancy_client):
    documents = tenancy_client.get(
        "/documents", headers={"X-API-Key": "key-b"}
    ).json()
    document_id = documents[0]["id"]

    response = tenancy_client.delete(
        f"/documents/{document_id}", headers={"X-API-Key": "key-a"}
    )
    assert response.status_code == 204

    still_there = tenancy_client.get(
        "/documents", headers={"X-API-Key": "key-b"}
    ).json()
    assert [d["id"] for d in still_there] == [document_id]
    assert _ask(tenancy_client, "key-b", "Is shipping free?").json()["grounded"] is True


def test_same_file_can_be_ingested_by_two_tenants(tenancy_client):
    payload = b"Refunds are processed within 30 days.\n"

    def upload(key):
        return tenancy_client.post(
            "/ingest",
            files={"file": ("handbook.txt", payload, "text/plain")},
            headers={"X-API-Key": key},
        )

    a = upload("key-a")
    b = upload("key-b")
    assert a.status_code == 202, a.text
    assert b.status_code == 202, b.text
    assert a.json()["document_id"] != b.json()["document_id"]

    ids_a = [
        d["id"]
        for d in tenancy_client.get(
            "/documents", headers={"X-API-Key": "key-a"}
        ).json()
    ]
    ids_b = [
        d["id"]
        for d in tenancy_client.get(
            "/documents", headers={"X-API-Key": "key-b"}
        ).json()
    ]
    assert a.json()["document_id"] in ids_a
    assert b.json()["document_id"] in ids_b
    assert a.json()["document_id"] not in ids_b


def test_unknown_keys_are_rejected_when_tenancy_is_enabled(tenancy_client):
    assert tenancy_client.get("/capabilities", headers={"X-API-Key": "nope"}).status_code == 401
    assert tenancy_client.get("/capabilities").status_code == 401


def test_bootstrap_key_sees_only_the_default_tenant(tenancy_client):
    default_docs = tenancy_client.get(
        "/documents", headers={"X-API-Key": "test-key"}
    ).json()
    assert default_docs == []


def test_ui_session_carries_the_tenant(tenancy_client):
    response = tenancy_client.post(
        "/ui/login", data={"api_key": "key-b"}, follow_redirects=False
    )
    assert response.status_code == 303

    documents = tenancy_client.get("/documents")
    assert documents.status_code == 200
    assert [d["filename"] for d in documents.json()] == ["shipping-policy.pdf"]
