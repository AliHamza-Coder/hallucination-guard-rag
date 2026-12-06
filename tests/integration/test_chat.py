from __future__ import annotations

HEADERS = {"X-API-Key": "test-key"}


def _ask(client, question: str, conversation_id: str | None = None):
    body: dict = {"question": question}
    if conversation_id:
        body["conversation_id"] = conversation_id
    return client.post("/chat", json=body, headers=HEADERS)


def test_chat_returns_citations(chat_client):
    r = _ask(chat_client, "How long are refunds?")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["grounded"] is True
    assert body["citations"], body
    assert body["citations"][0]["filename"] == "policy.pdf"
    assert body["citations"][0]["citation_id"] == "c1"
    assert "30 days" in body["answer"]
    assert body["latency_ms"] >= 0


def test_chat_refuses_out_of_corpus(chat_client):
    r = _ask(chat_client, "What is the CEO's shoe size?")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["grounded"] is False
    assert body["citations"] == []
    assert "knowledge base" in body["answer"].lower()


def test_chat_requires_api_key(chat_client):
    r = chat_client.post("/chat", json={"question": "How long are refunds?"})
    assert r.status_code == 401


def test_chat_rejects_empty_question(chat_client):
    r = chat_client.post("/chat", json={"question": ""}, headers=HEADERS)
    assert r.status_code == 422


def test_conversation_is_continued(chat_client):
    first = _ask(chat_client, "How long are refunds?").json()
    second = _ask(chat_client, "How long are refunds?", first["conversation_id"]).json()
    assert second["conversation_id"] == first["conversation_id"]


def test_cache_key_includes_corpus_version(chat_client):
    llm = chat_client.app.state.llm
    _ask(chat_client, "How long are refunds?")
    _ask(chat_client, "How long are refunds?")
    assert llm.calls == 1, "second identical question should hit the cache"

    chat_client.app.state.corpus_version += 1
    _ask(chat_client, "How long are refunds?")
    assert llm.calls == 2, "a corpus change must invalidate the cache"


def test_chat_is_rate_limited(chat_client):
    for _ in range(10):
        assert _ask(chat_client, "How long are refunds?").status_code == 200
    assert _ask(chat_client, "How long are refunds?").status_code == 429


def test_ready_endpoint(client):
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json()["status"] == "ready"
