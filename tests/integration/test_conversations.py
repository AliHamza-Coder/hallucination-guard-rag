from __future__ import annotations

HEADERS = {"X-API-Key": "test-key"}


def _ask(client, question: str, conversation_id: str | None = None):
    body: dict = {"question": question}
    if conversation_id:
        body["conversation_id"] = conversation_id
    response = client.post("/chat", json=body, headers=HEADERS)
    assert response.status_code == 200, response.text
    return response.json()


def test_capabilities(client):
    response = client.get("/capabilities", headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["file_types"] == ["pdf", "docx", "txt", "md"]
    assert body["max_upload_mb"] == 25


def test_empty_conversation_list(chat_client):
    response = chat_client.get("/conversations", headers=HEADERS)
    assert response.status_code == 200
    assert response.json() == []


def test_list_orders_by_most_recent(chat_client):
    first = _ask(chat_client, "How long are refunds?")
    _ask(chat_client, "How long are refunds?", first["conversation_id"])
    second = _ask(chat_client, "How long are refunds?")

    conversations = chat_client.get("/conversations", headers=HEADERS).json()
    assert [item["id"] for item in conversations] == [
        second["conversation_id"],
        first["conversation_id"],
    ]
    assert conversations[0]["message_count"] == 2
    assert conversations[1]["message_count"] == 4
    assert conversations[1]["last_message_preview"]


def test_messages_round_trip_with_citations(chat_client):
    asked = _ask(chat_client, "How long are refunds?")
    detail = chat_client.get(
        f"/conversations/{asked['conversation_id']}/messages", headers=HEADERS
    )
    assert detail.status_code == 200
    body = detail.json()
    assert body["conversation"]["id"] == asked["conversation_id"]
    assert body["conversation"]["message_count"] == 2
    user_message, assistant_message = body["messages"]
    assert user_message["role"] == "user"
    assert user_message["content"] == "How long are refunds?"
    assert assistant_message["role"] == "assistant"
    assert assistant_message["grounded"] is True
    assert assistant_message["citations"][0]["filename"] == "policy.pdf"
    assert assistant_message["citations"][0]["citation_id"] == "c1"


def test_rename_conversation(chat_client):
    asked = _ask(chat_client, "How long are refunds?")
    response = chat_client.patch(
        f"/conversations/{asked['conversation_id']}",
        json={"title": "Refund policy"},
        headers=HEADERS,
    )
    assert response.status_code == 200, response.text
    assert response.json()["title"] == "Refund policy"
    listed = chat_client.get("/conversations", headers=HEADERS).json()
    assert listed[0]["title"] == "Refund policy"


def test_delete_conversation_cascades_messages(chat_client):
    asked = _ask(chat_client, "How long are refunds?")
    conversation_id = asked["conversation_id"]
    assert (
        chat_client.delete(f"/conversations/{conversation_id}", headers=HEADERS).status_code
        == 204
    )
    gone = chat_client.get(
        f"/conversations/{conversation_id}/messages", headers=HEADERS
    )
    assert gone.status_code == 404
    assert gone.json()["code"] == "unknown_conversation"
    assert chat_client.get("/conversations", headers=HEADERS).json() == []


def test_unknown_conversation_returns_404(chat_client):
    missing = "00000000-0000-0000-0000-000000000000"
    for response in (
        chat_client.get(f"/conversations/{missing}/messages", headers=HEADERS),
        chat_client.patch(
            f"/conversations/{missing}", json={"title": "x"}, headers=HEADERS
        ),
        chat_client.delete(f"/conversations/{missing}", headers=HEADERS),
    ):
        assert response.status_code == 404
        assert response.json()["code"] == "unknown_conversation"


def test_history_endpoints_require_auth(chat_client):
    assert chat_client.get("/conversations").status_code == 401
    assert chat_client.get("/capabilities").status_code == 401
