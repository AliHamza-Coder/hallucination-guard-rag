from __future__ import annotations

import json

HEADERS = {"X-API-Key": "test-key"}


def _events(response) -> list[dict]:
    text = "".join(response.iter_text())
    events = []
    for line in text.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: ") :]))
    return events


def test_stream_emits_stages_and_one_final(chat_client):
    with chat_client.stream(
        "POST", "/chat/stream", json={"question": "How long are refunds?"}, headers=HEADERS
    ) as response:
        assert response.status_code == 200, response.read()
        assert response.headers["content-type"].startswith("text/event-stream")
        events = _events(response)

    stages = [event["stage"] for event in events if event["type"] == "stage"]
    finals = [event for event in events if event["type"] == "final"]
    assert "retrieving" in stages
    assert "answering" in stages
    assert len(finals) == 1
    data = finals[0]["data"]
    assert data["grounded"] is True
    assert data["citations"]
    assert "30 days" in data["answer"]
    assert data["conversation_id"]


def test_stream_refusal_has_no_citations(chat_client):
    with chat_client.stream(
        "POST", "/chat/stream", json={"question": "What is the CEO's shoe size?"}, headers=HEADERS
    ) as response:
        events = _events(response)

    finals = [event for event in events if event["type"] == "final"]
    assert len(finals) == 1
    assert finals[0]["data"]["grounded"] is False
    assert finals[0]["data"]["citations"] == []
    assert "knowledge base" in finals[0]["data"]["answer"].lower()


def test_stream_requires_api_key(chat_client):
    with chat_client.stream(
        "POST", "/chat/stream", json={"question": "How long are refunds?"}
    ) as response:
        assert response.status_code == 401


def test_stream_rejects_empty_question(chat_client):
    with chat_client.stream(
        "POST", "/chat/stream", json={"question": ""}, headers=HEADERS
    ) as response:
        assert response.status_code == 422
