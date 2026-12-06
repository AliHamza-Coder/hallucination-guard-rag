from __future__ import annotations

HEADERS = {"X-API-Key": "test-key"}


def _ask(client, question: str, conversation_id: str | None = None):
    body: dict = {"question": question}
    if conversation_id:
        body["conversation_id"] = conversation_id
    response = client.post("/chat", json=body, headers=HEADERS)
    assert response.status_code == 200, response.text
    return response.json()


def _answer_prompts(llm) -> list[str]:
    return [s for s in llm.systems if "internal company knowledge" in s]


def test_previous_turn_is_in_the_answer_prompt(chat_client):
    first = _ask(chat_client, "How long are refunds?")
    _ask(chat_client, "How long are refunds?", first["conversation_id"])

    prompts = _answer_prompts(chat_client.app.state.llm)
    assert len(prompts) == 2
    second_prompt = prompts[1]
    assert "User: How long are refunds?" in second_prompt
    assert "Assistant: Refunds are processed within 30 days" in second_prompt


def test_referential_follow_up_is_rewritten(chat_client):
    first = _ask(chat_client, "How long are refunds?")
    follow_up = _ask(chat_client, "What about it?", first["conversation_id"])

    assert follow_up["grounded"] is True
    assert chat_client.app.state.llm.rewrites == 1


def test_cache_key_includes_history(chat_client):
    llm = chat_client.app.state.llm
    first = _ask(chat_client, "How long are refunds?")
    assert len(_answer_prompts(llm)) == 1

    # New conversation, same question, empty history: cache hit.
    _ask(chat_client, "How long are refunds?")
    assert len(_answer_prompts(llm)) == 1

    # Same conversation again: history changes, so the cache must miss.
    _ask(chat_client, "How long are refunds?", first["conversation_id"])
    assert len(_answer_prompts(llm)) == 2


def test_cache_hit_still_persists_the_turn(chat_client):
    _ask(chat_client, "How long are refunds?")
    _ask(chat_client, "How long are refunds?")

    conversations = chat_client.get("/conversations", headers=HEADERS).json()
    assert len(conversations) == 2
    assert [item["message_count"] for item in conversations] == [2, 2]

    for item in conversations:
        detail = chat_client.get(
            f"/conversations/{item['id']}/messages", headers=HEADERS
        ).json()
        assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]
