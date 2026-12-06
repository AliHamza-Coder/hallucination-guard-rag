from datetime import UTC, datetime, timedelta

from app.db.models import Conversation, Message
from app.services.conversation_service import ConversationService


def _seed(session_f) -> None:
    base = datetime(2026, 1, 1, tzinfo=UTC)
    with session_f() as session:
        session.add(
            Conversation(id="c1", title="Thread", created_at=base, updated_at=base)
        )
        for index in range(1, 7):
            padding = "x" * (40 - len(f"m{index}-"))
            session.add(
                Message(
                    id=f"m{index}",
                    conversation_id="c1",
                    role="user" if index % 2 else "assistant",
                    content=f"m{index}-{padding}",
                    created_at=base + timedelta(seconds=index),
                )
            )
        session.commit()


def test_history_keeps_the_newest_turns_within_budget(settings, session_f):
    _seed(session_f)
    service = ConversationService(session_f, settings)

    history = service.load_history("c1", turns=3, token_budget=25)

    # Each message is 10 approximate tokens; the budget fits only the newest two.
    assert [turn["content"][:3] for turn in history] == ["m5-", "m6-"]
    assert [turn["role"] for turn in history] == ["user", "assistant"]


def test_history_respects_the_turn_limit(settings, session_f):
    _seed(session_f)
    service = ConversationService(session_f, settings)

    history = service.load_history("c1", turns=1, token_budget=2000)

    assert [turn["content"][:3] for turn in history] == ["m5-", "m6-"]


def test_history_is_empty_when_disabled(settings, session_f):
    _seed(session_f)
    service = ConversationService(session_f, settings)

    assert service.load_history("c1", turns=0, token_budget=2000) == []
    assert service.load_history("c1", turns=6, token_budget=0) == []
    assert service.load_history("missing", turns=6, token_budget=2000) == []


def test_ensure_creates_a_titled_conversation_once(settings, session_f):
    service = ConversationService(session_f, settings)

    service.ensure("c2", "How long are refunds?")
    service.ensure("c2", "A different question must not rewrite the title")

    with session_f() as session:
        conversations = session.query(Conversation).all()

    assert len(conversations) == 1
    assert conversations[0].title == "How long are refunds?"
    assert conversations[0].updated_at is not None
