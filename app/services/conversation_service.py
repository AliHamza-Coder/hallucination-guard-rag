from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select

from app.core.config import Settings
from app.core.errors import CompanyAIError
from app.db.models import Conversation, Message
from app.schemas.chat import ChatResponse, Citation
from app.schemas.conversation import (
    ConversationDetail,
    ConversationSummary,
    MessageOut,
)
from app.services.tenant_service import DEFAULT_TENANT

_PREVIEW_CHARS = 160


class ConversationService:
    """Persistence and reads for chat threads."""

    def __init__(self, session_factory, settings: Settings):
        self.session_factory = session_factory
        self.settings = settings

    def ensure(
        self,
        conversation_id: str,
        question: str,
        *,
        tenant_id: str = DEFAULT_TENANT,
    ) -> None:
        with self.session_factory() as session:
            existing = session.get(Conversation, conversation_id)
            if existing is None:
                now = datetime.now(UTC)
                session.add(
                    Conversation(
                        id=conversation_id,
                        tenant_id=tenant_id,
                        title=question[:120],
                        created_at=now,
                        updated_at=now,
                    )
                )
                session.commit()
            elif existing.tenant_id != tenant_id:
                raise CompanyAIError(
                    "unknown_conversation", "Conversation not found", 404
                )

    def load_history(
        self,
        conversation_id: str,
        turns: int,
        token_budget: int,
        *,
        tenant_id: str = DEFAULT_TENANT,
    ) -> list[dict[str, str]]:
        """Return recent user/assistant turns, oldest first, within budget."""
        if turns <= 0 or token_budget <= 0:
            return []

        with self.session_factory() as session:
            rows = list(
                session.scalars(
                    select(Message)
                    .join(
                        Conversation,
                        Conversation.id == Message.conversation_id,
                    )
                    .where(
                        Message.conversation_id == conversation_id,
                        Conversation.tenant_id == tenant_id,
                        Message.role.in_(("user", "assistant")),
                    )
                    .order_by(Message.created_at.desc(), Message.id.desc())
                    .limit(turns * 2)
                ).all()
            )

        # ``rows`` is newest-first: keep the most recent turns that fit, then
        # restore chronological order for the prompt.
        selected: list[Message] = []
        used = 0
        for message in rows:
            cost = max(1, len(message.content) // 4)
            if selected and used + cost > token_budget:
                break
            selected.append(message)
            used += cost
        selected.reverse()
        return [{"role": m.role, "content": m.content} for m in selected]

    def add_turn(
        self,
        conversation_id: str,
        question: str,
        response: ChatResponse,
        *,
        tenant_id: str = DEFAULT_TENANT,
    ) -> None:
        now = datetime.now(UTC)
        with self.session_factory() as session:
            conversation = session.get(Conversation, conversation_id)
            if conversation is None:
                conversation = Conversation(
                    id=conversation_id,
                    tenant_id=tenant_id,
                    title=question[:120],
                    created_at=now,
                )
                session.add(conversation)
            elif conversation.tenant_id != tenant_id:
                raise CompanyAIError(
                    "unknown_conversation", "Conversation not found", 404
                )
            conversation.updated_at = now

            session.add(
                Message(
                    conversation_id=conversation_id,
                    role="user",
                    content=question,
                    created_at=now,
                )
            )
            session.add(
                Message(
                    conversation_id=conversation_id,
                    role="assistant",
                    content=response.answer,
                    sources_json=json.dumps([c.model_dump() for c in response.citations]),
                    grounded=response.grounded,
                    latency_ms=response.latency_ms,
                    created_at=now + timedelta(microseconds=1),
                )
            )
            session.commit()

    def list(
        self,
        limit: int = 50,
        offset: int = 0,
        *,
        tenant_id: str = DEFAULT_TENANT,
    ) -> list[ConversationSummary]:
        counts = (
            select(
                Message.conversation_id,
                func.count(Message.id).label("message_count"),
            )
            .group_by(Message.conversation_id)
            .subquery()
        )
        last_preview = (
            select(Message.content)
            .where(Message.conversation_id == Conversation.id)
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(1)
            .correlate(Conversation)
            .scalar_subquery()
        )
        with self.session_factory() as session:
            rows = session.execute(
                select(
                    Conversation,
                    func.coalesce(counts.c.message_count, 0),
                    last_preview,
                )
                .outerjoin(counts, counts.c.conversation_id == Conversation.id)
                .where(Conversation.tenant_id == tenant_id)
                .order_by(
                    Conversation.updated_at.desc(),
                    Conversation.created_at.desc(),
                )
                .limit(limit)
                .offset(offset)
            ).all()

        return [
            ConversationSummary(
                id=conversation.id,
                title=conversation.title,
                created_at=conversation.created_at,
                updated_at=conversation.updated_at or conversation.created_at,
                message_count=count,
                last_message_preview=(preview or "")[:_PREVIEW_CHARS] or None,
            )
            for conversation, count, preview in rows
        ]

    def get(
        self,
        conversation_id: str,
        limit: int = 200,
        offset: int = 0,
        *,
        tenant_id: str = DEFAULT_TENANT,
    ) -> ConversationDetail | None:
        with self.session_factory() as session:
            conversation = session.get(Conversation, conversation_id)
            if conversation is None or conversation.tenant_id != tenant_id:
                return None
            count = session.scalar(
                select(func.count(Message.id)).where(
                    Message.conversation_id == conversation_id
                )
            )
            messages = list(
                session.scalars(
                    select(Message)
                    .where(Message.conversation_id == conversation_id)
                    .order_by(Message.created_at.asc(), Message.id.asc())
                    .limit(limit)
                    .offset(offset)
                ).all()
            )

        return ConversationDetail(
            conversation=ConversationSummary(
                id=conversation.id,
                title=conversation.title,
                created_at=conversation.created_at,
                updated_at=conversation.updated_at or conversation.created_at,
                message_count=int(count or 0),
            ),
            messages=[self._message_out(message) for message in messages],
        )

    def rename(
        self,
        conversation_id: str,
        title: str,
        *,
        tenant_id: str = DEFAULT_TENANT,
    ) -> bool:
        with self.session_factory() as session:
            conversation = session.get(Conversation, conversation_id)
            if conversation is None or conversation.tenant_id != tenant_id:
                return False
            conversation.title = title.strip()
            session.commit()
            return True

    def delete(
        self,
        conversation_id: str,
        *,
        tenant_id: str = DEFAULT_TENANT,
    ) -> bool:
        with self.session_factory() as session:
            conversation = session.get(Conversation, conversation_id)
            if conversation is None or conversation.tenant_id != tenant_id:
                return False
            session.delete(conversation)
            session.commit()
            return True

    @staticmethod
    def _message_out(message: Message) -> MessageOut:
        citations: list[Citation] = []
        if message.sources_json:
            try:
                citations = [
                    Citation.model_validate(item)
                    for item in json.loads(message.sources_json)
                ]
            except (ValueError, TypeError):
                citations = []
        return MessageOut(
            id=message.id,
            role=message.role,
            content=message.content,
            citations=citations,
            grounded=message.grounded,
            latency_ms=message.latency_ms,
            created_at=message.created_at,
        )
