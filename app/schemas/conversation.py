from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from app.schemas.chat import Citation


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int = 0
    last_message_preview: str | None = None


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    citations: list[Citation] = Field(default_factory=list)
    grounded: bool | None = None
    latency_ms: int = 0
    created_at: datetime


class ConversationDetail(BaseModel):
    conversation: ConversationSummary
    messages: list[MessageOut]


class RenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=255)


class CapabilitiesResponse(BaseModel):
    file_types: list[str]
    max_upload_mb: int
