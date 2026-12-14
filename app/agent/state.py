from __future__ import annotations

from typing import TypedDict


class AgentState(TypedDict, total=False):
    tenant_id: str
    question: str
    history: list[dict[str, str]]
    standalone_question: str
    rewritten: bool
    chunk_ids: list[str]
    contexts: dict[str, str]
    citations: list[dict]
    answer: str
    grounded: bool
    error: str
