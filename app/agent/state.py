from __future__ import annotations

from typing import TypedDict


class AgentState(TypedDict, total=False):
    question: str
    chunk_ids: list[str]
    contexts: dict[str, str]
    citations: list[dict]
    answer: str
    grounded: bool
    error: str
