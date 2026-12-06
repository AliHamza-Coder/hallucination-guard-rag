from __future__ import annotations

import asyncio
import re
from pathlib import Path

import httpx
from openai import APIConnectionError, APITimeoutError, RateLimitError

from app.agent.rewrite import is_referential
from app.agent.state import AgentState
from app.core.config import Settings
from app.llm.client import ChatLLM
from app.services.rag_service import RagService

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"
ANSWER_PROMPT = (PROMPTS / "answer.md").read_text(encoding="utf-8")
GROUND_PROMPT = (PROMPTS / "ground_check.md").read_text(encoding="utf-8")
REWRITE_PROMPT = (PROMPTS / "rewrite.md").read_text(encoding="utf-8")
REFUSAL = "That is not in the knowledge base."

_CITATION_GROUP_RE = re.compile(r"\[([^\]]*c\d+[^\]]*)\]")
_CITATION_ID_RE = re.compile(r"c\d+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_TRAILING_CITATION_RE = re.compile(r"([.!?])\s*((?:\[[^\]]*c\d+[^\]]*\]\s*)+)")
_BRACKET_VARIANTS_RE = re.compile(
    r"[【［〔「『（(｛{]\s*(c\d+(?:\s*[,，]\s*c\d+)*)\s*[】］〕」』）)｝}]"
)
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_MIN_SUPPORT = 0.6


def normalize_citations(answer: str) -> str:
    """Normalize citation spelling and placement before grounding.

    Models emit "Refunds take 30 days. [c1]", fullwidth "【c1】", and grouped
    "[c1, c2]" citations. Without normalization, the sentence splitter sees the
    citation as a separate, content-free sentence and drops the real claim.
    """
    text = _BRACKET_VARIANTS_RE.sub(r"[\1]", answer)

    def _swap(match: re.Match[str]) -> str:
        punctuation, citations = match.group(1), match.group(2).strip()
        return f" {citations}{punctuation}"

    return _TRAILING_CITATION_RE.sub(_swap, text)


def retryable(exc: BaseException) -> bool:
    if isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError)):
        return True
    if isinstance(exc, httpx.TimeoutException):
        return True
    status = getattr(getattr(exc, "response", None), "status_code", 0)
    return bool(status and status >= 500)


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in _TOKEN_RE.findall(text)}


def strip_unsupported(answer: str, contexts: dict[str, str]) -> tuple[str, bool]:
    """Keep only sentences whose cited chunk lexically supports them.

    Returns (cleaned_answer, fully_supported). fully_supported is True only when
    every non-empty sentence survived.
    """
    kept: list[str] = []
    dropped = 0
    for sentence in _SENTENCE_RE.split(normalize_citations(answer.strip())):
        if not sentence.strip():
            continue
        refs = [
            citation_id
            for group in _CITATION_GROUP_RE.findall(sentence)
            for citation_id in _CITATION_ID_RE.findall(group)
            if citation_id in contexts
        ]
        if not refs:
            dropped += 1
            continue
        sentence_tokens = _tokens(_CITATION_GROUP_RE.sub(" ", sentence))
        if not sentence_tokens:
            dropped += 1
            continue
        best = max(
            len(sentence_tokens & _tokens(contexts[ref])) / len(sentence_tokens)
            for ref in refs
        )
        if best >= _MIN_SUPPORT:
            kept.append(sentence.strip())
        else:
            dropped += 1
    cleaned = " ".join(kept).strip()
    return cleaned, bool(kept) and dropped == 0


def _context_block(contexts: dict[str, str]) -> str:
    return "\n\n".join(f"[{label}] {text}" for label, text in contexts.items())


def _history_block(history: list[dict[str, str]]) -> str:
    if not history:
        return "(no previous turns)"
    lines: list[str] = []
    for turn in history:
        role = "User" if turn.get("role") == "user" else "Assistant"
        content = (turn.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "(no previous turns)"


def make_nodes(rag: RagService, llm: ChatLLM, settings: Settings, judge_timeout: float = 2.0):
    async def rewrite(state: AgentState) -> AgentState:
        question = state["question"]
        history = state.get("history") or []
        if not settings.rewrite_enabled or not history or not is_referential(question):
            return {"standalone_question": question, "rewritten": False}

        prompt = REWRITE_PROMPT.format(
            history=_history_block(history),
            question=question,
        )
        try:
            text = await asyncio.wait_for(
                asyncio.to_thread(llm.complete, prompt, question, 128),
                timeout=settings.rewrite_timeout_s,
            )
            cleaned = text.strip().strip("\"'").splitlines()[0].strip()
            return {
                "standalone_question": cleaned[:500] or question,
                "rewritten": bool(cleaned),
            }
        except Exception:  # noqa: BLE001 - rewrite failure must never 5xx
            return {"standalone_question": question, "rewritten": False}

    async def retrieve(state: AgentState) -> AgentState:
        query = state.get("standalone_question") or state["question"]
        hits = await asyncio.to_thread(rag.retrieve, query)
        contexts = {f"c{i + 1}": hit.content for i, hit in enumerate(hits)}
        citations = [
            {
                "citation_id": f"c{i + 1}",
                "chunk_id": hit.chunk_id,
                "document_id": hit.document_id,
                "filename": hit.filename,
                "snippet": hit.content[:300],
            }
            for i, hit in enumerate(hits)
        ]
        return {
            "contexts": contexts,
            "chunk_ids": [hit.chunk_id for hit in hits],
            "citations": citations,
        }

    async def answer(state: AgentState) -> AgentState:
        prompt = ANSWER_PROMPT.format(
            context=_context_block(state["contexts"]),
            history=_history_block(state.get("history") or []),
            question=state["question"],
        )
        text = await asyncio.to_thread(llm.complete, prompt, state["question"])
        return {"answer": text}

    async def ground_check(state: AgentState) -> AgentState:
        cleaned, fully_supported = strip_unsupported(
            state.get("answer", ""), state.get("contexts", {})
        )
        if not cleaned:
            return {"answer": REFUSAL, "grounded": False, "citations": []}

        grounded = fully_supported
        if not fully_supported:
            judge_input = GROUND_PROMPT.format(
                context=_context_block(state.get("contexts", {})),
                answer=state.get("answer", ""),
            )
            try:
                verdict = await asyncio.wait_for(
                    asyncio.to_thread(llm.complete, judge_input, "Verify support."),
                    timeout=judge_timeout,
                )
                lowered = verdict.lower()
                grounded = "supported" in lowered and "unsupported" not in lowered
            except Exception:  # noqa: BLE001 - judge failure must never 5xx
                grounded = False

        return {
            "answer": cleaned,
            "grounded": grounded,
            "citations": state.get("citations", []) if grounded else [],
        }

    async def no_answer(_: AgentState) -> AgentState:
        return {"answer": REFUSAL, "grounded": False, "citations": []}

    return {
        "rewrite": rewrite,
        "retrieve": retrieve,
        "answer": answer,
        "ground_check": ground_check,
        "no_answer": no_answer,
    }
