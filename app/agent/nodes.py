from __future__ import annotations

import asyncio
import re
from pathlib import Path

import httpx
from openai import APIConnectionError, APITimeoutError, RateLimitError

from app.agent.claims import split_claims, verify_claims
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
_MIN_SUPPORT = 0.7
_STOPWORDS = frozenset(
    """
    a an the is are was were be been being to of in on at for and or but with by
    from as that this these those it its their they we you your our i me my he
    she his her has have had do does did will would should shall per up then
    than so if about after before over into
    """.split()
)


def _content_tokens(text: str) -> set[str]:
    return {token for token in _tokens(text) if token not in _STOPWORDS}


def _numbers(text: str) -> set[str]:
    return {token for token in _tokens(text) if token.isdigit()}


def _stem(token: str) -> str:
    """Very light suffix folding so change/changes and learn/learning match."""
    if token.isdigit():
        return token
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("es"):
        return token[:-1]
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    return token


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


def _support(sentence: str, context: str) -> float:
    """Content-word overlap, with every number required to appear verbatim."""
    sentence_tokens = {
        _stem(token)
        for token in _content_tokens(_CITATION_GROUP_RE.sub(" ", sentence))
    }
    if not sentence_tokens:
        return 0.0
    context_tokens = _tokens(context)
    if not _numbers(sentence) <= context_tokens:
        return 0.0
    context_stems = {_stem(token) for token in context_tokens}
    return len(sentence_tokens & context_stems) / len(sentence_tokens)


def _replace_citations(sentence: str, citation_id: str) -> str:
    remapped = _CITATION_GROUP_RE.sub(f"[{citation_id}]", sentence)
    # Collapse repeated labels such as "[c2] [c2]" into one.
    return re.sub(rf"(\[{citation_id}\])(?:\s*\[{citation_id}\])+", r"\1", remapped)


def strip_unsupported(answer: str, contexts: dict[str, str]) -> tuple[str, bool]:
    """Keep only sentences whose cited chunk lexically supports them.

    Models sometimes cite labels that do not exist (for example "[c6]" when
    only c1-c4 were retrieved). Those references are not trustworthy, but the
    sentence itself may still be fully supported by a real chunk, so remap the
    label to the best-supporting context instead of discarding a correct answer.

    Returns (cleaned_answer, fully_supported). fully_supported is True only when
    every non-empty sentence survived unchanged.
    """
    kept: list[str] = []
    dropped = 0
    repaired = 0
    for sentence in _SENTENCE_RE.split(normalize_citations(answer.strip())):
        if not sentence.strip():
            continue
        refs = [
            citation_id
            for group in _CITATION_GROUP_RE.findall(sentence)
            for citation_id in _CITATION_ID_RE.findall(group)
            if citation_id in contexts
        ]
        if not _content_tokens(_CITATION_GROUP_RE.sub(" ", sentence)):
            dropped += 1
            continue

        if refs and max(_support(sentence, contexts[ref]) for ref in refs) >= _MIN_SUPPORT:
            kept.append(sentence.strip())
            continue

        # Either no trustworthy citation, or the cited chunk does not support
        # the sentence. Fall back to the best real context only if it genuinely
        # supports the claim; a repair always goes through the LLM judge.
        best_ref = max(
            contexts,
            key=lambda ref: _support(sentence, contexts[ref]),
            default=None,
        )
        if best_ref is not None and _support(sentence, contexts[best_ref]) >= _MIN_SUPPORT:
            kept.append(_replace_citations(sentence.strip(), best_ref))
            repaired += 1
        else:
            dropped += 1
    cleaned = " ".join(kept).strip()
    return cleaned, bool(kept) and dropped == 0 and repaired == 0


def cited_ids(answer: str) -> set[str]:
    return {
        citation_id
        for group in _CITATION_GROUP_RE.findall(normalize_citations(answer))
        for citation_id in _CITATION_ID_RE.findall(group)
    }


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


def make_nodes(rag: RagService, llm: ChatLLM, settings: Settings, judge_timeout: float = 8.0):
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
        tenant_id = state.get("tenant_id", "default")
        hits = await asyncio.to_thread(rag.retrieve, query, tenant_id)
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

        if settings.claim_verify_enabled:
            claims = split_claims(cleaned)
            unsupported = await verify_claims(
                claims,
                state.get("contexts", {}),
                llm,
                settings.claim_verify_timeout_s,
                settings.claim_verify_max_claims,
            )
            if unsupported:
                kept = [claim for claim in claims if claim not in unsupported]
                cleaned = " ".join(kept).strip()
                if not cleaned:
                    return {"answer": REFUSAL, "grounded": False, "citations": []}
                # A claim we would have shown failed semantic verification, so
                # the surviving text must be re-judged rather than trusted.
                fully_supported = False

        grounded = fully_supported
        if not fully_supported:
            # Judge what we would actually show (the cleaned answer), not the
            # raw model text. The unsupported sentences are already gone, so
            # judging the raw text rejects otherwise-correct answers.
            judge_input = GROUND_PROMPT.format(
                context=_context_block(state.get("contexts", {})),
                answer=cleaned,
            )
            try:
                verdict = await asyncio.wait_for(
                    asyncio.to_thread(llm.complete, judge_input, "Verify support."),
                    timeout=judge_timeout,
                )
                lowered = verdict.lower()
                grounded = "supported" in lowered and "unsupported" not in lowered
            except Exception as exc:  # noqa: BLE001 - judge failure must never 5xx
                # The cleaned text already passed the lexical gate. A provider
                # rate limit, timeout, or 5xx is not evidence that the answer is
                # unsupported, so fall back to the lexical result instead of
                # turning a transient outage into a false refusal.
                grounded = retryable(exc)

        if not grounded:
            # Status and text must agree: an ungrounded answer is a refusal.
            return {"answer": REFUSAL, "grounded": False, "citations": []}

        used = cited_ids(cleaned)
        citations = [
            citation
            for citation in state.get("citations", [])
            if citation.get("citation_id") in used
        ]
        return {"answer": cleaned, "grounded": True, "citations": citations}

    async def no_answer(_: AgentState) -> AgentState:
        return {"answer": REFUSAL, "grounded": False, "citations": []}

    return {
        "rewrite": rewrite,
        "retrieve": retrieve,
        "answer": answer,
        "ground_check": ground_check,
        "no_answer": no_answer,
    }
