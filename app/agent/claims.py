from __future__ import annotations

import asyncio
import re
from pathlib import Path

from app.core.logging import get_logger
from app.llm.client import ChatLLM

PROMPT = (
    Path(__file__).resolve().parent.parent / "prompts" / "claim_check.md"
).read_text(encoding="utf-8")

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_CITATION_GROUP_RE = re.compile(r"\[([^\]]*c\d+[^\]]*)\]")
_CITATION_ID_RE = re.compile(r"c\d+")
_VERDICT_RE = re.compile(
    r"^\s*(\d+)\s*[.):\-]?\s*(UNSUPPORTED|SUPPORTED)\b",
    re.IGNORECASE | re.MULTILINE,
)

log = get_logger("claims")


def split_claims(answer: str) -> list[str]:
    """Split a cleaned answer into sentence-level claims."""
    return [sentence.strip() for sentence in _SENTENCE_RE.split(answer.strip()) if sentence.strip()]


def cited_refs(claim: str) -> list[str]:
    return [
        citation_id
        for group in _CITATION_GROUP_RE.findall(claim)
        for citation_id in _CITATION_ID_RE.findall(group)
    ]


def parse_verdicts(raw: str, count: int) -> list[bool] | None:
    """Parse ``N SUPPORTED|UNSUPPORTED`` lines; None when the shape is unknown."""
    found: dict[int, bool] = {}
    for match in _VERDICT_RE.finditer(raw):
        index = int(match.group(1))
        if 1 <= index <= count:
            found[index] = match.group(2).upper() == "SUPPORTED"
    if len(found) != count:
        return None
    return [found[index] for index in range(1, count + 1)]


def _evidence_block(claims: list[str], contexts: dict[str, str]) -> str:
    used = {
        ref
        for claim in claims
        for ref in cited_refs(claim)
        if ref in contexts
    }
    if not used:
        used = set(contexts)
    return "\n\n".join(f"[{ref}] {contexts[ref]}" for ref in sorted(used))


def _claims_block(claims: list[str]) -> str:
    return "\n".join(f"{index}. {claim}" for index, claim in enumerate(claims, start=1))


async def verify_claims(
    claims: list[str],
    contexts: dict[str, str],
    llm: ChatLLM,
    timeout: float,
    max_claims: int,
) -> set[str]:
    """Return the claims judged unsupported.

    Only the first ``max_claims`` claims are checked, so a verbose answer cannot
    turn into an unbounded second model call. Overflow claims keep the lexical
    verdict. Any provider or parse failure returns an empty set: this is a second
    opinion, not a replacement for the fail-closed lexical gate.
    """
    checked = claims[: max(max_claims, 0)]
    if not checked:
        return set()

    prompt = PROMPT.format(
        evidence=_evidence_block(checked, contexts),
        claims=_claims_block(checked),
    )
    try:
        raw = await asyncio.wait_for(
            asyncio.to_thread(llm.complete, prompt, "Verify each claim."),
            timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001 - never turn a verifier outage into a refusal
        log.warning("claim_verify_failed", error=str(exc))
        return set()

    verdicts = parse_verdicts(raw, len(checked))
    if verdicts is None:
        log.warning("claim_verify_unparseable", response=raw[:200])
        return set()

    return {
        claim
        for claim, supported in zip(checked, verdicts, strict=True)
        if not supported
    }
