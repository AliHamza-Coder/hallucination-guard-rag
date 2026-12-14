# Optional Claim Extraction and Entailment Verification Plan

**Goal:** Add an optional second verification layer that extracts claims from the cleaned answer and checks each claim for semantic support against its cited evidence.

**Architecture:** A new `app/agent/claims.py` splits the cleaned answer into claims, groups each claim with its cited chunk, and asks the existing chat model for a strict per-claim `SUPPORTED` / `UNSUPPORTED` verdict. Unsupported claims are dropped before the answer is returned; if none remain, the guard refuses. Disabled by default (`CLAIM_VERIFY_ENABLED=false`) so it does not add latency/cost unless opted in. This is LLM-judged entailment, not a local NLI cross-encoder; the gate remains fail-closed on content and falls back to the lexical result on infrastructure/parse failure.

**Tech Stack:** Python 3.13, existing `ChatLLM`, pytest.

**Spec:** User-requested improvement list (2026-12-14).

## Files

- Create: `app/agent/claims.py` — `split_claims`, `parse_verdicts`, `verify_claims`.
- Modify: `app/agent/nodes.py` — invoke verification in `ground_check` when enabled; drop unsupported claims; recompute citations.
- Modify: `app/core/config.py` — `claim_verify_enabled`, `claim_verify_timeout_s`, `claim_verify_max_claims`.
- Modify: `.env.example` — document flags.
- Create: `tests/unit/test_claims.py` — splitting, verdict parsing, unsupported claim removal, fallback on failure.

## Interfaces

- `split_claims(answer: str) -> list[str]`
- `parse_verdicts(raw: str, count: int) -> list[bool] | None`
- `async def verify_claims(claims, contexts, llm, timeout, max_claims) -> set[str]` returns the unsupported claims; returns empty set when the call fails or the verdict count is unparseable.

## Tasks

- [ ] **Task 1: Failing tests** — split answers with citations; parse `1 SUPPORTED` / `2 UNSUPPORTED`; a fake LLM marks one claim unsupported and it is removed from the final answer; a raising LLM leaves the lexical answer intact.
- [ ] **Task 2: Implement `claims.py`** with a strict prompt (`app/prompts/claim_check.md`) and bounded claim count (overflow claims are checked too? No — overflow claims are retained only if lexical gate passed; document cap).
- [ ] **Task 3: Integrate into `ground_check`** after lexical cleaning and before citation filtering.
- [ ] **Task 4: Tests + lint + mypy.**

## Acceptance

- Default-off behaviour is identical to today.
- Enabled + LLM says `UNSUPPORTED` for one claim → that claim is removed and remaining citations are still valid.
- Enabled + LLM error → no false refusal relative to the lexical gate.
