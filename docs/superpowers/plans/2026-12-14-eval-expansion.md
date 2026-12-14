# Evaluation Expansion Plan

**Goal:** Expand the evaluation surface beyond the original 26 cases — larger golden set, larger live hallucination corpus, more paraphrase and out-of-corpus coverage, and invariant tests.

**Architecture:** Keep the offline golden runner shape unchanged; grow `app/evals/test_cases.py` to 30 in-corpus + 10 out-of-corpus. Grow the live check (`scripts/live_hallucination_check.py`) corpus to 20 facts, 40 in-corpus questions, and 15 out-of-corpus questions. Add a full-run Make target. Add unit tests that lock counts, uniqueness, and coverage.

**Tech Stack:** pytest, existing `EvalCase` dataclass and live check harness.

**Spec:** User-requested improvement list (2026-12-14).

## Files

- Modify: `app/evals/test_cases.py` — add paraphrase and refusal cases (40 total).
- Modify: `scripts/live_hallucination_check.py` — expand `CORPUS`, `IN_CORPUS`, `OUT_OF_CORPUS`.
- Modify: `Makefile` — add `hallucination-check-full` (40 in / 15 out) and update default to 22.
- Create: `tests/unit/test_eval_cases.py` — counts, uniqueness, source token coverage.
- Modify: `README.md` — update evaluation numbers and commands.

## Tasks

- [ ] **Task 1: Golden set** — 30 in-corpus cases covering refunds/shipping paraphrases; 10 out-of-corpus unanswerable questions.
- [ ] **Task 2: Live check corpus** — add holiday, sick leave, remote work, equipment, data retention, incident reporting, procurement, and training sections; add matching `IN_CORPUS` keyword checks; add 5 more out-of-corpus questions.
- [ ] **Task 3: Tests** — assert 40 golden cases, unique questions, every in-corpus expectation non-empty, every out-of-corpus expectation `None`; assert live corpus has ≥ 40 in-corpus and ≥ 15 out-of-corpus cases with no duplicate questions.
- [ ] **Task 4: Docs + Makefile** — document `make hallucination-check-full`; note live runs consume Groq TPM.

## Acceptance

- `uv run pytest tests/unit/test_eval_cases.py` passes.
- Existing runner tests still pass.
- `make hallucination-check` still runs 22 cases by default; full target runs 55.
