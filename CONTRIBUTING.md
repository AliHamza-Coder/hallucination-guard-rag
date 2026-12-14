# Contributing

Thanks for taking the time to improve Hallucination Guard RAG. The project has one non-negotiable rule: **refuse rather than guess**.

## Setup

Requirements: Python 3.13+, [uv](https://docs.astral.sh/uv/), and a Groq API key for live runs.

```bash
git clone https://github.com/AliHamza-Coder/hallucination-guard-rag.git
cd hallucination-guard-rag
cp .env.example .env      # set GROQ_API_KEY and APP_API_KEY
make install
make migrate
make dev                  # http://127.0.0.1:8000/ui
```

Optional OCR support for scanned PDFs:

```bash
# Debian/Ubuntu also needs the system package: sudo apt-get install tesseract-ocr
make install-ocr
# then set OCR_ENABLED=true in .env
```

## Checks before opening a PR

```bash
make test        # unit + integration, no network
make lint        # Ruff
make typecheck   # mypy
```

All three run in CI under Python 3.13 with the frozen lockfile. A PR should pass them locally before review.

## Grounding invariants

Any change touching retrieval, prompts, citation handling, or `ground_check` must preserve these:

1. A sentence that is not supported by a retrieved chunk is never shown as an answer.
2. `grounded: false` always returns the refusal text with zero citations.
3. History is context, never evidence.
4. Citation labels are repaired only to a chunk that passes the support gate, and the judge re-checks repaired answers.
5. A provider outage falls back to the lexical gate; it is not treated as proof that an answer is unsupported.
6. The default-off behaviour of optional features (`RERANK_ENABLED`, `CLAIM_VERIFY_ENABLED`, `OCR_ENABLED`) stays unchanged.

Add a regression test for every fix or behaviour change in these areas. `tests/unit/test_grounding.py` is the reference for the gate.

## Code style

- Ruff line length is 100; `ruff check .` must be clean.
- `mypy app` must be clean; prefer typed dataclasses and protocols over `Any` where practical.
- Keep changes focused. Do not restructure unrelated files.
- Do not commit secrets, `data/`, or `.env`.

## Commit messages

Use Conventional Commits, for example:

```text
fix: reject answers with unverifiable numbers
feat: add optional local reranker
docs: document streaming endpoint
```

## Pull requests

- Describe the problem, the change, and the tests that cover it.
- Note any effect on latency, token usage, or the evaluation suite.
- If you change a prompt, explain which failure mode it addresses and add an eval or unit case.
- Never weaken the refusal gate to make a test pass.

## Reporting security issues

Please do not open a public issue for vulnerabilities. See [SECURITY.md](SECURITY.md).
