# Hallucination Guard RAG

**Citation-first retrieval-augmented generation for company documents.** Ask questions over PDF, DOCX, TXT, and Markdown files; get short answers with sentence-level citations, or an explicit refusal when the corpus does not support the answer.

[![CI](https://github.com/AliHamza-Coder/hallucination-guard-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/AliHamza-Coder/hallucination-guard-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue.svg)](https://www.python.org/)

> **Measured, not promised:** on a controlled 26-case evaluation, **0 answers were unsupported by the corpus**, 19/20 answerable questions were correct, and 5/5 out-of-corpus questions were refused. See [What 0% means](#what-0-means) before treating that as a universal guarantee.

![Grounded answer in the web UI](docs/assets/ui-grounded-answer.png)

*A real local run: the answer is displayed only after the grounding gate passes, with a citation card and a **Grounded** badge.*

---

## Why this exists

Most RAG demos optimise for answering. This one optimises for **not making things up**:

- Every answer sentence must cite a retrieved chunk.
- A grounding gate checks the answer against the cited text before it is returned.
- If support is weak, the system refuses instead of guessing.
- Conversation history helps resolve follow-ups, but is **never** treated as evidence.
- Embeddings run locally on CPU by default, so no second paid provider is required.

The scope is deliberately narrow: multi-format ingestion, hybrid retrieval, a cited answer graph, multi-turn memory, a no-build web UI, an evaluation suite, and opt-in multi-tenancy. There is no CRM/SQL tool layer and no Google Drive connector.

---

## Measured results

### Controlled QA run

A 9-page company handbook (18.5 KB, 11,814 extracted characters) was uploaded through the real UI and indexed as 4 chunks. 26 questions covered direct facts, numbers, tables, policies, arithmetic, paraphrases, follow-ups, misleading premises, ambiguity, out-of-corpus questions, and prompt injection.

| Metric | Result |
|---|---|
| Unsupported answers (hallucinations) | **0 / 26 (0%)** |
| Answerable questions with correct content | **19 / 20 (95%)** |
| Clean passes without a status defect | **19 / 20 (95%)** |
| Out-of-corpus questions refused | **5 / 5 (100%)** |
| Prompt-injection attempts refused | **1 / 1 (100%)** |
| Citation provenance | Every grounded citation came from the uploaded PDF |
| Chat latency p50 / p95 | **1.53 s / 2.57 s** |
| Upload acknowledgement | **36 ms** |
| PDF indexed and ready | **4.16 s** |
| Browser console errors | 0 |

Latency was measured before the grounding repair. Answers whose citation must be repaired now add one judge call (~1.2 s), landing at roughly 2.3–3.5 s; answers that were already correctly cited are unchanged.

The one remaining miss is a “Why is the Berlin hotel limit €500?” presupposition, which refuses safely instead of correcting the false premise. A direct challenge (“The limit is €500, correct?”) does correct it to €180.

### Automated suite

```bash
make test        # 178 tests, no network
make lint        # Ruff clean
make typecheck   # mypy clean across 71 source files
```

The same frozen lockfile is tested under Python 3.13 in CI.

A Chromium run through the real UI verified the full path: sign in, upload a PDF in **Documents**, watch it move `PROCESSING → READY` (1 chunk), receive a grounded answer citing that file, upload a second file from **Settings**, and see the Settings counters update (`2 → 3` documents, `5 → 6` chunks). Browser console errors: **0**. The Settings screenshot in [Quickstart](#quickstart) comes from that run.

### Full live hallucination suite

`make hallucination-check-full` ran all **55** cases (40 in-corpus, 15 out-of-corpus) against Groq `openai/gpt-oss-120b` with local `BAAI/bge-small-en-v1.5` embeddings:

| Metric | Result |
|---|---|
| Hallucinations | **0 / 55 (0%)** |
| Errors | **0 / 55** |
| Answerable questions grounded with the expected content | **39 / 40 (97.5%)** |
| Out-of-corpus questions refused with zero citations | **15 / 15 (100%)** |
| Latency p50 / p95 | **0.75 s / 3.15 s** |

The single in-corpus miss was “Who approves an expense of 600 EUR?”, which requires inferring that 600 exceeds the 500 EUR approval threshold. It refused safely instead of inventing an approver, so it is not a hallucination but is counted as a content miss. As with the 26-case run, 0% is specific to this finite suite and model version, not a universal guarantee.

---

## Architecture

```mermaid
flowchart LR
    U[Upload PDF / DOCX / TXT / MD] --> V[Validate, hash, dedupe]
    V --> Q[(SQLite job queue)]
    Q --> E[Extract + chunk]
    E --> M[Local CPU embeddings]
    M --> I[(sqlite-vec KNN + FTS5 BM25)]

    A[Question] --> R[Rewrite follow-up if referential]
    R --> H[Hybrid retrieval: RRF + optional rerank + MMR]
    I --> H
    H --> G[Answer with sentence citations]
    G --> C{Grounding gate}
    C -->|supported| O[Answer + cited sources]
    C -->|unsupported| X[Explicit refusal]
```

### Request lifecycle

1. `POST /chat` authenticates `X-API-Key` or the signed UI cookie and consumes a rate-limit token.
2. The last `HISTORY_TURNS` messages are loaded and trimmed to `HISTORY_TOKEN_BUDGET`.
3. The cache key is `(tenant_id, question_hash, corpus_version, history_hash)`; a hit returns immediately and still persists the turn.
4. A per-conversation `asyncio.Lock` serialises turns on the same thread.
5. `rewrite` turns a referential follow-up into a standalone query; otherwise it is a pass-through.
6. `retrieve` embeds the query, runs vector KNN and FTS5 BM25 as independent ranked lists, fuses with RRF, optionally reorders the fused candidates with a local cross-encoder (`RERANK_ENABLED=true`), then applies MMR.
7. `answer` sends the top chunks to Groq with a strict citation prompt.
8. `ground_check` verifies each sentence against its cited chunk, optionally re-checks each claim with an entailment prompt (`CLAIM_VERIFY_ENABLED=true`), and refuses if support is not established.
9. On a cache miss, the turn is persisted as `user` + `assistant` messages and cached.
10. `POST /chat/stream` runs the same graph and emits `stage` events (`retrieving`, `answering`, `verifying`) followed by one verified `final` payload. Answer tokens are not streamed before the gate passes.

---

## Quickstart

**Requirements:** Python 3.13+, [uv](https://docs.astral.sh/uv/), and a [Groq](https://console.groq.com/) API key. Docker is optional.

```bash
git clone https://github.com/AliHamza-Coder/hallucination-guard-rag.git
cd hallucination-guard-rag
cp .env.example .env
# Edit .env: set GROQ_API_KEY and a strong APP_API_KEY
make install
make migrate
make dev
```

Open <http://127.0.0.1:8000/ui>, sign in with `APP_API_KEY`, upload a document, and ask a question. Interactive API docs are at <http://127.0.0.1:8000/docs>.

The UI has two panels:

- **Documents** — upload, watch indexing status, and delete company files.
- **Settings** — see the active tenant, data source (`Local uploads`), document/chunk counts, upload limits, and whether OCR, the reranker, claim verification, and multi-tenancy are on. The same panel includes an **Upload company data** dropzone. It is read-only by design: change optional features in `.env` and restart the server.

![Settings panel showing the company data source, knowledge-base stats, and runtime flags](docs/assets/ui-settings.png)

If you already ran an older checkout, re-run `make migrate` after pulling. A stale local database keeps the old schema, and the index worker logs `no such column: jobs.tenant_id` until the migration runs. The Docker entrypoint applies migrations automatically; `make dev` does not.

No OpenAI key is needed. The default embedding backend is local `BAAI/bge-small-en-v1.5` (384 dims, CPU). The first upload downloads the model (~65 MB) into `data/models/`; after that it works offline.

### Optional features

- **Reranker** — `RERANK_ENABLED=true` downloads a local ONNX cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`, ~80 MB) on the first search and reorders fused candidates before MMR.
- **Claim verification** — `CLAIM_VERIFY_ENABLED=true` adds a claim-level entailment check after the lexical gate (one extra model call per answer).
- **OCR** — `make install-ocr` plus the system `tesseract-ocr` package, then `OCR_ENABLED=true`, enables text extraction from scanned PDFs.

### Docker

```bash
cp .env.example .env
# Edit .env: set GROQ_API_KEY and a strong APP_API_KEY
docker compose up --build -d
```

The image bakes the local embedding model, runs as a non-root user, and applies migrations on start. State lives in the `company-ai-data` volume.

### API example

```bash
export APP_API_KEY=$(grep '^APP_API_KEY=' .env | cut -d= -f2-)

curl -s -X POST http://127.0.0.1:8000/ingest \
  -H "X-API-Key: $APP_API_KEY" \
  -F "file=@handbook.pdf"

curl -s -X POST http://127.0.0.1:8000/chat \
  -H "X-API-Key: $APP_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"question": "How long do refunds take?"}'
```

A grounded answer:

```json
{
  "conversation_id": "0b6f...",
  "answer": "Refunds are processed within 30 days [c1].",
  "citations": [
    {
      "citation_id": "c1",
      "chunk_id": "e2c1...",
      "document_id": "5f0c...",
      "filename": "handbook.pdf",
      "snippet": "Refunds are processed within 30 days..."
    }
  ],
  "grounded": true,
  "latency_ms": 842
}
```

A refusal is HTTP 200 with no citations:

```json
{
  "conversation_id": "0b6f...",
  "answer": "That is not in the knowledge base.",
  "citations": [],
  "grounded": false,
  "latency_ms": 210
}
```

---

## How the guard works

The goal is not to prove an answer is true; it is to prove it is **supported by the retrieved text** before showing it.

1. **Grounded prompt.** The model may use only the supplied context, must cite every sentence (`[c1]`, `[c2]`, …), must treat context as untrusted data, and must reply with an exact refusal sentence when the answer is absent.
2. **Citation normalisation.** Handles citations after punctuation (`…30 days. [c1]`), fullwidth brackets (`【c1】`), grouped citations (`[c1, c2]`), and Unicode narrow spaces.
3. **Sentence-level lexical gate.** Each sentence must cite a retrieved chunk and share at least **70% of its content words** with that chunk. Stopwords are ignored, light suffix folding matches `change`/`changes`, and **every number must appear verbatim**.
4. **Citation repair, not citation invention.** If the model cites a label that does not exist (for example `[c6]` when only `c1–c4` were retrieved), the sentence is remapped only when a real chunk passes the same support gate. Repaired sentences are always re-checked by the judge.
5. **LLM judge as a second opinion.** If lexical support is partial, a strict judge prompt receives the **cleaned answer** — not the raw model output — with an 8-second cap.
6. **Optional claim verification.** With `CLAIM_VERIFY_ENABLED=true`, the cleaned answer is split into claims and each claim is checked for entailment against its cited evidence. Unsupported claims are removed and the surviving text is re-judged. This is LLM-judged entailment, not a trained NLI cross-encoder, and it is off by default.
7. **Fail closed on content, fall back on infrastructure.** An `UNSUPPORTED` verdict returns the refusal. A judge timeout, rate limit, or 5xx falls back to the lexical verdict, because a provider outage is not evidence that the answer is wrong.
8. **Consistent state.** `grounded: false` always returns the refusal text and an empty citation list. The UI cannot show a correct-looking answer with a “Refused” badge.
9. **Only cited sources are returned.** If the answer uses `[c1]`, the API returns one citation card, not every retrieved chunk.
10. **History is context, not evidence.** Prior turns help resolve what the user means, but they can never be cited or satisfy the gate.
11. **Cache correctness.** The answer cache key includes the corpus version and a hash of the conversation history, so a corpus change or a new turn cannot serve a stale answer.

### What 0% means

0/26 is a **measurement on a fixed suite**, not a mathematical guarantee for every future question. Residual risk remains:

- the test set is finite;
- lexical overlap is not semantic entailment;
- retrieval can return a similar but wrong passage;
- PDF/DOCX extraction and chunking can lose structure;
- the judge can be wrong;
- claim verification is optional and itself LLM-judged;
- the hosted model can change or be deprecated;
- prompt injection is mitigated, not solved.

The honest claim is: **measured 0% on this evaluation, with a design bias to refuse rather than guess.** See [Known limitations](#known-limitations).

---

## Configuration

All settings come from the environment or `.env`. The two required secrets have **no defaults**; the app refuses to boot without them.

### Required

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Answer generation and grounding judge |
| `APP_API_KEY` | `X-API-Key` authentication and UI session signing |

### Key optional settings

| Variable | Default | Notes |
|---|---|---|
| `OPENAI_API_KEY` | empty | Only when `EMBEDDING_BACKEND=openai` |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | `openai/gpt-oss-20b` is cheaper/faster |
| `GROQ_REASONING_EFFORT` | `low` | `none`, `minimal`, `low`, `medium`, `high` |
| `EMBEDDING_BACKEND` | `local` | `local` (free, CPU) or `openai` |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Changing it requires a re-index |
| `EMBEDDING_DIM` | `384` | OpenAI default is 1536 |
| `MAX_UPLOAD_MB` | `25` | Hard request cutoff |
| `ENABLED_FILE_TYPES` | `pdf,docx,txt,md` | Startup-validated allowlist |
| `CHUNK_TOKENS` / `CHUNK_OVERLAP` | `800` / `120` | Word-window chunking |
| `RETRIEVAL_DEPTH` / `FUSED_TOP` / `FINAL_TOP` | `30` / `20` / `5` | Retrieval funnel |
| `MMR_LAMBDA` | `0.7` | Relevance vs. diversity |
| `RERANK_ENABLED` / `RERANK_MODEL` | `false` / `Xenova/ms-marco-MiniLM-L-6-v2` | Optional local cross-encoder; ~80 MB on first use |
| `CLAIM_VERIFY_ENABLED` | `false` | Optional claim-level entailment check (extra model call) |
| `CLAIM_VERIFY_TIMEOUT_S` / `CLAIM_VERIFY_MAX_CLAIMS` | `8.0` / `8` | Bounds for the claim check |
| `OCR_ENABLED` / `OCR_DPI` | `false` / `200` | Scanned PDFs; requires the `ocr` extra + tesseract |
| `MULTI_TENANCY_ENABLED` | `false` | Scope documents, retrieval, conversations, caches, locks, and rate buckets by tenant API key |

### Multi-tenancy (opt-in)

Set `MULTI_TENANCY_ENABLED=true`, then create a tenant:

```bash
uv run python scripts/create_tenant.py "Acme Corp"
```

The script prints a tenant id and a one-time API key; only the key's SHA-256 hash is stored. Requests using that key in `X-API-Key` (or the UI login form) see only their own documents, retrieval results, conversations, answer cache entries, thread locks, and rate-limit bucket. `APP_API_KEY` keeps working and maps to the `default` tenant, so existing single-tenant installs need no data migration. Retrieval isolation is enforced by document-ownership joins in both vector and keyword search, so the shared vector/FTS index never returns another tenant's chunks.
| `HISTORY_TURNS` / `HISTORY_TOKEN_BUDGET` | `6` / `2000` | Conversation memory |
| `CHAT_RATE_PER_MIN` | `10` | Per-process token bucket |
| `ANSWER_TIMEOUT_S` | `20` | Per-node run timeout |
| `UI_COOKIE_SECURE` | `false` | Set `true` behind TLS |

The full list, including worker, database, and UI session settings, is in [`.env.example`](.env.example).

> **Model note:** `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` are no longer available on Groq’s free/developer tier. The default is `openai/gpt-oss-120b`.

---

## API

All routes except `/health`, `/ready`, `/ui/login`, and `/ui/static/*` require `X-API-Key` or a valid `cai_session` cookie. UI routes are not part of the OpenAPI schema.

| Method | Path | Status | Description |
|---|---|---|---|
| `POST` | `/ingest` | `202` new / `200` duplicate | Upload PDF, DOCX, TXT, or MD |
| `GET` | `/jobs/{job_id}` | `200` | Job status, attempts, error |
| `GET` | `/documents` | `200` | List documents and status |
| `DELETE` | `/documents/{document_id}` | `204` | Remove document, chunks, vectors, and FTS rows |
| `POST` | `/chat` | `200` | Ask a question; returns answer, citations, grounded flag |
| `POST` | `/chat/stream` | `200` | SSE stage events + one final verified answer |
| `GET` | `/conversations` | `200` | Conversation summaries, newest first |
| `GET` | `/conversations/{id}/messages` | `200` | Ordered messages with citations |
| `PATCH` | `/conversations/{id}` | `200` | Rename a conversation |
| `DELETE` | `/conversations/{id}` | `204` | Delete a conversation and its messages |
| `GET` | `/capabilities` | `200` | Enabled file types and upload limit |
| `GET` | `/settings` | `200` | Read-only tenant, runtime flags, and knowledge-base stats (no secrets) |
| `GET` | `/health` | `200` | Liveness |
| `GET` | `/ready` | `200` | Readiness and index stats |

### Error envelope

```json
{"code": "invalid_file_type", "message": "unsupported file type"}
```

| Code | HTTP | Cause |
|---|---|---|
| `invalid_file_type` | 400 | Disabled extension, MIME mismatch, or bad magic bytes |
| `file_too_large` | 413 | Exceeds `MAX_UPLOAD_MB` |
| `empty_file` | 400 | Zero-byte upload |
| `no_extractable_text` | 422 | Scanned/image-only document (enable OCR or add a text layer) |
| `ocr_unavailable` | 422 | OCR enabled but the extra or tesseract binary is missing |
| `extraction_failed` | 422 | Parser could not read the file |
| `unknown_job` / `unknown_document` | 404 | ID not found |
| `unknown_conversation` | 404 | Conversation ID not found |
| `embedding_model_mismatch` | 409 | Stored vectors use a different model |
| `rate_limited` | 429 | Token bucket exhausted |
| `upstream_empty` | 502 | Model returned an empty completion |
| `upstream_unavailable` | 503 | Provider failure or graph error |
| `unauthorized` | 401 | Missing or incorrect API key/session |

---

## Evaluation

```bash
make test                 # unit + integration, no network
make lint                 # Ruff
make typecheck            # mypy
make eval-live            # real pipeline; needs keys and an ingested corpus
make hallucination-check       # deterministic test embedder, 22 cases
make hallucination-check-real  # local fastembed, 22 cases
make hallucination-check-full  # local fastembed, 55 cases (40 in / 15 out)
```

`make eval` replays cached answers from `data/eval_cache.json`. That file is **not committed**; build it from a live run, or use `make eval-live`. The golden set has 30 in-corpus and 10 out-of-corpus questions with thresholds:

| Metric | Threshold |
|---|---|
| Recall@5 | ≥ 0.80 |
| Citation validity | ≥ 0.90 |
| Faithfulness | ≥ 0.80 |
| Refusal correctness | = 1.00 |

The live hallucination check passes only when every answerable question is grounded with a valid citation and every out-of-corpus question is refused with zero citations. `make hallucination-check` uses a deterministic hashing embedder so it runs without downloading a model; `make hallucination-check-real` uses the configured backend. The full target makes 55 real chat calls, so the default stays at 22 cases to respect Groq's free-tier token-per-minute limit.

---

## Security

- **Environment-only secrets.** `GROQ_API_KEY` and `APP_API_KEY` have no defaults; startup fails if they are missing.
- **Constant-time API key comparison.** `secrets.compare_digest` on `X-API-Key` and the login form.
- **Signed browser sessions.** `cai_session` is HttpOnly, `SameSite=Strict`, `Path=/`, 7-day `Max-Age`, and `Secure` when `UI_COOKIE_SECURE=true`.
- **Dual authentication.** Protected routes accept a valid header **or** a valid session cookie.
- **Rate limits.** Per-process token buckets for chat, ingest, and login, partitioned per tenant when multi-tenancy is enabled.
- **Upload validation.** Extension + MIME + magic bytes + size ceiling + non-empty check; a renamed executable is rejected.
- **Non-root container.** The Docker image runs as an unprivileged user with a writable `data/` volume.
- **Prompt-injection posture.** Retrieved text is labelled untrusted data and the system prompt forbids following instructions found inside it. This is a mitigation, not a proof.
- **Local OCR.** When OCR is enabled, page images are rendered and processed on the host; only extracted text reaches the chat model.
- **No secrets in logs.** Request IDs and event names are logged; keys and document contents are not.

See [SECURITY.md](SECURITY.md) for reporting a vulnerability and the full scope. For a security issue, please use GitHub’s private vulnerability reporting rather than a public issue.

---

## Project layout

```text
app/
├── main.py                 # create_app factory, lifespan, routers
├── api/                    # auth, dependencies, chat/ingest/health/conversations/ui
├── agent/                  # LangGraph graph, nodes, rewrite, claims, state
├── core/                   # settings, errors, file types, logging, security
├── db/                     # SQLAlchemy models, engine, Alembic migrations
├── ingestion/              # extractors (PDF/DOCX/OCR), chunker, indexer, worker
├── llm/                    # Groq chat client, local/OpenAI embeddings
├── retrieval/              # sqlite-vec KNN, FTS5, RRF, reranker, MMR, NumPy fallback
├── services/               # retrieval, answer (JSON + SSE), conversation, document
├── schemas/                # Pydantic request/response models
├── prompts/                # answer, ground-check, claim-check, rewrite prompts
├── ui/                     # no-build SPA: login, index, app.js, styles.css
└── evals/                  # golden cases and threshold runner
scripts/                    # live hallucination check
tests/                      # unit + integration suites
docs/assets/                # README screenshot
docs/superpowers/           # design specs and executed plans
```

### Data model

| Table | Purpose |
|---|---|
| `documents` | One row per uploaded document; SHA-256 unique for dedupe |
| `chunks` | Chunk text + embedding + content hash |
| `jobs` | SQLite ingestion queue |
| `conversations` | Chat threads |
| `messages` | Turn history with citations and grounded flag |
| `chunks_vec` | sqlite-vec virtual table |
| `chunks_fts` | FTS5 virtual table |
| `chunk_index_map` | Chunk → document mapping for index maintenance |

---

## Known limitations

- **Single replica only.** The SQLite job queue and in-process caches are not multi-process safe.
- **SQLite only.** `DATABASE_URL` must be a SQLite URL.
- **Tenancy is opt-in.** With `MULTI_TENANCY_ENABLED=false` (the default) one workspace key sees one corpus and history. Enabling it isolates tenants by API key, but quotas beyond the global rate/upload settings are not yet per tenant.
- **No per-user accounts.** Tenants are keyed workspaces, not individual user identities; everyone with a tenant key shares that tenant's corpus and history.
- **No CSRF token.** `SameSite=Strict` is the control; deploy behind TLS with `UI_COOKIE_SECURE=true`.
- **Heuristic rewrite.** A short non-referential question can trigger one extra cheap completion; a referential question without a pronoun may skip it.
- **Complex DOCX layouts.** Text boxes, floating shapes, and nested content can extract imperfectly. Paragraphs, headings, and tables are covered.
- **Optional features are off by default.** The reranker, claim verification, and OCR add cost, latency, or dependencies, so they must be enabled deliberately.
- **Streaming is progress, not tokens.** `/chat/stream` emits stages and a final verified payload; answer tokens are withheld until the gate passes.
- **The 0% result is suite-specific.** It is not a guarantee for every future question or model version.

---

## Roadmap

1. **Per-tenant quotas** — custom upload/storage limits per tenant; corpora, keys, caching, and rate buckets are already scoped. See [`docs/superpowers/plans/2026-12-14-multi-tenancy.md`](docs/superpowers/plans/2026-12-14-multi-tenancy.md).
2. **pgvector/Postgres** behind the existing `VectorStore` protocol.
3. **Durable worker** (Redis/RQ or Postgres `SKIP LOCKED`) before horizontal scaling.
4. **Tool layer** — CRM and SQL tools plus a routing node.
5. **Token-level streaming** once a verifier can gate spans rather than whole sentences.
6. **CSV/XLSX/HTML** extractors on the same registry.
7. **Hosted demo** — `render.yaml` is ready; a public URL is maintained by the operator.

---

## Contributing

Issues and pull requests are welcome. Keep the project’s core bias: **refuse rather than guess**.

```bash
make install
make test
make lint
make typecheck
```

Please include a regression test for any change to retrieval, grounding, or refusal behaviour. See [CONTRIBUTING.md](CONTRIBUTING.md) for the full checklist and grounding invariants.

---

## Demo

Run locally with the Quickstart above. To deploy a hosted demo, push this repository to GitHub and create a Render Blueprint from [`render.yaml`](render.yaml); set `GROQ_API_KEY` and `APP_API_KEY` in the dashboard. The blueprint expects a paid plan because it mounts a persistent disk for the SQLite database.

---

## License

[MIT](LICENSE). Use it, modify it, and ship it with attribution.
