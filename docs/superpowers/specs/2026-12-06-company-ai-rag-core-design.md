# Company AI — RAG Core (v1) Design

Status: Approved pending user review
Date: 2026-12-06
Scope: Phase 1 of the `company-ai-agent` project

## 1. Purpose

A single-tenant internal assistant that answers questions over a company document
set (PDFs) with **cited, grounded answers** and an honest refusal when the corpus
does not contain the answer. v1 is the retrieval-augmented-generation core; CRM
and SQL integrations, Google Drive sync, and the multi-tool agent router are
explicit later phases.

## 2. Goals

- Upload a PDF, have it indexed asynchronously, and query it via one HTTP API.
- Every answer carries citations (document, chunk, snippet) and a grounded flag.
- Out-of-corpus questions are refused, not hallucinated.
- Secrets never live in code; ingestion is idempotent; the vector store is
  swappable (SQLite now, pgvector later) behind an interface.
- Unit + integration tests and a runnable eval suite with pass thresholds.

## 3. Non-goals (v1)

- CRM API tool, SQL tool, Google Drive ingestion.
- Multi-step tool-using agent (router/grader loop), human-in-the-loop approvals.
- Multi-user accounts or multi-tenancy; per-user document isolation.
- Web UI.
- Hosted vector database.

Each non-goal has a reserved seam in the structure so it is an addition, not a
rewrite.

## 4. Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Framework | FastAPI + Pydantic v2 | Diagram already assumes it; OpenAPI for free |
| Agent runtime | LangGraph 1.2.x (linear graph, async nodes) | Native retry/timeout/recursion policies; timeouts apply to async nodes only |
| Chat model | Groq `openai/gpt-oss-120b` (default), `openai/gpt-oss-20b` config alt | Llama models left self-serve on 2026-08-16; GPT-OSS are the production-priced models |
| Embeddings | OpenAI `text-embedding-3-small` | Still OpenAI's current model; cheapest credible default |
| Retrieval | Hybrid: SQLite FTS5 (BM25) + vector, fused with RRF, MMR | Vector-only misses names, codes, numbers (BEIR/2026 production guidance) |
| Vector store v1 | `sqlite-vec` (exact KNN), numpy fallback adapter | In-DB exact search, ~37 ms/100k; pre-1.0 so isolated behind protocol |
| Conversation state | LangGraph `SqliteSaver` checkpointer, `thread_id = conversation_id` | Durable resume + double-submit protection without extra infra |
| Storage | SQLite via SQLAlchemy + Alembic | Chosen v1 store; migrations ready for Postgres |
| Auth | Shared API key (header) | Internal single-tenant |
| Ingestion | Async job table + in-process worker | No Celery for v1; seam preserved |
| Package manager | `uv` (pip fallback) | Reproducible installs |

### 4.1 Replan deltas (research, 2026-12-06)

These supersede the first draft and are already reflected below:

1. **Chat model**: `llama-3.3-70b-versatile`/`llama-3.1-8b-instant` were shut
   down for free/developer tiers on 2026-08-16. Default is
   `openai/gpt-oss-120b`; `GROQ_MODEL` can switch to `openai/gpt-oss-20b`.
   Reasoning models can exhaust `max_completion_tokens` on thinking and emit
   no answer — pin `reasoning_effort=low`, set an explicit completion budget,
   and fail over to a refusal (never an empty answer).
2. **Hybrid retrieval**: add FTS5 BM25 over chunk text and fuse with vector
   results via RRF (k=60). This directly fixes identifier/code queries.
3. **Vector search**: use `sqlite-vec` instead of Python brute force; keep a
   numpy exact-scan adapter as fallback if the extension fails to load.
4. **Agent fault tolerance**: async nodes + `RetryPolicy` (custom `retry_on`
   for 429/timeout — the default skips `OSError`), `TimeoutPolicy`, graph-wide
   `set_node_defaults`, and `recursion_limit` in config.
5. **Groundedness**: lexical citation check first (deterministic, free);
   LLM judge only for suspect claims, time-boxed; judge failure degrades to
   `grounded:false` instead of a 5xx.
6. **Answer cache**: keyed by `(question_hash, corpus_version)`; corpus version
   increments on ingest/delete, preventing stale cached answers.
7. **Per-conversation lock**: prevents duplicate concurrent turns on the same
   `thread_id`.

## 5. Folder structure

```
company-ai-agent/
├── app/
│   ├── main.py                  # app factory, lifespan (worker start/stop), routers
│   ├── api/
│   │   ├── deps.py              # API-key auth, DB session, settings
│   │   └── routers/
│   │       ├── chat.py
│   │       ├── ingest.py
│   │       └── health.py
│   ├── core/
│   │   ├── config.py            # pydantic-settings; secrets only from env
│   │   ├── logging.py           # structlog, request IDs
│   │   ├── security.py          # API key compare, upload validation, rate limit
│   │   └── errors.py            # domain exceptions + handlers
│   ├── db/
│   │   ├── base.py              # engine, session factory
│   │   ├── models.py            # SQLAlchemy models
│   │   └── migrations/          # Alembic
│   ├── schemas/
│   │   ├── common.py
│   │   ├── chat.py
│   │   └── ingest.py
│   ├── ingestion/
│   │   ├── loader.py            # pypdf text + metadata
│   │   ├── chunker.py           # token windows + content hash
│   │   ├── indexer.py           # embed batches, idempotent upsert
│   │   └── worker.py            # job poller/runner
│   ├── llm/
│   │   ├── client.py            # Groq chat wrapper (+ retry, timeout)
│   │   └── embeddings.py        # OpenAI embeddings (+ batch, retry)
│   ├── retrieval/
│   │   ├── base.py              # VectorStore Protocol
│   │   └── sqlite_store.py      # cosine + MMR
│   ├── services/
│   │   ├── document_service.py  # ingest orchestration, delete/purge
│   │   ├── rag_service.py       # retrieve + filter
│   │   └── answer_service.py    # graph invocation, citation shaping
│   ├── agent/
│   │   ├── state.py             # typed graph state
│   │   ├── nodes.py             # retrieve / answer / ground_check / no_answer
│   │   └── graph.py             # compiles linear graph
│   ├── tools/
│   │   └── rag_tool.py          # thin @tool over rag_service (phase-2 seam)
│   ├── prompts/
│   │   ├── answer.md
│   │   └── ground_check.md
│   └── evals/
│       ├── test_cases.py        # golden Q&A, includes out-of-corpus cases
│       └── runner.py            # executes + scores + thresholds
├── tests/
│   ├── conftest.py
│   ├── unit/
│   └── integration/
├── data/                        # gitignored: uploads/, app.db, eval cache
├── docs/superpowers/specs/
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── pyproject.toml
├── .env.example
├── .gitignore
└── README.md
```

## 6. Data model

SQLite, SQLAlchemy 2.x, Alembic-managed.

### documents
| column | type | notes |
|---|---|---|
| id | TEXT UUID PK | |
| filename | TEXT | sanitized original name |
| source_path | TEXT | path under `data/uploads/` |
| sha256 | TEXT UNIQUE | dedupe key |
| size_bytes | INTEGER | |
| mime | TEXT | validated |
| status | TEXT | `pending`/`processing`/`ready`/`failed` |
| error | TEXT NULL | |
| created_at / updated_at | DATETIME | |

### chunks
| column | type | notes |
|---|---|---|
| id | TEXT UUID PK | |
| document_id | TEXT FK → documents.id, ON DELETE CASCADE | |
| ordinal | INTEGER | order within doc |
| content | TEXT | chunk text |
| token_count | INTEGER | |
| content_hash | TEXT | sha256 of normalized content |
| embedding | BLOB | float32 little-endian |
| embedding_model | TEXT | e.g. `text-embedding-3-small` |
| dim | INTEGER | e.g. 1536 |
| created_at | DATETIME | |

Unique index `(document_id, content_hash)` for idempotent re-index.

### jobs
| column | type | notes |
|---|---|---|
| id | TEXT UUID PK | |
| type | TEXT | `ingest` |
| document_id | TEXT FK | |
| status | TEXT | `queued`/`running`/`succeeded`/`failed` |
| attempts | INTEGER | max 3 |
| error | TEXT NULL | |
| created_at / started_at / finished_at | DATETIME | |

### conversations / messages
- `conversations`: id, title, created_at.
- `messages`: id, conversation_id, role (`user`/`assistant`), content,
  sources_json, grounded (bool), tokens_in, tokens_out, latency_ms, created_at.

## 7. Ingestion flow

1. `POST /ingest` (multipart, field `file`):
   - Auth check.
   - Validate: declared content-type in allowlist, magic bytes start `%PDF`,
     size ≤ `MAX_UPLOAD_MB` (default 25), filename sanitized (no path separators).
   - Compute sha256 while streaming to `data/uploads/<sha256>.pdf`.
   - If sha256 already exists → return `200` with existing `document_id` and no
     new job.
   - Else insert `documents` (`pending`) + `jobs` (`queued`) in one transaction.
   - Respond `202 {document_id, job_id}`.
2. Worker (asyncio task started in app lifespan; polls `jobs` every second):
   - Claim job atomically (`queued` → `running`, attempts += 1).
   - Extract text with pypdf; empty text → fail with `no_extractable_text`.
   - Chunk with token window 800 / overlap 120; compute per-chunk hash.
   - Diff against existing chunks for the document: skip unchanged, delete
     removed, embed only new/changed hashes in batches of 100.
   - Upsert transactionally; mark document `ready`, job `succeeded`.
   - On error: record error; retry until attempts == 3, then `failed`.
3. `GET /jobs/{id}` → status, attempts, error, document_id.
4. `DELETE /documents/{id}` → delete chunks (cascade), delete job rows, remove
   file, return 204.

Invariant: a document is queryable only when `status = ready`; retrieval joins
on status.

## 8. Retrieval and graph

### Retrieval (hybrid)
1. Embed the question with the model recorded on chunks. If the configured model
   differs from stored `embedding_model`, refuse with `embedding_model_mismatch`
   (prevents silent garbage results after a model swap).
2. Run two candidate searches in parallel over `ready` chunks:
   - **vector**: `sqlite-vec` exact KNN, top 30;
   - **keyword**: FTS5 BM25, top 30.
3. **Fuse with RRF**: `score = Σ 1/(60 + rank)` across the two lists; take top 20.
4. **MMR** (λ = 0.7) to the final 5, so near-duplicate chunks cannot crowd out
   other evidence.
5. Optional LLM rerank (default off, `RERANK_ENABLED`), applied to the fused 20.

Chunk embedding text is `"{filename} > {section}\n{chunk_text}"` — deterministic
structural context with no extra model call (cheap alternative to Anthropic's
LLM-generated contextual retrieval, which is eval-gated for phase 2).

`VectorStore` protocol: `upsert(document_id, chunks)`, `search(vector, k)`,
`keyword_search(query, k)`, `delete_document(document_id)`, `stats()`.
Adapters: `SqliteVecStore` (primary), `NumpyCosineStore` (fallback), pgvector
later.

### Graph (linear, bounded, async)
```
START → retrieve → [chunks found?]
                     ├─ no  → no_answer → END
                     └─ yes → answer → ground_check → END
```
- All nodes are `async` (LangGraph timeouts are rejected on sync nodes).
- `add_node(retry_policy=RetryPolicy(max_attempts=3, retry_on=...))` on the
  `answer` node, with a custom predicate retrying 429, 5xx, and timeouts.
- `timeout=TimeoutPolicy(run_timeout=20, idle_timeout=8)` on `answer`.
- `set_node_defaults(retry_policy=..., timeout=...)` so no node is unprotected.
- `config["recursion_limit"] = 8` and `config["configurable"]["thread_id"] =
  conversation_id`; graph compiled with `SqliteSaver`.
- State is small and serializable: `question`, `chunk_ids`, `answer`,
  `citations`, `grounded`, `error` — no chunk text or raw documents.
- A per-`thread_id` `asyncio.Lock` serializes concurrent turns on one
  conversation.

### Grounding gate (cheap → expensive, never blocking)
1. Every sentence must carry at least one `[cN]` that maps to a retrieved chunk.
2. **Lexical support check** (free): token containment of the cited chunk in the
   sentence. Unsupported sentences are stripped.
3. **Judge only if** suspicious: one time-boxed (2 s) Groq call per answer, not
   per sentence.
4. If judge times out or errors, degrade to the lexical verdict and return
   `grounded:false` — never a 5xx.
5. If fewer than one supported sentence remains, return the refusal.

### Chat request/response
`POST /chat` `{question: str (1..2000), conversation_id?: str}`
→ `200`:
```json
{
  "conversation_id": "...",
  "answer": "... [c1] ...",
  "citations": [
    {"chunk_id": "...", "document_id": "...", "filename": "...", "snippet": "..."}
  ],
  "grounded": true,
  "latency_ms": 1234
}
```
Refusal is `200` with `grounded: false`, empty citations, and a fixed
"not in the knowledge base" answer — not an error.

## 9. Guardrails

- **Secrets**: `pydantic-settings`; `GROQ_API_KEY`, `OPENAI_API_KEY`,
  `APP_API_KEY` required; app fails at startup if absent. `.env.example`
  documents keys; `.env` gitignored.
- **Auth**: `X-API-Key` compared with `secrets.compare_digest`.
- **Rate limit**: in-memory token bucket per key. Default 10 chat/min (one chat
  is up to 3 model calls: answer + conditional judge + retry) and 5 ingest/min,
  staying inside Groq's 30 RPM free tier. Configurable per environment.
- **Answer cache**: `(question_hash, corpus_version)` key; bump
  `corpus_version` on every ingest/delete so cached answers can never outlive
  the documents they cited.
- **Uploads**: size cap, magic-byte check, extension allowlist, sanitized names,
  dedupe by hash.
- **Prompt injection**: document text is delimited and labelled untrusted in the
  prompt; answer prompt forbids following document-embedded instructions.
- **Errors**: domain exceptions → stable JSON `{code, message, hint?}`; no stack
  traces to clients; full detail in structured logs with request ID.
- **Logging**: structlog JSON; per-request ID; token counts and latency recorded;
  never log document contents or API keys.

## 10. Testing and evals

### Unit (`tests/unit`)
- chunker boundaries/overlap/token estimate
- content-hash stability and dedupe diff logic
- cosine similarity and MMR ordering
- citation parser and grounded-claim filter
- upload validation (bad magic bytes, oversize, traversal filename)

### Integration (`tests/integration`)
- fixture PDF → ingest job run → `ready`
- chat with mocked LLM returns cited answer
- re-upload same PDF creates no new chunks
- out-of-corpus question returns refusal

LLM calls are mocked in unit/integration (deterministic, no network).

### Evals (`app/evals`)
- Golden set: ≥20 in-corpus questions with expected source chunks, ≥5
  out-of-corpus questions.
- Metrics: retrieval recall@5, citation validity, faithfulness (judge, threshold
  ≥0.8), refusal correctness (100%).
- `make eval` runs against real models; exits non-zero if thresholds fail.
- CI runs mocked unit+integration only.

## 11. Ops

- `Dockerfile` (python:3.12-slim, uv install, non-root user).
- `docker-compose.yml` mounts `./data`.
- `Makefile`: `install`, `dev`, `test`, `lint` (ruff), `typecheck` (mypy),
  `migrate`, `eval`, `up`.
- `.env.example`, `.gitignore` (`data/`, `.env`, caches).
- `README.md`: setup, env vars, API examples, roadmap.

## 12. Implementation phases (each independently verifiable)

| # | Phase | Acceptance |
|---|---|---|
| 1 | Scaffold, config, logging, errors, git init | app boots, `/health` 200, missing secret fails boot |
| 2 | DB models + Alembic migration | `make migrate` creates all tables |
| 3 | Upload + job creation | bad file rejected, good file → 202, dedupe works |
| 4 | Loader + chunker + hashing | fixture PDF yields expected chunks |
| 5 | Embeddings + SQLite store | vectors persisted, search returns sane order |
| 6 | Worker end-to-end | ingest → ready, retries + failure recorded |
| 7 | Retrieval + graph + grounding | cited answer; refusal on out-of-corpus |
| 8 | API hardening + evals + Docker | rate limit/auth tests pass, `make eval` green |

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| SQLite brute-force slows past ~50k chunks | `sqlite-vec` exact KNN (~37 ms/100k); pgvector adapter is a drop-in |
| `sqlite-vec` is pre-1.0 and may break | Loaded behind `VectorStore`; numpy fallback adapter selected automatically |
| OpenAI embedding cost on re-index | content hashing means only changed chunks embed |
| Groundedness judge adds latency/cost | lexical-first, judge only on suspicion, 2 s cap, degrade-not-fail |
| Groq rate limits (8K TPM free tier) | answer cache, 10 chat/min, retry with jitter, 429 → `upstream_busy` |
| Groq model deprecation | model is config-only; pinned to production-status `openai/gpt-oss-*` |
| Reasoning model returns empty (thinking ate the budget) | `reasoning_effort=low`, explicit completion budget, empty → refusal + eval case |
| PDF text extraction quality | refuse low-text PDFs with actionable error (OCR out of scope) |
| RRF/MMR parameters overfit | parameters in config; `make eval` proves any change before shipping |

## 14. Deferred configuration (no design impact)

- `GROQ_MODEL` defaults to `openai/gpt-oss-120b`; `openai/gpt-oss-20b` is the
  cheaper/faster alternative. Changing it requires no code change.
- `GROQ_REASONING_EFFORT` defaults to `low`; `MAX_COMPLETION_TOKENS` explicit.
- Groq rerank ships **off** by default (`RERANK_ENABLED=false`) and can be
  enabled per environment once retrieval recall is measured.
- `RRF_K` default 60, candidate depth 30, final top 5, MMR λ 0.7 — all config,
  all validated by the eval suite before change.
