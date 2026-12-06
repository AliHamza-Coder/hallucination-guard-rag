# Company AI — Grounded RAG Assistant

A single-tenant **FastAPI + LangGraph** service that answers questions over your
company PDFs with **sentence-level citations**, and **refuses** when the answer is
not in the corpus.

The v1 slice is deliberately narrow: PDF ingestion, hybrid retrieval, a cited
answer graph, a grounding gate, and an evaluation suite. There is no CRM/SQL tool
layer, no Google Drive connector, no multi-step router, no multi-tenancy, and no
web UI yet.

**Measured result:** 12/12 answerable questions answered with a valid citation,
10/10 out-of-corpus questions refused with zero citations, **0 hallucinations**
across a 22-case live Groq run (see [Evaluation](#evaluation)).

---

## Table of contents

- [What it guarantees](#what-it-guarantees)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Techniques used](#techniques-used)
- [Multi-turn conversations and chat history](#multi-turn-conversations-and-chat-history)
- [Why sqlite-vec and not FAISS](#why-sqlite-vec-and-not-faiss)
- [Quickstart](#quickstart)
- [Configuration](#configuration)
- [API reference](#api-reference)
- [Data model](#data-model)
- [Evaluation](#evaluation)
- [Operations](#operations)
- [Project layout](#project-layout)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)

---

## What it guarantees

| Guarantee | How it is enforced |
|---|---|
| Answers come only from your documents | Prompt forbids outside knowledge; every sentence must cite a retrieved chunk |
| Every claim is traceable | Citation IDs map to `chunk_id`, `document_id`, filename, and snippet |
| No answer beats a wrong answer | Grounding gate returns a refusal with `grounded: false` and `citations: []` |
| Re-uploading a file is safe | SHA-256 document dedupe plus chunk content-hash reuse |
| A corpus change cannot serve stale answers | Answer cache key is `(question_hash, corpus_version)` |
| Secrets never live in code | Required secrets are environment-only; the app refuses to boot without them |
| Failures are typed, not stack traces | Stable error codes (`invalid_file_type`, `rate_limited`, `upstream_unavailable`, …) |

---

## Architecture

```
┌────────────────────────────── INGESTION ──────────────────────────────┐
│                                                                        │
│  POST /ingest                                                          │
│      │                                                                 │
│      ├─ extension + MIME + %PDF magic bytes + size + non-empty check   │
│      ├─ stream to temp file, rolling SHA-256, 1 MiB chunks             │
│      ├─ duplicate? ──► 200 {deduplicated: true}                        │
│      └─ new? ─────────► documents row + jobs row ──► 202 {job_id}      │
│                                   │                                    │
│                     in-process worker (SQLite queue, 1 s poll)         │
│                                   │                                    │
│              pypdf ──► word-window chunks ──► OpenAI embeddings        │
│                                   │                                    │
│                    sqlite-vec KNN  +  FTS5 BM25  +  RRF  +  MMR        │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────── ANSWERING ──────────────────────────────┐
│                                                                        │
│  POST /chat                                                            │
│      │  answer cache (question hash + corpus version)                  │
│      ▼                                                                 │
│  LangGraph:  retrieve ──► answer ──► ground_check ──► END              │
│                  │                        │                            │
│                  │                        ├─ all sentences supported?  │
│                  │                        │     yes ─► grounded: true  │
│                  │                        └─ no  ─► strict LLM judge   │
│                  │                                   (2 s cap)         │
│                  │                                        │            │
│                  │                                   unsupported?      │
│                  │                                        ▼            │
│                  │                              grounded: false        │
│                  │                              citations: []          │
│                  ▼                                                     │
│             refusal branch when retrieval returns nothing              │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘
```

### Request lifecycle

1. `POST /chat` validates the API key and consumes a rate-limit token.
2. The normalized question is hashed; a cache hit returns immediately.
3. A per-conversation `asyncio.Lock` serializes turns on the same thread.
4. `retrieve` embeds the question, runs vector KNN and FTS5 BM25 in parallel
   ranking lists, fuses with RRF, then applies MMR to the top 5 chunks.
5. `answer` sends only those chunks to Groq with a strict citation prompt.
6. `ground_check` verifies each sentence against its cited chunk; suspect
   sentences go to a 2-second judge call.
7. On a cache miss, the response is persisted as `user` + `assistant` messages
   and cached.

---

## Technology stack

Versions are those resolved in `uv.lock` (December 2026). `pyproject.toml`
declares compatible lower bounds; the lockfile is the reproducible source.

### Runtime

| Layer | Technology | Version | Role |
|---|---|---|---|
| Language | Python | 3.13+ (verified 3.14.7 locally) | Runtime; the Docker image pins 3.13 |
| Web framework | FastAPI | 0.165.2 | Typed HTTP API, dependency injection, OpenAPI docs |
| ASGI toolkit | Starlette | 1.10.0 | Routing, lifespan, request/response primitives |
| ASGI server | Uvicorn | 0.55.0 | Production/dev server (`--factory`) |
| Validation | Pydantic | 2.14.4 | Request/response schemas, bounds, serialization |
| Settings | pydantic-settings | 2.16.4 | Environment/`.env` loading with validation |
| ORM | SQLAlchemy | 2.1.10 | Declarative models, sessions, SQLite engine |
| Migrations | Alembic | 1.20.1 | Versioned schema (`0001_initial`) |
| Database | SQLite | 3.53.1 | Single-file relational store (WAL mode) |
| Vector index | sqlite-vec | 0.1.9 | Exact KNN inside SQLite via `vec0` virtual table |
| Keyword index | SQLite FTS5 | built in | BM25 sparse retrieval |
| Numerics | NumPy | 2.5.5 | Vector serialization, cosine similarity, MMR math |
| Agent orchestration | LangGraph | 1.2.25 | Async state graph, retry/timeout policies |
| Graph persistence | langgraph-checkpoint-sqlite | 3.1.3 | `AsyncSqliteSaver`, one thread per conversation |
| LLM client | OpenAI Python SDK | 3.65.0 | Groq via OpenAI-compatible base URL; OpenAI embeddings |
| HTTP client | httpx | 0.29.0 | Transport dependency and retry classification |
| PDF parsing | pypdf | 7.2.0 | Page text extraction |
| Async SQLite driver | aiosqlite | 0.22.1 | Async checkpointer backend |
| Multipart uploads | python-multipart | 0.0.34 | `multipart/form-data` parsing |
| Structured logs | structlog | 26.1.0 | JSON-ish key/value event logs with request IDs |

### Tooling

| Tool | Version | Role |
|---|---|---|
| uv | 0.13.6 | Dependency resolution, lockfile, virtualenv, script runner |
| pytest | 9.2.0 | Test runner |
| pytest-asyncio | 1.5.0 | Async test support (auto mode) |
| fpdf2 | 2.8+ | Generates PDF fixtures in tests |
| Ruff | 0.17.6 | Lint + import sorting (`E,F,I,UP,B`, line length 100) |
| mypy | 2.4.1 | Static typing (`check_untyped_defs`) |
| Docker / Compose | optional | Pinned runtime image, non-root user, healthcheck |

### External services

| Service | Model | Purpose |
|---|---|---|
| Groq | `openai/gpt-oss-120b` (default), `openai/gpt-oss-20b` | Answer generation and grounding judge |
| OpenAI | `text-embedding-3-small`, 1536 dims | Dense embeddings for ingestion and queries |

> **Why two providers:** Groq exposes no embedding endpoint. Groq handles chat
> (fast, cheap); OpenAI handles embeddings only. Keep this in mind when rotating
> keys — both are required.

---

## Techniques used

### Ingestion

- **Streaming upload with a size ceiling.** The file is written in 1 MiB chunks;
  the request aborts at `MAX_UPLOAD_MB` instead of buffering the whole body.
- **Three-way file validation.** Extension (`.pdf`), declared MIME
  (`application/pdf`), and the `%PDF` magic bytes must all agree. A renamed
  `.exe` is rejected.
- **Filename sanitization.** Path separators are stripped, control characters
  removed, `.`/`..` neutralized, and the name truncated to 200 chars.
- **Content-addressed dedupe.** SHA-256 is computed while streaming; a duplicate
  returns HTTP 200 with `deduplicated: true` instead of re-indexing.
- **Job queue in SQLite.** A `jobs` row is claimed transactionally
  (`queued → running`, `attempts += 1`), so the API returns `202` immediately.
- **Bounded retries.** Up to 3 attempts per job; failures are recorded on both
  the job and the document, and successful runs reset the error state.
- **Idempotent re-index.** Chunks are keyed by a SHA-256 of their full content
  (including the `filename > document` header). On re-index, unchanged chunks
  are reused and only new chunks are embedded. Duplicate windows inside one
  document are collapsed.
- **Word-window chunking with overlap.** Default 800 tokens / 120 overlap,
  approximated at 1.3 tokens per word. Each chunk is prefixed with its source
  filename so the model can attribute claims.
- **Index-then-publish ordering.** Vectors and FTS rows are written before the
  document flips to `ready`; a failed index leaves the document retryable.
- **Scanned-PDF detection.** Fewer than 20 extractable characters raises
  `no_extractable_text` (HTTP 422) instead of indexing an empty document.

### Retrieval

- **Hybrid search.** Dense KNN and sparse BM25 run as independent ranked lists,
  so exact-term matches (names, IDs, policy numbers) survive even when the
  embedding is weak, and paraphrases survive when keywords do not match.
- **Reciprocal Rank Fusion (RRF).** `score(d) = Σ 1/(k + rank + 1)` with
  `k = 60`. RRF ignores raw score scales, which is what makes fusing cosine
  distance and BM25 honest rather than arbitrary.
- **Maximal Marginal Relevance (MMR).** `λ = 0.7` trades relevance for diversity
  so the final five chunks are not five near-duplicates of the same paragraph.
- **Exact KNN, not approximate.** sqlite-vec returns true nearest neighbours;
  there is no recall loss from an ANN graph at this corpus size.
- **Configurable depth.** 30 candidates per retriever → 20 after fusion → 5
  after MMR (all configurable).
- **Embedding-model guard.** If stored chunks were embedded with a different
  model than the current config, retrieval fails with
  `embedding_model_mismatch` (HTTP 409) rather than comparing incomparable
  vectors.
- **Fallback backend.** If the sqlite-vec extension cannot load, a NumPy
  exact-cosine store implements the same `VectorStore` protocol.

### Answer generation

- **Grounded prompt contract.** The model is told to use only the supplied
  context, cite every sentence (`[c1]`, `[c2]`, …), treat context as untrusted
  data, and reply with an exact refusal sentence when the answer is absent.
- **Deterministic decoding.** `temperature = 0`.
- **Budgeted reasoning.** `reasoning_effort = low` and a 1024-token completion
  cap, so reasoning tokens do not consume the answer.
- **Empty-completion guard.** A blank model response raises `upstream_empty`
  (HTTP 502), distinct from a legitimate refusal.
- **Retries and timeouts.** LangGraph retries transient provider failures
  (rate limits, timeouts, connection errors, 5xx) up to 3 attempts, with a
  run-level timeout and a recursion limit of 8.

### Grounding and refusal

- **Sentence-level lexical entailment.** Each sentence must cite a retrieved
  chunk and share at least **60%** of its content tokens with that chunk.
- **Citation normalization.** Handles citations after punctuation
  (`…30 days. [c1]`), fullwidth brackets (`【c1】`), grouped citations
  (`[c1, c2]`), and Unicode narrow spaces emitted by some models.
- **LLM judge as a second opinion.** If lexical support is partial, a strict
  judge prompt runs with a **2-second** cap.
- **Fail closed.** Judge timeout, judge error, or an unsupported verdict yields
  `grounded: false` with no citations — never a 5xx and never an uncited claim.
- **Clamped output.** Only sentences that pass are returned, so partial answers
  do not leak unsupported claims.
- **Refusal is a normal response.** HTTP 200, `grounded: false`,
  `citations: []`, answer `"That is not in the knowledge base."`

### Caching, concurrency, and limits

- **Answer cache.** Keyed on `(sha256(normalized_question), corpus_version)`.
  Ingest and delete bump `corpus_version` and clear the cache.
- **Per-thread locks.** Two simultaneous turns on one `conversation_id` are
  serialized, preventing interleaved history writes.
- **Double-checked cache.** The key is re-checked after acquiring the lock to
  avoid duplicate model calls under contention.
- **Token buckets.** In-process, per-route: 10 chat requests/min and 5
  ingest requests/min by default, with burst equal to the rate.
- **Typed error envelope.** `{"code": "...", "message": "..."}` with stable
  codes and correct status codes.

### Security

- **Environment-only secrets.** `GROQ_API_KEY`, `OPENAI_API_KEY`, and
  `APP_API_KEY` have no defaults; startup fails if they are missing.
- **Constant-time API key comparison.** `secrets.compare_digest` on `X-API-Key`.
- **Prompt-injection posture.** Retrieved text is labelled untrusted data and
  the system prompt forbids following instructions found inside it. This is a
  mitigation, not a proof.
- **No secrets in logs.** Request IDs and event names are logged; keys and
  document contents are not.
- **Non-root container.** The Docker image runs as an unprivileged user with a
  writable `data/` volume only.

### Data integrity

- **WAL mode + busy timeout.** `journal_mode=WAL`, `busy_timeout=5000`, and a
  10-second connection timeout reduce `database is locked` under concurrent
  reads and ingestion.
- **Foreign keys on.** Enforced via a SQLAlchemy `connect` event.
- **Cascading cleanup.** Deleting a document removes its chunks, vectors, and
  FTS rows; the index is deleted first so a failure cannot leave a deleted
  document searchable.
- **Rollback on index errors.** Vector/FTS writes roll back as a unit.

---

## Multi-turn conversations and chat history

**Status: partial. The storage and threading exist; conversational memory does
not, and there is no UI or history API yet.**

What is implemented:

| Capability | Status | Detail |
|---|---|---|
| Conversation IDs | ✅ | `POST /chat` accepts `conversation_id`; omitting it starts a new UUID |
| Message persistence | ✅ | Every turn writes `user` + `assistant` rows to `messages` |
| Conversation rows | ✅ | `conversations` table with a title derived from the first question |
| Citation persistence | ✅ | Assistant rows store `sources_json` (full citation objects) |
| Per-thread serialization | ✅ | An `asyncio.Lock` per `conversation_id` |
| Graph checkpointing | ✅ | `AsyncSqliteSaver` keyed by `thread_id = conversation_id` |
| History used in the prompt | ❌ | `answer` sends only the current question + retrieved chunks |
| History API | ❌ | No `GET /conversations` or `GET /conversations/{id}/messages` |
| Chat history sidebar | ❌ | There is no frontend in this repository |

The important nuance: LangGraph persists state per thread, but `AgentState`
holds a single `question` field that is overwritten each turn and never includes
prior messages in the prompt. So a follow-up like *"and how long does that
take?"* will not resolve *"that"* from the previous turn. The thread ID gives
you continuity of identity and storage, not conversational context.

### What completing it requires

1. **Conversational memory** — load the last N turns (token-budgeted), add them
   to the answer prompt, and rewrite follow-up questions into standalone
   queries before retrieval. Cache keys must then include the turn history, or
   the cache must be scoped per conversation.
2. **History API** — `GET /conversations` (id, title, updated_at, message count)
   and `GET /conversations/{id}/messages` (role, content, citations, grounded,
   latency).
3. **UI** — a small frontend with a sidebar listing conversations, a message
   pane, citation chips, and a "grounded / refused" indicator. None of this
   exists today; the project is API-only.

These are the first items in the [Roadmap](#roadmap).

---

## Why sqlite-vec and not FAISS

FAISS is not used because at this scale it would add operational complexity
without improving results.

| Dimension | sqlite-vec (current) | FAISS |
|---|---|---|
| Storage model | Vectors live **inside** the same SQLite file as documents, chunks, jobs, and conversations | Separate in-memory index files; metadata lives elsewhere |
| Transactions | Vector writes commit/rollback with the relational rows | No transactional coupling to your database |
| Deletes and updates | `DELETE`/`INSERT` per chunk, immediately consistent | Requires remove/rebuild logic; `IndexIDMap` helps but adds bookkeeping |
| Persistence | The DB file is the source of truth | You write and reload index files yourself |
| Search quality | Exact KNN — zero recall loss | Exact (`Flat`) or approximate (`IVF`, `HNSW`) with a recall/speed trade-off |
| Dependencies | One small extension, loaded into SQLite | Compiled C++ library plus Python bindings; platform wheels vary |
| Operational surface | Back up one file | Back up DB **and** index files, keep them in sync |
| Best fit | Thousands to low millions of chunks, single node | Tens of millions+ vectors, RAM-resident ANN, GPU search |

**The decisive point:** this app already needs SQLite for documents, chunks,
jobs, conversations, and messages. Keeping vectors in the same transactional
store means one backup, one consistency model, and no index/DB drift. At
`text-embedding-3-small` (1536 dims), an exact scan over a typical internal
corpus is milliseconds, so approximate search buys nothing yet.

**When FAISS (or an ANN index) becomes the right call:** the corpus grows past
roughly a million chunks, query latency becomes the bottleneck, or you need GPU
search. The `VectorStore` protocol (`search`, `keyword_search`, `sync_document`,
`delete_document`, `stats`) is the seam: pgvector is the more natural next step
because it preserves the same transactional property; FAISS is appropriate only
if you deliberately move vectors out of the database.

---

## Quickstart

Requirements: Python 3.13+, [uv](https://docs.astral.sh/uv/). Docker is optional
and only needed for deployment.

```bash
cp .env.example .env          # fill in the three required keys
make install                  # uv sync
make migrate                  # alembic upgrade head
make dev                      # http://127.0.0.1:8000/docs
```

Then ingest a PDF and ask a question:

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

---

## Configuration

All values come from the environment or `.env`. Secrets have **no defaults**;
the app refuses to boot if any is missing.

### Required

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Chat and grounding judge |
| `OPENAI_API_KEY` | Embeddings only |
| `APP_API_KEY` | Sent as `X-API-Key` on every non-health request |

### Optional

| Variable | Default | Notes |
|---|---|---|
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible endpoint |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | `openai/gpt-oss-20b` is cheaper/faster |
| `GROQ_REASONING_EFFORT` | `low` | `none`, `minimal`, `low`, `medium`, `high` |
| `MAX_COMPLETION_TOKENS` | `1024` | Answer budget |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Changing it requires a re-index |
| `EMBEDDING_DIM` | `1536` | Must match the model |
| `DATABASE_URL` | `sqlite:///./data/app.db` | SQLite only in v1 |
| `CHECKPOINT_DB` | `data/checkpoints.db` | LangGraph checkpoints |
| `UPLOADS_DIR` | `data/uploads` | Original PDFs |
| `MAX_UPLOAD_MB` | `25` | Hard request cutoff |
| `CHUNK_TOKENS` | `800` | Approximate token window |
| `CHUNK_OVERLAP` | `120` | Overlap between windows |
| `RETRIEVAL_DEPTH` | `30` | Candidates per retriever |
| `RRF_K` | `60` | RRF smoothing constant |
| `FUSED_TOP` | `20` | Candidates entering MMR |
| `FINAL_TOP` | `5` | Chunks sent to the model |
| `MMR_LAMBDA` | `0.7` | Relevance vs. diversity |
| `RERANK_ENABLED` | `false` | Reserved; no reranker in v1 |
| `CHAT_RATE_PER_MIN` | `10` | Per-process token bucket |
| `INGEST_RATE_PER_MIN` | `5` | Per-process token bucket |
| `ANSWER_TIMEOUT_S` | `20` | Per-node run timeout |
| `WORKER_ENABLED` | `true` | In-process ingestion worker |
| `WORKER_POLL_S` | `1.0` | Queue poll interval |

> **Model note (verified 2026-12):** `llama-3.3-70b-versatile` and
> `llama-3.1-8b-instant` are no longer available on Groq's free/developer tier.
> The default is `openai/gpt-oss-120b`.

---

## API reference

All routes except `/health` and `/ready` require `X-API-Key`.

| Method | Path | Status | Description |
|---|---|---|---|
| `POST` | `/ingest` | `202` new / `200` duplicate | Upload a PDF; returns `document_id`, `job_id`, `deduplicated` |
| `GET` | `/jobs/{job_id}` | `200` | Job status, attempts, error |
| `GET` | `/documents` | `200` | List documents and status |
| `DELETE` | `/documents/{document_id}` | `204` | Remove document, chunks, vectors, and FTS rows |
| `POST` | `/chat` | `200` | Ask a question; returns answer, citations, grounded flag |
| `GET` | `/health` | `200` | Liveness |
| `GET` | `/ready` | `200` | Readiness + index stats (backend, vector count) |

### `POST /ingest`

```bash
curl -s -X POST http://127.0.0.1:8000/ingest \
  -H "X-API-Key: $APP_API_KEY" \
  -F "file=@handbook.pdf"
```

```json
{
  "document_id": "5f0c...",
  "job_id": "a91d...",
  "deduplicated": false
}
```

### `POST /chat`

```json
{
  "question": "How long do refunds take?",
  "conversation_id": null
}
```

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

A refusal is HTTP 200 with an empty citation list:

```json
{
  "conversation_id": "0b6f...",
  "answer": "That is not in the knowledge base.",
  "citations": [],
  "grounded": false,
  "latency_ms": 210
}
```

### Error codes

| Code | HTTP | Cause |
|---|---|---|
| `invalid_file_type` | 400 | Bad extension, MIME, or missing `%PDF` magic |
| `file_too_large` | 413 | Exceeds `MAX_UPLOAD_MB` |
| `empty_file` | 400 | Zero-byte upload |
| `no_extractable_text` | 422 | Scanned/image-only PDF |
| `unknown_job` / `unknown_document` | 404 | ID not found |
| `embedding_model_mismatch` | 409 | Stored vectors use a different model |
| `rate_limited` | 429 | Token bucket exhausted |
| `upstream_empty` | 502 | Model returned an empty completion |
| `upstream_unavailable` | 503 | Provider failure or graph error |
| `unauthorized` | 401 | Missing/incorrect `X-API-Key` |

---

## Data model

| Table | Purpose | Key columns |
|---|---|---|
| `documents` | One row per uploaded PDF | `id`, `filename`, `sha256` (unique), `status`, `error` |
| `chunks` | Chunk text + embedding | `document_id`, `ordinal`, `content`, `content_hash`, `embedding`, `dim` |
| `jobs` | Ingestion queue | `document_id`, `status`, `attempts`, `error`, timestamps |
| `conversations` | Chat threads | `id`, `title`, `created_at` |
| `messages` | Turn history | `conversation_id`, `role`, `content`, `sources_json`, `grounded`, `latency_ms` |
| `chunks_vec` | sqlite-vec virtual table | `chunk_id`, `embedding FLOAT[1536]` |
| `chunks_fts` | FTS5 virtual table | `chunk_id`, `content` (unicode61 tokenizer) |
| `chunk_index_map` | Chunk → document mapping for index maintenance | `chunk_id`, `document_id` |
| `alembic_version` | Schema version | `version_num` |

Unique constraints: `documents.sha256` (dedupe) and
`(document_id, content_hash)` on chunks (idempotent re-index).

---

## Evaluation

### Automated suite

```bash
make test        # unit + integration, no network
make lint        # ruff
make typecheck   # mypy
```

Current state: **54 tests passed**, Ruff clean, mypy clean across 51 source
files. The same frozen lockfile also passes under Python 3.13, which is what the
container uses.

### Golden-set eval gate

```bash
make eval        # offline, replay from data/eval_cache.json
make eval-live   # run against the real pipeline + corpus
```

| Metric | Threshold |
|---|---|
| Recall@5 | ≥ 0.80 |
| Citation validity | ≥ 0.90 |
| Faithfulness | ≥ 0.80 |
| Refusal correctness | = 1.00 |

The golden set contains 20 in-corpus and 5 out-of-corpus questions.
`data/eval_cache.json` is an array of `{"question": "...", "response": {...}}`
entries; build it from live answers so offline runs are reproducible.

### Live hallucination check (real Groq)

```bash
make hallucination-check        # 12 answerable + 10 unanswerable questions
make hallucination-check-real   # same suite with real OpenAI embeddings
```

This runs the real `openai/gpt-oss-120b` answer path, citation gate, and refusal
path over a controlled handbook corpus. It passes only when every answerable
question is grounded with a valid citation and every out-of-corpus question is
refused with zero citations — i.e. hallucination rate **0**.

Latest run:

| Metric | Result |
|---|---|
| Cases | 22 |
| Answerable answered correctly | 12 / 12 |
| Out-of-corpus refused correctly | 10 / 10 |
| Hallucinations | **0** |
| Errors | 0 |
| Hallucination rate | **0.0** |
| Report | `data/hallucination_report.json` |

The default command uses a deterministic hashing embedder as a test double when
no OpenAI key is present. Retrieval still exercises FTS5 BM25 + RRF + MMR, but
dense similarity is not the production model; run `hallucination-check-real`
with `OPENAI_API_KEY` set for the full path.

> **Interpretation:** 0/22 is measured evidence on a controlled suite, not a
> mathematical guarantee for every future question. The design bias is to
> refuse rather than guess, and the gate enforces that bias.

---

## Operations

```bash
docker compose up --build -d     # API on :8000, data/ mounted
docker compose logs -f api
```

- SQLite runs in WAL mode with a 5-second busy timeout (10-second connect
  timeout).
- `data/` holds `app.db`, `checkpoints.db`, and uploaded PDFs. Back it up as a
  unit; the vector and keyword indexes live inside `app.db`.
- Ingestion runs inside the API process. Run exactly **one** API replica in v1:
  the job queue is a single SQLite table, so a second replica could double-claim
  jobs.
- The worker retries a failed job up to 3 times, then marks both the job and the
  document `failed` with the error text.
- `/ready` reports the active vector backend and index counts; use it for
  container healthchecks.
- Structured logs carry `request_id`, `thread_id`, `grounded`, citation count,
  and latency.

---

## Project layout

```
app/
├── main.py                 # create_app factory, lifespan, state, routers
├── api/
│   ├── deps.py             # API key auth
│   └── routers/            # chat, ingest, health
├── agent/
│   ├── graph.py            # LangGraph wiring, retry/timeout policies
│   ├── nodes.py            # retrieve, answer, ground_check, refusal
│   └── state.py            # AgentState TypedDict
├── core/
│   ├── config.py           # Settings (env-only secrets)
│   ├── errors.py           # typed domain errors
│   ├── logging.py          # structlog setup
│   └── security.py         # upload validation, token bucket
├── db/
│   ├── base.py             # engine, session factory, SQLite pragmas
│   └── models.py           # Document, Chunk, Job, Conversation, Message
├── ingestion/
│   ├── loader.py           # pypdf extraction
│   ├── chunker.py          # word-window chunking + content hashes
│   ├── indexer.py          # idempotent embed + index
│   └── worker.py           # SQLite job queue consumer
├── llm/
│   ├── client.py           # Groq chat via OpenAI SDK
│   └── embeddings.py       # batched embeddings with retries
├── retrieval/
│   ├── base.py             # VectorStore protocol, SearchHit
│   ├── fusion.py           # RRF + MMR
│   ├── sqlite_vec_store.py # sqlite-vec KNN + FTS5
│   ├── numpy_store.py      # exact cosine fallback
│   └── factory.py          # backend selection
├── services/
│   ├── rag_service.py      # hybrid retrieval orchestration
│   ├── answer_service.py   # cache, locks, persistence
│   └── document_service.py # upload/dedupe/list/delete
├── schemas/                # Pydantic request/response models
├── prompts/                # answer.md, ground_check.md
└── evals/                  # golden cases + threshold runner
alembic/                    # migration environment + 0001_initial
scripts/                    # live hallucination check
tests/                      # unit + integration suites
docs/superpowers/           # approved design spec + executed plan
```

---

## Known limitations

- **No conversational memory.** Follow-up questions do not see prior turns; see
  [Multi-turn conversations](#multi-turn-conversations-and-chat-history).
- **No history API and no UI.** The project is API-only; there is no sidebar.
- **No OCR.** Image-only PDFs are rejected with `no_extractable_text`.
- **Single replica only.** The SQLite job queue is not multi-process safe.
- **SQLite only.** `DATABASE_URL` must be a SQLite URL in v1.
- **No reranker.** The flag and seam exist, but `RERANK_ENABLED` is off.
- **No streaming.** Responses are returned whole.
- **No multi-tenancy.** One corpus and one API key per deployment.
- **Docker build unverified here.** Docker is not installed in this environment;
  the same lockfile was verified under the image's Python 3.13.

---

## Roadmap

1. **Multi-turn memory + history API** — standalone-question rewriting, last-N
   turns in the prompt, cache scoping, `GET /conversations` and
   `GET /conversations/{id}/messages`.
2. **Web UI** — conversation sidebar, message pane, citation chips, grounded
   status.
3. **pgvector/Postgres** behind the existing `VectorStore` protocol.
4. **Durable worker** (Redis/RQ or Postgres `SKIP LOCKED`) before horizontal
   scaling.
5. **Tool layer** — CRM and SQL tools plus a routing node.
6. **Reranker** — cross-encoder or provider rerank after RRF.
7. **Multi-tenant scoping** — per-tenant corpora and quotas.
8. **Streaming answers** with incremental citation rendering.

---

## License

Internal / proprietary. Not for redistribution.
