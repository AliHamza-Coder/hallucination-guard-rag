# Company AI — Grounded RAG Assistant

A single-tenant **FastAPI + LangGraph** service that answers questions over your
company documents (PDF, DOCX, TXT, Markdown) with **sentence-level citations**,
**multi-turn memory**, and **refuses** when the answer is not in the corpus.

The slice stays deliberately narrow: multi-format ingestion, hybrid retrieval, a
cited answer graph with a rewrite step, a grounding gate, conversation history, a
no-build web UI, and an evaluation suite. There is no CRM/SQL tool layer, no
Google Drive connector, no multi-step router, and no multi-tenancy.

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
| Follow-ups resolve against the thread | Last 6 turns are budgeted into the prompt; referential questions are rewritten before retrieval |
| History is context, not evidence | Prior turns never supply citations; the grounding gate sees only retrieved chunks |
| Re-uploading a file is safe | SHA-256 document dedupe plus chunk content-hash reuse |
| A corpus or thread change cannot serve stale answers | Answer cache key is `(question_hash, corpus_version, history_hash)` |
| Secrets never live in code | Required secrets are environment-only; the app refuses to boot without them |
| Browser access is signed, not stored | Login verifies `APP_API_KEY` and sets a signed HttpOnly `SameSite=Strict` cookie |
| Failures are typed, not stack traces | Stable error codes (`invalid_file_type`, `rate_limited`, `upstream_unavailable`, …) |

---

## Architecture

```
┌────────────────────────────── INGESTION ──────────────────────────────┐
│                                                                        │
│  POST /ingest                                                          │
│      │                                                                 │
│      ├─ extension + per-type MIME + magic bytes + size + non-empty     │
│      ├─ stream to temp file, rolling SHA-256, 1 MiB chunks             │
│      ├─ duplicate? ──► 200 {deduplicated: true}                        │
│      └─ new? ─────────► documents row + jobs row ──► 202 {job_id}      │
│                                   │                                    │
│                     in-process worker (SQLite queue, 1 s poll)         │
│                                   │                                    │
│      pypdf / python-docx / UTF-8 ──► chunks ──► local fastembed        │
│                                   │                                    │
│                    sqlite-vec KNN  +  FTS5 BM25  +  RRF  +  MMR        │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────── ANSWERING ──────────────────────────────┐
│                                                                        │
│  POST /chat                                                            │
│      │  load last N turns (token-budgeted)                             │
│      │  cache: question hash + corpus version + history hash           │
│      ▼                                                                 │
│  LangGraph: rewrite ─► retrieve ─► answer ─► ground_check ─► END       │
│                  │          │                    │                     │
│                  │          │                    ├─ all supported?     │
│                  │          │                    │    yes ─► grounded  │
│                  │          │                    └─ no ─► strict judge │
│                  │          └─ standalone query            (2 s cap)   │
│                  └─ no-op unless the question is referential           │
│                                                                        │
│             refusal branch when retrieval returns nothing              │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘
```

### Request lifecycle

1. `POST /chat` authenticates `X-API-Key` or the signed UI cookie, then consumes
   a rate-limit token.
2. The last `HISTORY_TURNS` messages are loaded and trimmed to
   `HISTORY_TOKEN_BUDGET`.
3. The cache key is `(question_hash, corpus_version, history_hash)`; a hit returns
   immediately and still persists the turn.
4. A per-conversation `asyncio.Lock` serializes turns on the same thread.
5. `rewrite` turns a referential follow-up into a standalone query when history
   exists; otherwise it is a pass-through.
6. `retrieve` embeds the standalone query, runs vector KNN and FTS5 BM25 as
   independent ranked lists, fuses with RRF, then applies MMR to the top 5 chunks.
7. `answer` sends those chunks plus the conversation (labelled context, not
   evidence) to Groq with a strict citation prompt.
8. `ground_check` verifies each sentence against its cited chunk; suspect
   sentences go to a 2-second judge call.
9. On a cache miss, the response is persisted as `user` + `assistant` messages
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
| Migrations | Alembic | 1.20.1 | Versioned schema (`0001_initial`, `0002_conversation_history`) |
| Database | SQLite | 3.53.1 | Single-file relational store (WAL mode) |
| Vector index | sqlite-vec | 0.1.9 | Exact KNN inside SQLite via `vec0` virtual table |
| Keyword index | SQLite FTS5 | built in | BM25 sparse retrieval |
| Numerics | NumPy | 2.5.5 | Vector serialization, cosine similarity, MMR math |
| Agent orchestration | LangGraph | 1.2.25 | Async state graph, retry/timeout policies |
| Graph persistence | langgraph-checkpoint-sqlite | 3.1.3 | `AsyncSqliteSaver`, one thread per conversation |
| LLM client | OpenAI Python SDK | 3.65.0 | Groq via OpenAI-compatible base URL |
| Embeddings | fastembed | 0.9.1 | Local ONNX embeddings on CPU (`bge-small-en-v1.5`, 384 dims) |
| HTTP client | httpx | 0.29.0 | Transport dependency and retry classification |
| PDF parsing | pypdf | 7.2.0 | Page text extraction |
| DOCX parsing | python-docx | 1.2.0 | Paragraphs, heading styles, tables |
| Signed cookies | itsdangerous | 2.2.0 | Timed, signed UI session tokens |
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
| Local CPU | `BAAI/bge-small-en-v1.5`, 384 dims | Dense embeddings for ingestion and queries |
| OpenAI (optional) | `text-embedding-3-small`, 1536 dims | Hosted alternative when `EMBEDDING_BACKEND=openai` |

> **Why local embeddings:** Groq exposes no embedding endpoint. Instead of
> requiring a second paid provider, the default backend runs a small ONNX model
> on the same CPU. The model (~65 MB) downloads once into `EMBEDDING_CACHE_DIR`
> and then works offline. Set `EMBEDDING_BACKEND=openai` and add an
> `OPENAI_API_KEY` only if you want hosted embeddings.

---

## Techniques used

### Ingestion

- **Streaming upload with a size ceiling.** The file is written in 1 MiB chunks;
  the request aborts at `MAX_UPLOAD_MB` instead of buffering the whole body.
- **Per-format validation.** The enabled allowlist is `pdf,docx,txt,md`
  (`ENABLED_FILE_TYPES`), validated at startup against a canonical registry.
  Each upload must match its extension, an accepted MIME type, magic bytes where
  the format has a signature (`%PDF`, ZIP `PK\x03\x04`), and the size ceiling. A
  renamed `.exe` is rejected.
- **One extractor per format.** `pdf` uses pypdf, `docx` uses python-docx, and
  `txt`/`md` are decoded as UTF-8 with replacement. Every extractor returns
  `(text, metadata)` behind a single `extract_document(path, type)` seam.
- **DOCX structure preserved.** Paragraphs are emitted in order; heading styles
  become Markdown prefixes (`#`, `##`, …); tables are flattened row-wise as
  `cell | cell` so the values remain retrievable.
- **Format-agnostic downstream.** Extraction is the only format-aware step.
  Chunking, embedding, retrieval, citation, and grounding are identical for
  every supported type.
- **Real suffixes are kept.** Stored uploads are `{sha256}.{ext}`, so the
  indexer can re-derive the extractor after a restart or retry.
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
- **Scanned-document detection.** Fewer than 20 extractable characters raises
  `no_extractable_text` (HTTP 422) instead of indexing an empty document. OCR is
  not supported in this slice.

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
- **History as context, not evidence.** Recent turns are labelled
  `CONVERSATION (context only, not evidence)`. They help resolve what the user
  means, but they can never be cited and cannot satisfy the grounding gate.
- **Standalone-query rewriting.** A referential follow-up (pronoun, ≤ 4 words, or
  an "and / what about" opener) is rewritten with a 128-token Groq call before
  retrieval. Any failure falls back to the raw question, so rewriting can never
  turn a chat into a 5xx.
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

- **Answer cache.** Keyed on
  `(sha256(normalized_question), corpus_version, sha256(history))`. Ingest and
  delete bump `corpus_version` and clear the cache; a new turn changes the
  history hash. Cache hits still persist the turn.
- **Whole-turn lock.** An `asyncio.Lock` per `conversation_id` covers history
  load, cache lookup, model call, and persistence, so concurrent turns cannot
  answer against stale context or interleave history writes.
- **Double check under concurrency.** Equivalent questions in different
  conversations still share the answer cache; the history hash keeps threads
  separate.
- **Token buckets.** In-process, per-route: 10 chat requests/min, 5 ingest
  requests/min, and 5 login attempts/min by default, with burst equal to the
  rate.
- **Typed error envelope.** `{"code": "...", "message": "..."}` with stable
  codes and correct status codes.

### Security

- **Environment-only secrets.** `GROQ_API_KEY` and `APP_API_KEY` have no
  defaults; startup fails if they are missing. `OPENAI_API_KEY` is required only
  when `EMBEDDING_BACKEND=openai`.
- **Constant-time API key comparison.** `secrets.compare_digest` on `X-API-Key`
  and on the login form.
- **Signed browser sessions.** `POST /ui/login` verifies `APP_API_KEY` and sets
  `cai_session`: HttpOnly, `SameSite=Strict`, `Path=/`, 7-day `Max-Age`, and
  `Secure` when `UI_COOKIE_SECURE=true`. The token is an `itsdangerous` timed
  signature; the signing key derives from `APP_API_KEY` unless
  `UI_SESSION_SECRET` is set.
- **Dual authentication.** Protected routes accept a valid `X-API-Key` header
  **or** a valid session cookie, so scripts and existing clients are unchanged.
- **CSRF posture.** `SameSite=Strict` plus JSON/multipart same-origin requests.
  There is no separate CSRF token in this slice; that is a documented residual
  risk for cross-site deployments.
- **Login throttling.** Five attempts per minute per IP, using the same token
  bucket as the other routes.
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

Multi-turn memory, the history API, and a browser UI are implemented.

| Capability | Status | Detail |
|---|---|---|
| Conversation IDs | ✅ | `POST /chat` accepts `conversation_id`; omitting it starts a new UUID |
| Message persistence | ✅ | Every turn writes `user` + `assistant` rows to `messages` |
| Conversation rows | ✅ | Title derived from the first question; `updated_at` bumps every turn |
| Citation persistence | ✅ | Assistant rows store `sources_json` (full citation objects) |
| Per-thread serialization | ✅ | An `asyncio.Lock` per `conversation_id` |
| Graph checkpointing | ✅ | `AsyncSqliteSaver` keyed by `thread_id = conversation_id` |
| History used in the prompt | ✅ | Last 6 turns (≈2,000 tokens) under a context-only block |
| Query rewriting | ✅ | Referential follow-ups become standalone retrieval queries |
| History API | ✅ | List, read, rename, and delete conversations over HTTP |
| Chat history sidebar | ✅ | Vanilla JS SPA at `/ui` |

### Memory rules

- The last `HISTORY_TURNS` messages are loaded, oldest first, and trimmed to
  `HISTORY_TOKEN_BUDGET`; the **newest** turns win when the budget is tight.
- The history block is labelled *context only, not evidence*. It helps the model
  understand the question; it can never supply a fact or a citation.
- `rewrite` runs only when history exists **and** the question looks referential:
  ≤ 4 words, contains a pronoun (`it`, `they`, `that`, …), or starts with
  `and` / `what about` / `how about`.
- The rewrite call is capped at 128 completion tokens and
  `REWRITE_TIMEOUT_S`; a timeout or provider error falls back to the raw question.
- Retrieval uses the standalone question. The answer prompt still receives the
  user's original wording, plus the history block.
- The cache key includes a hash of the history, so a new turn cannot return a
  cached answer computed for a different conversational state.

### History API

| Method | Path | Response |
|---|---|---|
| `GET` | `/conversations?limit=50&offset=0` | Summaries, newest first, with `message_count` and preview |
| `GET` | `/conversations/{id}/messages?limit=200&offset=0` | Conversation summary plus ordered messages and citations |
| `PATCH` | `/conversations/{id}` | Rename with `{"title": "..."}` |
| `DELETE` | `/conversations/{id}` | `204`; messages cascade |
| `GET` | `/capabilities` | Enabled `file_types` and `max_upload_mb` |

Unknown IDs return `404 unknown_conversation`.

### Web UI

Open `http://127.0.0.1:8000/ui` after `make dev`.

- Login page: verifies `APP_API_KEY`, sets the signed session cookie.
- Sidebar: new chat, conversation list, rename, delete, active state; a drawer
  on narrow screens.
- Chat: user/assistant bubbles, typing indicator, citation chips with snippets,
  and a grounded / refused badge.
- Documents: drag-and-drop or browse upload, accepted types from
  `/capabilities`, job polling, status list, delete.
- Errors surface as toasts from the API's `{code, message}` envelope.
- No framework, no build step, no new frontend dependency. All model and
  document text is rendered with `textContent`, not HTML.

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
`bge-small-en-v1.5` (384 dims), an exact scan over a typical internal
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
cp .env.example .env          # fill in GROQ_API_KEY and APP_API_KEY
make install                  # uv sync (installs fastembed/ONNX)
make migrate                  # alembic upgrade head
make dev                      # http://127.0.0.1:8000/docs and /ui
```

No OpenAI key is needed: the default backend embeds locally on CPU. The first
upload downloads `BAAI/bge-small-en-v1.5` (~65 MB) into `data/models/`, then the
model works offline.

Open `http://127.0.0.1:8000/ui` and sign in with `APP_API_KEY`, or use the API:

Then ingest a document and ask a question (PDF, DOCX, TXT, and Markdown are
accepted):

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

For a follow-up, reuse the returned `conversation_id`:

```bash
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "X-API-Key: $APP_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"question": "What about shipping?", "conversation_id": "<id>"}'
```

---

## Configuration

All values come from the environment or `.env`. The two required secrets have
**no defaults**; the app refuses to boot without them.

### Required

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Chat and grounding judge |
| `APP_API_KEY` | Sent as `X-API-Key`, and used to sign the UI session cookie |

### Optional

| Variable | Default | Notes |
|---|---|---|
| `OPENAI_API_KEY` | empty | Only required when `EMBEDDING_BACKEND=openai` |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible endpoint |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | `openai/gpt-oss-20b` is cheaper/faster |
| `GROQ_REASONING_EFFORT` | `low` | `none`, `minimal`, `low`, `medium`, `high` |
| `MAX_COMPLETION_TOKENS` | `1024` | Answer budget |
| `EMBEDDING_BACKEND` | `local` | `local` (free, CPU) or `openai` |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Changing it requires a re-index |
| `EMBEDDING_DIM` | `384` | Must match the model; openai default is 1536 |
| `EMBEDDING_CACHE_DIR` | `data/models` | Where the local ONNX model is cached |
| `DATABASE_URL` | `sqlite:///./data/app.db` | SQLite only |
| `CHECKPOINT_DB` | `data/checkpoints.db` | LangGraph checkpoints |
| `UPLOADS_DIR` | `data/uploads` | Original documents (`{sha256}.{ext}`) |
| `MAX_UPLOAD_MB` | `25` | Hard request cutoff |
| `ENABLED_FILE_TYPES` | `pdf,docx,txt,md` | Startup-validated allowlist |
| `CHUNK_TOKENS` | `800` | Approximate token window |
| `CHUNK_OVERLAP` | `120` | Overlap between windows |
| `RETRIEVAL_DEPTH` | `30` | Candidates per retriever |
| `RRF_K` | `60` | RRF smoothing constant |
| `FUSED_TOP` | `20` | Candidates entering MMR |
| `FINAL_TOP` | `5` | Chunks sent to the model |
| `MMR_LAMBDA` | `0.7` | Relevance vs. diversity |
| `RERANK_ENABLED` | `false` | Reserved; no reranker yet |
| `HISTORY_TURNS` | `6` | Prior turns loaded into the prompt |
| `HISTORY_TOKEN_BUDGET` | `2000` | Token cap for the history block |
| `REWRITE_ENABLED` | `true` | Standalone-query rewriting |
| `REWRITE_TIMEOUT_S` | `5.0` | Rewrite call cap before fallback |
| `CHAT_RATE_PER_MIN` | `10` | Per-process token bucket |
| `INGEST_RATE_PER_MIN` | `5` | Per-process token bucket |
| `LOGIN_RATE_PER_MIN` | `5` | Per-IP login attempts |
| `ANSWER_TIMEOUT_S` | `20` | Per-node run timeout |
| `WORKER_ENABLED` | `true` | In-process ingestion worker |
| `WORKER_POLL_S` | `1.0` | Queue poll interval |
| `UI_SESSION_SECRET` | derived | Overrides the `APP_API_KEY`-derived signing key |
| `UI_SESSION_MAX_AGE_S` | `604800` | Cookie lifetime (7 days) |
| `UI_COOKIE_SECURE` | `false` | Set `true` behind TLS |

> **Model note (verified 2026-12):** `llama-3.3-70b-versatile` and
> `llama-3.1-8b-instant` are no longer available on Groq's free/developer tier.
> The default is `openai/gpt-oss-120b`.

---

## API reference

All routes except `/health`, `/ready`, `/ui/login`, and `/ui/static/*` require
either `X-API-Key` or a valid `cai_session` cookie. The UI routes are not part
of the OpenAPI schema.

| Method | Path | Status | Description |
|---|---|---|---|
| `POST` | `/ingest` | `202` new / `200` duplicate | Upload PDF, DOCX, TXT, or MD; returns `document_id`, `job_id`, `deduplicated` |
| `GET` | `/jobs/{job_id}` | `200` | Job status, attempts, error |
| `GET` | `/documents` | `200` | List documents and status |
| `DELETE` | `/documents/{document_id}` | `204` | Remove document, chunks, vectors, and FTS rows |
| `POST` | `/chat` | `200` | Ask a question; returns answer, citations, grounded flag |
| `GET` | `/conversations` | `200` | Conversation summaries, newest first |
| `GET` | `/conversations/{id}/messages` | `200` | Ordered messages with citations |
| `PATCH` | `/conversations/{id}` | `200` | Rename a conversation |
| `DELETE` | `/conversations/{id}` | `204` | Delete a conversation and its messages |
| `GET` | `/capabilities` | `200` | Enabled file types and upload limit |
| `GET` | `/health` | `200` | Liveness |
| `GET` | `/ready` | `200` | Readiness + index stats (backend, vector count) |

### Browser routes

| Method | Path | Description |
|---|---|---|
| `GET` | `/ui` | SPA shell; redirects to login without a session |
| `GET`/`POST` | `/ui/login` | Login page / verify key and set cookie |
| `POST` | `/ui/logout` | Clear the cookie |
| `GET` | `/ui/static/*` | CSS and JavaScript |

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

### `GET /conversations`

```json
[
  {
    "id": "0b6f...",
    "title": "How long do refunds take?",
    "created_at": "2026-12-06T12:00:00Z",
    "updated_at": "2026-12-06T12:00:04Z",
    "message_count": 4,
    "last_message_preview": "Refunds are processed within 30 days [c1]."
  }
]
```

### `GET /conversations/{id}/messages`

```json
{
  "conversation": {
    "id": "0b6f...",
    "title": "How long do refunds take?",
    "created_at": "2026-12-06T12:00:00Z",
    "updated_at": "2026-12-06T12:00:04Z",
    "message_count": 2,
    "last_message_preview": null
  },
  "messages": [
    {"id": "...", "role": "user", "content": "How long do refunds take?", "citations": [], "grounded": null, "latency_ms": 0, "created_at": "..."},
    {"id": "...", "role": "assistant", "content": "Refunds are processed within 30 days [c1].", "citations": [{"citation_id": "c1", "...": "..."}], "grounded": true, "latency_ms": 842, "created_at": "..."}
  ]
}
```

### Error codes

| Code | HTTP | Cause |
|---|---|---|
| `invalid_file_type` | 400 | Disabled extension, MIME mismatch, or bad magic bytes |
| `file_too_large` | 413 | Exceeds `MAX_UPLOAD_MB` |
| `empty_file` | 400 | Zero-byte upload |
| `no_extractable_text` | 422 | Scanned/image-only document (no OCR) |
| `extraction_failed` | 422 | Parser could not read the file |
| `unknown_job` / `unknown_document` | 404 | ID not found |
| `unknown_conversation` | 404 | Conversation ID not found |
| `embedding_model_mismatch` | 409 | Stored vectors use a different model |
| `rate_limited` | 429 | Token bucket exhausted |
| `upstream_empty` | 502 | Model returned an empty completion |
| `upstream_unavailable` | 503 | Provider failure or graph error |
| `unauthorized` | 401 | Missing/incorrect API key or session cookie |

---

## Data model

| Table | Purpose | Key columns |
|---|---|---|
| `documents` | One row per uploaded document | `id`, `filename`, `sha256` (unique), `status`, `error` |
| `chunks` | Chunk text + embedding | `document_id`, `ordinal`, `content`, `content_hash`, `embedding`, `dim` |
| `jobs` | Ingestion queue | `document_id`, `status`, `attempts`, `error`, timestamps |
| `conversations` | Chat threads | `id`, `title`, `created_at`, `updated_at` |
| `messages` | Turn history | `conversation_id`, `role`, `content`, `sources_json`, `grounded`, `latency_ms`, `created_at` |
| `chunks_vec` | sqlite-vec virtual table | `chunk_id`, `embedding FLOAT[384]` |
| `chunks_fts` | FTS5 virtual table | `chunk_id`, `content` (unicode61 tokenizer) |
| `chunk_index_map` | Chunk → document mapping for index maintenance | `chunk_id`, `document_id` |
| `alembic_version` | Schema version | `version_num` |

Unique constraints: `documents.sha256` (dedupe) and
`(document_id, content_hash)` on chunks (idempotent re-index). Messages are
indexed on `(conversation_id, created_at)` for ordered history reads.

---

## Evaluation

### Automated suite

```bash
make test        # unit + integration, no network
make lint        # ruff
make typecheck   # mypy
```

Current state: **111 tests passed**, Ruff clean, mypy clean across 63 source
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
make hallucination-check-real   # same suite with the configured embedder (local)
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

The default command uses a deterministic hashing embedder as a test double so the
suite runs without downloading a model. Retrieval still exercises FTS5 BM25 + RRF
+ MMR, but dense similarity is not the production model; run
`hallucination-check-real` to embed with the configured backend (local fastembed
by default, or OpenAI when `EMBEDDING_BACKEND=openai`).

> **Interpretation:** 0/22 is measured evidence on a controlled suite, not a
> mathematical guarantee for every future question. The design bias is to
> refuse rather than guess, and the gate enforces that bias.

---

## Operations

```bash
docker compose up --build -d     # API on :8000, named volume company-ai-data
docker compose logs -f api
```

- SQLite runs in WAL mode with a 5-second busy timeout (10-second connect
  timeout).
- Docker keeps SQLite and uploads in the `company-ai-data` named volume, which
  inherits the image's unprivileged ownership on first creation. That avoids the
  bind-mount permission trap (`uid 10001` cannot write a root-owned host
  directory). Back it up with
  `docker run --rm -v company-ai-data:/data -v "$PWD":/backup alpine tar czf /backup/company-ai-data.tgz -C /data .`.
- For a local (non-Docker) run, state lives in `./data`: `app.db`,
  `checkpoints.db`, and uploaded documents. Back either store up as a unit; the
  vector and keyword indexes live inside `app.db`.
- The container runs `alembic upgrade head` before Uvicorn starts, so an existing
  data volume is upgraded in place. For a local run, execute `make migrate` after
  pulling. `0002` adds `conversations.updated_at` and the messages history index,
  and is idempotent because `0001` imports live models and may already have
  created them.
- Serve the UI over TLS in production and set `UI_COOKIE_SECURE=true`; over plain
  HTTP the cookie is acceptable only on localhost.
- Ingestion runs inside the API process. Run exactly **one** API replica: the
  job queue is a single SQLite table, so a second replica could double-claim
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
│   ├── auth.py             # signed session issue/verify
│   ├── deps.py             # header-or-cookie authentication
│   └── routers/            # chat, ingest, health, conversations, ui
├── agent/
│   ├── graph.py            # LangGraph wiring, retry/timeout policies
│   ├── nodes.py            # rewrite, retrieve, answer, ground_check, refusal
│   ├── rewrite.py          # referential-question heuristic
│   └── state.py            # AgentState TypedDict
├── core/
│   ├── config.py           # Settings (env-only secrets, file-type allowlist)
│   ├── errors.py           # typed domain errors
│   ├── filetypes.py        # supported types, MIME sets, magic bytes
│   ├── logging.py          # structlog setup
│   └── security.py         # per-format upload validation, token bucket
├── db/
│   ├── base.py             # engine, session factory, SQLite pragmas
│   ├── migrations/         # Alembic env + 0001_initial + 0002_conversation_history
│   └── models.py           # Document, Chunk, Job, Conversation, Message
├── ingestion/
│   ├── extractors/         # pdf, docx, plain-text registry
│   ├── loader.py           # backward-compatible extract_pdf wrapper
│   ├── chunker.py          # word-window chunking + content hashes
│   ├── indexer.py          # idempotent embed + index
│   └── worker.py           # SQLite job queue consumer
├── llm/
│   ├── client.py           # Groq chat via OpenAI SDK
│   └── embeddings.py       # local fastembed + optional OpenAI backends
├── retrieval/
│   ├── base.py             # VectorStore protocol, SearchHit
│   ├── fusion.py           # RRF + MMR
│   ├── sqlite_vec_store.py # sqlite-vec KNN + FTS5
│   ├── numpy_store.py      # exact cosine fallback
│   └── factory.py          # backend selection
├── services/
│   ├── rag_service.py      # hybrid retrieval orchestration
│   ├── answer_service.py   # history, cache, locks, persistence
│   ├── conversation_service.py # list/read/rename/delete, history trimming
│   └── document_service.py # upload/dedupe/list/delete
├── schemas/                # Pydantic request/response models
├── prompts/                # answer.md, ground_check.md, rewrite.md
├── ui/                     # no-build SPA: login, index, app.js, styles.css
└── evals/                  # golden cases + threshold runner
alembic.ini                 # Alembic entry point
scripts/                    # live hallucination check
tests/                      # unit + integration suites
docs/superpowers/           # approved design spec + executed plan
```

---

## Known limitations

- **Rewrite is heuristic.** A short non-referential question can trigger one
  extra cheap completion; a referential question with no pronoun may skip it.
- **Complex DOCX layouts.** Text boxes, floating shapes, and nested content can
  extract imperfectly. Paragraphs, headings, and tables are covered.
- **No OCR.** Image-only documents are rejected with `no_extractable_text`.
- **Single replica only.** The SQLite job queue and in-process caches are not
  multi-process safe.
- **SQLite only.** `DATABASE_URL` must be a SQLite URL.
- **No reranker.** The flag and seam exist, but `RERANK_ENABLED` is off.
- **No streaming.** Responses are returned whole.
- **No per-user accounts.** One workspace key; every browser session sees the
  same corpus and history.
- **No CSRF token.** `SameSite=Strict` is the control; deploy behind TLS with
  `UI_COOKIE_SECURE=true`.
- **Docker image tested, not pushed.** The image builds on Python 3.13, runs as
  an unprivileged user, and migrates the mounted volume on start.

---

## Roadmap

1. **pgvector/Postgres** behind the existing `VectorStore` protocol.
2. **Durable worker** (Redis/RQ or Postgres `SKIP LOCKED`) before horizontal
   scaling.
3. **Tool layer** — CRM and SQL tools plus a routing node.
4. **Reranker** — cross-encoder or provider rerank after RRF.
5. **Multi-tenant scoping** — per-tenant corpora, accounts, and quotas.
6. **Streaming answers** with incremental citation rendering.
7. **OCR** for scanned documents.
8. **CSV/XLSX/HTML** extractors on the same registry.

---

## License

Internal / proprietary. Not for redistribution.
