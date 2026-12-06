# Company AI — RAG Core

Single-tenant FastAPI + LangGraph assistant that answers questions over your
company PDFs with citations, and refuses when the answer is not in the corpus.

The v1 slice deliberately contains **only** the RAG core: PDF ingestion, hybrid
retrieval, a cited answer graph, a grounding gate, and an eval suite. CRM/SQL
tools, Google Drive, multi-step routing, multi-tenancy, and a UI are out of
scope.

## How it works

```
POST /ingest ──► validate PDF ──► documents row + jobs row (202)
                                        │
                              in-process worker (SQLite queue)
                                        │
                          pypdf ─► chunks ─► OpenAI embeddings
                                        │
                       sqlite-vec (KNN) + FTS5 (BM25)
                                        │
POST /chat ──► LangGraph: retrieve ─► answer ─► ground_check
                     │                              │
              RRF fusion + MMR            citation check (LLM judge only
                     │                     for suspect sentences, 2 s cap)
              top 5 cited chunks                     │
                                          grounded ? answer : refusal
```

- **Retrieval:** vector KNN + FTS5 BM25, fused with reciprocal rank fusion
  (`k=60`), then MMR (`λ=0.7`) down to 5 chunks.
- **Answering:** Groq `openai/gpt-oss-120b` (OpenAI-compatible API), temperature
  0, `reasoning_effort=low`, 1024 completion tokens.
- **Grounding:** every sentence must cite a retrieved chunk and clear a lexical
  support threshold. Suspect answers go to a strict LLM judge with a 2 s
  timeout; on timeout the answer degrades to `grounded: false`, never a 5xx.
- **Refusal:** HTTP 200 with `grounded: false` and `citations: []`.
- **Idempotency:** SHA-256 document dedupe; chunk content hashes mean a re-index
  embeds nothing that is already stored.

## Quickstart

Requirements: Python 3.13+, [uv](https://docs.astral.sh/uv/), Docker (optional).

```bash
cp .env.example .env          # fill in the three required keys
make install
make migrate
make dev                      # http://127.0.0.1:8000/docs
```

### Required environment

| Variable | Required | Default | Notes |
|---|---|---|---|
| `GROQ_API_KEY` | yes | — | Groq console key |
| `OPENAI_API_KEY` | yes | — | used for embeddings only |
| `APP_API_KEY` | yes | — | sent as `X-API-Key` on every request |
| `GROQ_MODEL` | no | `openai/gpt-oss-120b` | `openai/gpt-oss-20b` is cheaper |
| `GROQ_REASONING_EFFORT` | no | `low` | keeps reasoning from eating the answer budget |
| `EMBEDDING_MODEL` | no | `text-embedding-3-small` | changing it requires a re-index |
| `DATABASE_URL` | no | `sqlite:///./data/app.db` | v1 is SQLite-only |
| `MAX_UPLOAD_MB` | no | `25` | |
| `RERANK_ENABLED` | no | `false` | reserved; off in v1 |
| `CHAT_RATE_PER_MIN` | no | `10` | per process, token bucket |
| `INGEST_RATE_PER_MIN` | no | `5` | per process, token bucket |

The app refuses to boot if any required secret is missing.

> **Model note (verified 2026-12):** `llama-3.3-70b-versatile` and
> `llama-3.1-8b-instant` are no longer available on Groq's free/developer tier.
> The default is the production `openai/gpt-oss-120b`.

## API

All routes except `/health` and `/ready` require `X-API-Key`.

```bash
# Upload a PDF (202 new, 200 duplicate)
curl -s -X POST http://127.0.0.1:8000/ingest \
  -H "X-API-Key: $APP_API_KEY" \
  -F "file=@handbook.pdf"

# Poll the ingestion job
curl -s http://127.0.0.1:8000/jobs/<job_id> -H "X-API-Key: $APP_API_KEY"

# List / delete documents
curl -s http://127.0.0.1:8000/documents -H "X-API-Key: $APP_API_KEY"
curl -s -X DELETE http://127.0.0.1:8000/documents/<doc_id> -H "X-API-Key: $APP_API_KEY"

# Ask a question (omit conversation_id to start a thread)
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "X-API-Key: $APP_API_KEY" -H "Content-Type: application/json" \
  -d '{"question": "How long do refunds take?", "conversation_id": null}'
```

```json
{
  "conversation_id": "0b6f...",
  "answer": "Refunds are processed within 30 days [c1].",
  "citations": [
    {
      "citation_id": "c1",
      "chunk_id": "...",
      "document_id": "...",
      "filename": "handbook.pdf",
      "snippet": "Refunds are processed within 30 days..."
    }
  ],
  "grounded": true,
  "latency_ms": 842
}
```

Errors use `{"code": "...", "message": "..."}` with stable codes such as
`invalid_file_type`, `file_too_large`, `no_extractable_text`,
`embedding_model_mismatch`, `rate_limited`, `upstream_unavailable`.

## Tests and evals

```bash
make test        # unit + integration, no network
make lint
make typecheck
make eval        # offline golden set from data/eval_cache.json
make eval-live   # runs the golden set against the real pipeline + corpus
```

The eval gate fails below: recall@5 ≥ 0.80, citation validity ≥ 0.90,
faithfulness ≥ 0.80, refusal correctness = 1.00.

`data/eval_cache.json` is an array of
`{"question": "...", "response": {...}}` entries. Build it from live answers so
offline runs are reproducible.

### Live hallucination check (real Groq)

```bash
make hallucination-check        # 12 answerable + 10 unanswerable questions
make hallucination-check-real   # same suite with real OpenAI embeddings
```

This runs the real `openai/gpt-oss-120b` answer path and grounding gate. It
passes only when every out-of-corpus question is refused with zero citations and
every answerable question is grounded with a valid citation, i.e. hallucination
rate **0**. The report lands at `data/hallucination_report.json`.

Without `OPENAI_API_KEY` the default command uses a deterministic hashing
embedder as a test double; retrieval still uses FTS5 BM25 + RRF + MMR, but dense
similarity is not the production model. Use `hallucination-check-real` once the
OpenAI key is present.

## Ops

```bash
docker compose up --build -d     # API on :8000, data/ mounted
docker compose logs -f api
```

- SQLite runs in WAL mode with a 5 s busy timeout.
- `data/` holds `app.db`, `checkpoints.db`, and uploaded PDFs; back it up.
- Ingestion runs inside the API process. Run exactly **one** API replica in v1;
  a second replica would double-claim jobs (the queue is a single SQLite table).
- Scanned PDFs are rejected with `no_extractable_text` (OCR is out of scope).

## Roadmap

1. pgvector/Postgres swap behind the existing `VectorStore` protocol.
2. Durable worker (Redis/RQ or Postgres `SKIP LOCKED`) before horizontal scaling.
3. CRM and SQL tools plus a router node.
4. Reranker on (the flag and seam already exist).
5. Multi-tenant scoping and per-tenant corpora.
