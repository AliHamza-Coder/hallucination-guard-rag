# Streaming Answers Plan

**Goal:** Add a streaming endpoint that reports pipeline stages while the grounded answer is produced, and update the UI to consume it.

**Architecture:** Server-Sent Events on `POST /chat/stream`. The graph is streamed with LangGraph `astream(stream_mode="updates")`; node updates map to `retrieving`, `answering`, `verifying` stages. The final event carries the same `ChatResponse` as `/chat`. Raw answer tokens are **not** streamed before the grounding gate, because showing unverified text would defeat the product's core promise.

**Tech Stack:** FastAPI `StreamingResponse`, SSE, LangGraph streaming, plain JS `fetch` + `ReadableStream`.

**Spec:** User-requested improvement list (2026-12-14).

## Files

- Modify: `app/services/answer_service.py` — add `answer_events()` async generator sharing the lock/cache/persistence path.
- Modify: `app/api/routers/chat.py` — add `POST /chat/stream` returning `text/event-stream`.
- Modify: `app/ui/static/app.js` — try the stream, render stage labels, fall back to `/chat`.
- Create: `tests/integration/test_chat_stream.py` — event sequence, grounded final payload, auth, refusal path.
- Modify: `README.md` — document the endpoint and the "verified-before-display" tradeoff.

## Interfaces

Event payloads:

```json
{"type": "stage", "stage": "retrieving"}
{"type": "final", "data": {"conversation_id": "...", "answer": "...", "citations": [], "grounded": true, "latency_ms": 0}}
{"type": "error", "code": "upstream_unavailable", "message": "..."}
```

## Tasks

- [x] **Task 1: Refactor `AnswerService`** — extract cache-key/history setup and finalization so `answer()` and `answer_events()` cannot drift.
- [x] **Task 2: Implement `answer_events()`** — cache hit emits `final` immediately; otherwise stream node updates, accumulate final state, persist and cache once.
- [x] **Task 3: Add SSE route** with `Cache-Control: no-cache`, `X-Accel-Buffering: no`, and rate limiting identical to `/chat`.
- [x] **Task 4: UI** — pending bubble shows stage text; final replaces it; on network/parse failure fall back to `jsonApi("/chat", ...)`.
- [x] **Task 5: Tests + lint + mypy.**

## Acceptance

- `/chat/stream` yields at least one `stage` event and exactly one `final` event for a cache miss.
- Refusal path still yields `grounded: false` with zero citations.
- Streaming disabled/failing in the browser does not break chat.
