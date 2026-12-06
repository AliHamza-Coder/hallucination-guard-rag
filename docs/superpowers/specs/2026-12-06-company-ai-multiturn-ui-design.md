# Company AI — Multi-turn, History, Multi-format Ingestion, and UI

**Date:** 2026-12-06
**Status:** Approved
**Builds on:** `2026-12-06-company-ai-rag-core-design.md`

## Problem

The v1 RAG core has no conversational memory, no history API, no UI, and accepts
PDF only. The `conversations` and `messages` tables already persist every turn,
but nothing reads them back into the prompt or exposes them to a client.

## Goals

1. **Multi-turn memory.** Follow-up questions resolve against recent turns, with
   retrieval driven by a standalone query when the question is referential.
2. **History API.** List, read, rename, and delete conversations.
3. **Multi-format ingestion.** PDF, DOCX, TXT, and Markdown behind one extractor
   interface and a startup-validated settings allowlist.
4. **Web UI.** A no-build vanilla JS SPA with a conversation sidebar, chat,
   citations, uploads, and document management.
5. **Safe browser auth.** A signed HttpOnly cookie issued after verifying the
   existing `APP_API_KEY`; header auth continues to work for scripts.

## Non-goals

- Streaming responses, markdown rendering, per-user accounts, OCR, CSV/XLSX/HTML.
- Reranking, pgvector, multi-tenancy, durable worker.

## Decisions

### File types

Supported set: `pdf`, `docx`, `txt`, `md`.

| Type | Extractor | Magic check | MIME |
|---|---|---|---|
| `pdf` | pypdf | `%PDF` | `application/pdf` |
| `docx` | python-docx | `PK\x03\x04` (ZIP) | `application/vnd.openxmlformats-officedocument.wordprocessingml.document`, `application/octet-stream` |
| `txt` | UTF-8 text | none | `text/plain`, `application/octet-stream` |
| `md` | UTF-8 text | none | `text/markdown`, `text/plain`, `application/octet-stream` |

`ENABLED_FILE_TYPES=pdf,docx,txt,md` is parsed into a set and validated at
settings construction against a canonical registry. An unknown type fails boot.
The upload validator enforces extension, MIME, magic bytes where applicable, and
size. Stored uploads keep their real suffix (`{sha256}.{ext}`), not `.pdf`.

DOCX extraction walks paragraphs in order, prefixes heading-style paragraphs
with `## ` (level from the style name), and serializes tables row-wise as
`cell | cell`. TXT/MD are decoded with UTF-8 and `errors="replace"`.

All formats converge on the same text → chunk → embed → retrieve → cite path.
The chat layer remains format-agnostic.

### Multi-turn memory

- `HISTORY_TURNS=6` (messages are loaded as up to `2 × turns` rows).
- `HISTORY_TOKEN_BUDGET=2000`, approximated as `len(text) / 4`; oldest turns are
  trimmed first.
- `REWRITE_ENABLED=true`, `REWRITE_TIMEOUT_S=5`.
- A new `rewrite` graph node runs before `retrieve`:
  - no history, or a non-referential question → `standalone_question = question`
  - referential question → one Groq call, capped at 128 completion tokens
  - any failure → fall back to the raw question, never fail the chat
- Referential heuristic: the question is ≤ 4 words, or contains a pronoun
  (`it, its, that, this, they, them, their, those, these, he, she, him, her`),
  or starts with `and`, `what about`, `how about`.
- `retrieve` uses `standalone_question`; `answer` uses the original question plus
  a labelled history block. History is explicitly **context, not evidence**:
  citations must come from the retrieved CONTEXT, and the grounding gate ignores
  history entirely.
- The answer cache key becomes
  `(sha256(normalized_question), corpus_version, sha256(history))`.
- Cache hits persist the turn, closing the existing history gap.

### History API

| Method | Path | Response |
|---|---|---|
| `GET` | `/conversations?limit=50&offset=0` | `[{id,title,created_at,updated_at,message_count,last_message_preview}]` newest first |
| `GET` | `/conversations/{id}/messages?limit=200&offset=0` | `{conversation, messages:[{id,role,content,citations,grounded,latency_ms,created_at}]}` |
| `PATCH` | `/conversations/{id}` | rename (`{"title": "..."}`) |
| `DELETE` | `/conversations/{id}` | `204`, cascade messages |
| `GET` | `/capabilities` | `{file_types, max_upload_mb}` |

Unknown IDs return `404 unknown_conversation`. `updated_at` is bumped on every
persisted turn.

### Persistence

- Add `conversations.updated_at` (timezone-aware, non-null).
- Add index `messages(conversation_id, created_at)`.
- Migration `0002` is idempotent: it inspects the live schema before adding the
  column or index, because `0001` imports live models and `create_all` may have
  already created them on a fresh database.

### Auth

- `itsdangerous.URLSafeTimedSerializer`, salt `company-ai-ui`.
- Signing key is `UI_SESSION_SECRET` when set; otherwise
  `HMAC-SHA256(APP_API_KEY, "company-ai-ui-session-v1")`.
- `POST /ui/login` verifies `APP_API_KEY` with `compare_digest`, is rate-limited
  to 5 attempts/min per IP, and sets `cai_session`: HttpOnly, SameSite=Strict,
  `Path=/`, `Max-Age=UI_SESSION_MAX_AGE_S` (default 7 days), `Secure` only when
  `UI_COOKIE_SECURE=true`.
- `require_auth` accepts a valid `X-API-Key` header **or** a valid cookie.
- `POST /ui/logout` clears the cookie.
- CSRF posture: SameSite=Strict plus JSON/multipart same-origin requests. No
  separate CSRF token in this slice; documented as residual risk.

### UI

Files under `app/ui/`, served by FastAPI:

- `/ui` and `/ui/` → `index.html` (redirect to login without a session)
- `/ui/static/*` → JS/CSS
- `/ui/login`, `/ui/logout` → login flow

Features:

- Login page.
- Sidebar: new chat, conversation list, rename, delete, active state, mobile
  drawer.
- Chat: user/assistant bubbles, typing indicator, citation chips, grounded /
  refused badge, Enter to send, Shift+Enter newline.
- Documents: drag-drop upload, accept list from `/capabilities`, job polling,
  status list, delete.
- Errors surfaced as toasts from `{code, message}`.
- Model and document text rendered with `textContent` only.

No framework, no build step, no new frontend dependency.

## Architecture changes

```
START ─► rewrite ─► retrieve ─► answer ─► ground_check ─► END
             │          │
             │          └─ uses standalone_question
             └─ no-op unless referential history exists

POST /chat ─► AnswerService
                 ├─ ConversationService.load_history (before new turn)
                 ├─ cache key includes history fingerprint
                 ├─ graph.ainvoke({question, history})
                 └─ ConversationService.add_turn (also on cache hit)
```

New modules:

- `app/core/filetypes.py` — canonical types, MIME, magic bytes
- `app/ingestion/extractors/` — `pdf.py`, `office.py`, `plain.py`, registry
- `app/services/conversation_service.py` — history load, list/get/rename/delete
- `app/schemas/conversation.py` — API schemas
- `app/api/routers/conversations.py` — history + capabilities routes
- `app/api/auth.py` — session issue/verify, `require_auth`
- `app/api/routers/ui.py` — login/logout/page routes
- `app/ui/` — `index.html`, `login.html`, `app.js`, `styles.css`
- `app/db/migrations/versions/0002_conversation_history.py`

## Error handling

| Code | HTTP | Cause |
|---|---|---|
| `invalid_file_type` | 400 | Disabled extension, MIME mismatch, or bad magic |
| `extraction_failed` | 422 | Parser could not read the file |
| `unknown_conversation` | 404 | Conversation ID not found |
| `rate_limited` | 429 | Chat, ingest, or login bucket exhausted |
| `unauthorized` | 401 | Bad/missing header and cookie |

Rewrite and judge failures degrade to a raw question / `grounded:false`; they
never produce a 5xx.

## Testing

- **Extractors:** PDF fixture, DOCX fixture (paragraphs + heading + table), TXT,
  MD, disabled type, magic mismatch.
- **Settings:** unknown file type rejected at construction.
- **Memory:** history reaches the answer prompt; rewrite fires only on
  referential questions; rewrite failure falls back; cache key changes with
  history; cache hit still persists the turn.
- **History API:** list ordering, message shape, rename, delete, 404, auth.
- **Auth:** login sets a cookie; wrong key rejected; tampered/expired cookie
  rejected; header auth still works; logout clears.
- **UI:** `/ui` redirects without a session and serves HTML with one; static
  assets are served.
- **E2E:** DOCX upload → worker → two-turn chat where turn 2 depends on turn 1.
- **Migration:** `alembic upgrade head` on a fresh DB and on a pre-0002 DB.

## Risks

- Complex DOCX layouts (text boxes, floating shapes) extract imperfectly.
- Memory can carry a weak earlier answer; grounding still blocks uncited claims,
  but retrieval rewrites can drift. Mitigated by the turn cap, timeout, and
  fallback.
- Cookie auth over plain HTTP is only acceptable on localhost; production must
  set `UI_COOKIE_SECURE=true` behind TLS.
- `updated_at` has one-second-ish resolution on some SQLite paths; ordering ties
  fall back to `id`, which is acceptable for an internal tool.

## Rollout

Additive only. `alembic upgrade head`, set the new optional env vars, open
`/ui`. Existing API clients are unaffected.
