# Implementation Plan — Multi-turn, History, Multi-format Ingestion, UI

**Spec:** `docs/superpowers/specs/2026-12-06-company-ai-multiturn-ui-design.md`
**Date:** 2026-12-06
**Status:** Implemented and covered by the test suite. The task list below is preserved as written; it is not a live checklist.

## Task 1 — File type registry and settings

- [ ] Add `app/core/filetypes.py`: canonical types, MIME sets, magic bytes,
      `file_type_from_name`, `extension_for_type`.
- [ ] Extend `Settings` with `enabled_file_types`, `history_turns`,
      `history_token_budget`, `rewrite_enabled`, `rewrite_timeout_s`,
      `ui_session_secret`, `ui_session_max_age_s`, `ui_cookie_secure`.
- [ ] Add `Settings.file_types` property and a validator that rejects unknown
      types at construction.
- [ ] Add `itsdangerous` and `python-docx` dependencies; refresh `uv.lock`.

**Verify:** `uv run python -c "from app.core.config import Settings"`; a test
constructs `Settings(enabled_file_types="pdf,exe")` and expects `ValidationError`.

## Task 2 — Extractors and ingestion

- [ ] Add `app/ingestion/extractors/` with `pdf.py`, `office.py`, `plain.py`,
      and a registry `extract_document(path, file_type)`.
- [ ] Keep `app.ingestion.loader.extract_pdf` as a compatibility wrapper.
- [ ] Update `Indexer` to derive the type from the filename and call
      `extract_document`.
- [ ] Update `validate_upload` for per-type extension/MIME/magic.
- [ ] Update `DocumentService.create_or_get` to store `{sha256}{suffix}`.

**Verify:** unit tests for each extractor; existing PDF tests still pass.

## Task 3 — Conversation persistence

- [ ] Add `Conversation.updated_at` and `Message` composite index.
- [ ] Add migration `0002_conversation_history.py` (idempotent via inspector).
- [ ] Add `ConversationService` with `ensure`, `load_history`, `add_turn`,
      `list`, `get`, `rename`, `delete`.
- [ ] Add `app/schemas/conversation.py`.

**Verify:** `alembic upgrade head` on a fresh DB; unit tests for list/rename/delete
and history trimming.

## Task 4 — History API

- [ ] Add `app/api/routers/conversations.py`:
      `GET /conversations`, `GET /conversations/{id}/messages`,
      `PATCH /conversations/{id}`, `DELETE /conversations/{id}`,
      `GET /capabilities`.
- [ ] Wire the router in `create_app`.
- [ ] Return `404 unknown_conversation`; parse stored `sources_json` into
      `Citation` objects.

**Verify:** integration tests for all routes, auth, ordering, and 404s.

## Task 5 — Multi-turn graph and answer service

- [ ] Extend `AgentState` with `history`, `standalone_question`, `rewritten`.
- [ ] Add `app/agent/rewrite.py` with the referential heuristic and prompt.
- [ ] Add the `rewrite` node; route `retrieve` through `standalone_question`.
- [ ] Add the history block to the answer prompt; label it context, not evidence.
- [ ] Update `AnswerService` to load history before the turn, fingerprint it into
      the cache key, pass it to the graph, and persist on cache hits.
- [ ] Allow `ChatLLM.complete(..., max_tokens=None)` for the 128-token rewrite.

**Verify:** multi-turn integration test with a fake LLM; cache-key test; rewrite
fallback test; existing grounding tests unchanged.

## Task 6 — Browser auth

- [ ] Add `app/api/auth.py`: issue/verify session, `require_auth` (header or
      cookie), `SESSION_COOKIE`.
- [ ] Add `app/api/routers/ui.py`: `GET /ui`, `GET /ui/`, `GET/POST /ui/login`,
      `POST /ui/logout`.
- [ ] Add `login_bucket` to app state; rate-limit login by client IP.
- [ ] Switch protected routes from `require_api_key` to `require_auth`.
- [ ] Mount `/ui/static`.

**Verify:** login sets HttpOnly cookie; wrong key 401; tampered/expired cookie
401; header auth still 200; logout clears.

## Task 7 — UI

- [ ] `app/ui/login.html` — centered card, password field, error slot.
- [ ] `app/ui/index.html` — sidebar, chat pane, composer, documents panel.
- [ ] `app/ui/styles.css` — responsive layout, badges, citation chips, toasts.
- [ ] `app/ui/app.js` — state, fetches, conversation CRUD, chat, upload polling,
      document CRUD, textContent rendering.
- [ ] Handle 401 by redirecting to `/ui/login`.

**Verify:** `/ui` serves the SPA; a smoke test asserts HTML and asset responses.

## Task 8 — Tests and documentation

- [ ] Add fixtures for DOCX/TXT/MD and multi-turn LLM behavior.
- [ ] Add unit/integration tests listed in the spec.
- [ ] Update `.env.example` and `README.md` (formats, memory settings, history
      API, UI, auth, migration).
- [ ] Run `uv run pytest -q`, `uv run ruff check .`, `uv run mypy app`.
- [ ] Commit.

## Done criteria

- All existing tests pass, plus the new coverage.
- `alembic upgrade head` works on fresh and existing databases.
- A DOCX upload is searchable and citable.
- Turn 2 resolves a pronoun from turn 1.
- History list/read/rename/delete work over HTTP.
- The UI logs in, lists conversations, chats, shows citations, uploads, and
  deletes documents.
- Ruff and mypy are clean.
