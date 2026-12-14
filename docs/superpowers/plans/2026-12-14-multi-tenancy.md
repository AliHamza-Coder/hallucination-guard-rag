# Multi-Tenancy Design

**Status:** Implemented behind `MULTI_TENANCY_ENABLED=false` (default off). See "Implementation notes" at the end for where the shipped code differs from the original design. Multi-tenancy is the one item that cannot be done safely in a small patch: it changes the data model, every query, the vector/FTS index, authentication, and the cache keys. A rushed version would create cross-tenant leakage, which is worse than a documented single-tenant limitation.

**Goal:** Isolate corpora, conversations, documents, jobs, and caches per tenant while keeping one deployment and one database.

## Current state

- One workspace `APP_API_KEY`; browser sessions are signed with it.
- `documents`, `chunks`, `jobs`, `conversations`, `messages` have no tenant column.
- `chunks_vec` and `chunks_fts` are global.
- `RagService._assert_embedding_model_consistent` scans all ready chunks.
- Retrieval, answer cache, and thread locks are process-global.

## Proposed design

1. **Schema** — add `tenant_id TEXT NOT NULL DEFAULT 'default'` to `documents`, `conversations`; add `tenant_id` to `chunks` (denormalized for filtering) and `jobs`. Migration `0003_tenants` backfills `'default'` and creates composite indexes `(tenant_id, status)` and `(tenant_id, created_at)`.
2. **Auth** — replace the single key with a `tenants` table: `id`, `name`, `api_key_hash`, `created_at`, `active`. `require_auth` resolves the key to a tenant and attaches `request.state.tenant_id`. Keep `APP_API_KEY` as a bootstrap key mapped to `default` for backward compatibility.
3. **Scoping** — every service method takes `tenant_id` and filters. Document delete verifies the document belongs to the tenant before touching the index.
4. **Index** — add `tenant_id` to `chunks_vec` metadata and to FTS rows; filter in both KNN and BM25 queries. `sync_document`/`delete_document` already key on document, so isolation follows document ownership.
5. **Caches and locks** — cache key becomes `(tenant_id, question_hash, corpus_version, history_digest)`; thread locks become `(tenant_id, conversation_id)`; `corpus_version` becomes per-tenant.
6. **Quotas** — per-tenant rate buckets and upload limits read from the `tenants` table.
7. **Tests** — two tenants with identical filenames; tenant A cannot list, delete, retrieve, or cite tenant B's document; conversation IDs are not enumerable across tenants.

## Migration and rollout

- Deploy schema + backfill with auth still on the bootstrap key (no behaviour change).
- Add tenant resolution behind `MULTI_TENANCY_ENABLED=false`.
- Enable and create tenants; keep the bootstrap key for the default tenant.
- Remove global cache keys only after a full restart.

## Acceptance criteria (when implemented)

- A document ingested by tenant A is invisible to tenant B in list, search, citations, and delete.
- A conversation created by tenant A cannot be read or renamed by tenant B.
- Existing single-tenant installs keep working with no data rewrite.

## Implementation notes

- **Schema and migration:** `tenants` table plus `tenant_id` columns on `documents`, `chunks`, `jobs`, and `conversations`; migration `0003_tenants` is idempotent, backfills `'default'`, replaces the global unique `documents.sha256` constraint with per-tenant uniqueness (`uq_documents_tenant_sha`), and adds composite tenant indexes. Existing UI session cookies without a tenant claim keep resolving to `default`.
- **Auth:** `require_auth` resolves header keys through `tenants` (`hash_api_key` only, never plaintext) and UI sessions carry the tenant id; `APP_API_KEY` always maps to `default`. Unknown or inactive tenant keys are rejected when enabled; when disabled only `APP_API_KEY` is accepted, preserving old behaviour.
- **Retrieval isolation:** rather than adding a tenant column to the `sqlite-vec`/FTS shadow tables, both vector and keyword searches filter through documented ownership joins (`documents.tenant_id`) in `load_hits` and `fts_search`. This keeps schema/rebuild risk out of the vector extension while ensuring the same result; tests cover both `SqliteVecStore` and `NumpyCosineStore`.
- **Caches, locks, corpus versions:** answer cache keys, thread locks, corpus versions, and token buckets are all keyed by tenant; `bump_corpus_version` clears the cache and is bumped per tenant after ingest and delete.
- **Quotas:** rate buckets are per tenant using the global configured rates; per-tenant custom quota columns (for example per-tenant upload ceilings) are not implemented yet.
- **Tests:** `tests/unit/test_tenant_service.py`, `tests/integration/test_tenancy.py`, `tests/unit/test_store.py`, and `tests/integration/test_migrations.py` cover cross-tenant list/retrieve/cite/delete/conversation isolation, cache partitioning, UI session tenant resolution, migration backfill/downgrade, and per-tenant uniqueness.
