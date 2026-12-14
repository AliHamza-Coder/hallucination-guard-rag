from __future__ import annotations

from app.core.security import TokenBucket
from app.services.tenant_service import DEFAULT_TENANT


def corpus_version(state, tenant_id: str) -> int:
    """Per-tenant corpus version; the default tenant keeps the legacy field."""
    if tenant_id == DEFAULT_TENANT:
        return int(getattr(state, "corpus_version", 0))
    return int(getattr(state, "corpus_versions", {}).get(tenant_id, 0))


def bump_corpus_version(state, tenant_id: str) -> None:
    if tenant_id == DEFAULT_TENANT:
        state.corpus_version = int(getattr(state, "corpus_version", 0)) + 1
    else:
        versions = getattr(state, "corpus_versions", None)
        if versions is None:
            versions = {}
            state.corpus_versions = versions
        versions[tenant_id] = int(versions.get(tenant_id, 0)) + 1
    state.answer_cache.clear()


def tenant_bucket(app, kind: str, tenant_id: str) -> TokenBucket:
    """One token bucket per tenant, falling back to the legacy default bucket."""
    if tenant_id == DEFAULT_TENANT:
        return getattr(app.state, f"{kind}_bucket")
    buckets = getattr(app.state, f"{kind}_buckets")
    bucket = buckets.get(tenant_id)
    if bucket is None:
        settings = app.state.settings
        rate = {
            "chat": settings.chat_rate_per_min,
            "ingest": settings.ingest_rate_per_min,
        }[kind]
        bucket = TokenBucket(rate, burst=rate)
        buckets[tenant_id] = bucket
    return bucket
