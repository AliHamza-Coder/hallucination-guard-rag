from __future__ import annotations

import secrets
import uuid
from hashlib import sha256

from sqlalchemy import select

from app.core.config import Settings
from app.db.models import Tenant

DEFAULT_TENANT = "default"


def hash_api_key(api_key: str) -> str:
    return sha256(api_key.encode("utf-8")).hexdigest()


def create_tenant(session_factory, name: str, api_key: str) -> Tenant:
    """Create a tenant; only the hash of its API key is stored."""
    if not name.strip():
        raise ValueError("tenant name must not be empty")
    if not api_key:
        raise ValueError("tenant API key must not be empty")
    tenant = Tenant(
        id=str(uuid.uuid4()),
        name=name.strip(),
        api_key_hash=hash_api_key(api_key),
        active=True,
    )
    with session_factory() as session:
        session.add(tenant)
        session.commit()
        session.refresh(tenant)
    return tenant


def resolve_tenant(settings: Settings, session_factory, api_key: str) -> str | None:
    """Map an API key to a tenant id.

    The bootstrap ``APP_API_KEY`` always maps to the default tenant. Tenant keys
    are only honoured when multi-tenancy is enabled.
    """
    if not api_key:
        return None
    if secrets.compare_digest(api_key, settings.app_api_key):
        return DEFAULT_TENANT
    if not settings.multi_tenancy_enabled:
        return None
    digest = hash_api_key(api_key)
    with session_factory() as session:
        tenant = session.scalar(
            select(Tenant).where(
                Tenant.api_key_hash == digest,
                Tenant.active.is_(True),
            )
        )
    return tenant.id if tenant is not None else None


def tenant_is_active(session_factory, tenant_id: str) -> bool:
    if tenant_id == DEFAULT_TENANT:
        return True
    with session_factory() as session:
        tenant = session.get(Tenant, tenant_id)
    return bool(tenant is not None and tenant.active)
