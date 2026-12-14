from __future__ import annotations

from app.db.models import Tenant
from app.services.tenant_service import (
    DEFAULT_TENANT,
    create_tenant,
    hash_api_key,
    resolve_tenant,
    tenant_is_active,
)


def test_create_tenant_stores_only_a_key_hash(settings, session_f):
    tenant = create_tenant(session_f, "Acme", "key-a")

    assert tenant.id != DEFAULT_TENANT
    with session_f() as session:
        row = session.get(Tenant, tenant.id)
        assert row is not None
        assert row.api_key_hash == hash_api_key("key-a")
        assert row.api_key_hash != "key-a"
        assert row.active is True


def test_resolve_tenant_matches_tenant_and_bootstrap_keys(settings, session_f):
    settings.multi_tenancy_enabled = True
    tenant = create_tenant(session_f, "Acme", "key-a")

    assert resolve_tenant(settings, session_f, "key-a") == tenant.id
    assert resolve_tenant(settings, session_f, "test-key") == DEFAULT_TENANT
    assert resolve_tenant(settings, session_f, "unknown") is None


def test_resolve_tenant_ignores_tenant_keys_when_disabled(settings, session_f):
    create_tenant(session_f, "Acme", "key-a")

    assert resolve_tenant(settings, session_f, "key-a") is None
    assert resolve_tenant(settings, session_f, "test-key") == DEFAULT_TENANT


def test_inactive_tenant_cannot_resolve(settings, session_f):
    settings.multi_tenancy_enabled = True
    tenant = create_tenant(session_f, "Acme", "key-a")
    with session_f() as session:
        session.get(Tenant, tenant.id).active = False
        session.commit()

    assert resolve_tenant(settings, session_f, "key-a") is None
    assert tenant_is_active(session_f, tenant.id) is False
    assert tenant_is_active(session_f, DEFAULT_TENANT) is True


def test_documents_are_unique_per_tenant_not_globally(settings, session_f):
    from app.db.models import Document

    with session_f() as session:
        session.add_all(
            [
                Document(
                    filename="a.pdf",
                    source_path="a",
                    sha256="same",
                    size_bytes=1,
                    mime="application/pdf",
                    tenant_id="tenant-a",
                ),
                Document(
                    filename="b.pdf",
                    source_path="b",
                    sha256="same",
                    size_bytes=1,
                    mime="application/pdf",
                    tenant_id="tenant-b",
                ),
            ]
        )
        session.commit()
