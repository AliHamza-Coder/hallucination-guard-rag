from __future__ import annotations

from fastapi import Header, Request

from app.api.auth import SESSION_COOKIE, verify_session
from app.core.config import Settings
from app.core.errors import Unauthorized
from app.services.tenant_service import (
    DEFAULT_TENANT,
    resolve_tenant,
    tenant_is_active,
)


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def current_tenant(request: Request) -> str:
    return getattr(request.state, "tenant_id", DEFAULT_TENANT)


def require_auth(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> str:
    """Accept an API key header or a signed session, and resolve its tenant."""
    settings = request.app.state.settings
    if x_api_key:
        tenant_id = resolve_tenant(
            settings, request.app.state.session_factory, x_api_key
        )
        if tenant_id is not None:
            request.state.tenant_id = tenant_id
            return tenant_id
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        tenant_id = verify_session(settings, token)
        if tenant_id is not None and (
            not settings.multi_tenancy_enabled
            or tenant_is_active(request.app.state.session_factory, tenant_id)
        ):
            request.state.tenant_id = tenant_id
            return tenant_id
    raise Unauthorized()
