from __future__ import annotations

import secrets

from fastapi import Header, Request

from app.api.auth import SESSION_COOKIE, verify_session
from app.core.config import Settings
from app.core.errors import Unauthorized


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def require_auth(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """Accept the API key header (scripts) or a signed browser session cookie."""
    settings = request.app.state.settings
    if x_api_key and secrets.compare_digest(x_api_key, settings.app_api_key):
        return
    token = request.cookies.get(SESSION_COOKIE)
    if token and verify_session(settings, token):
        return
    raise Unauthorized()
