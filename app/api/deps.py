from __future__ import annotations

import secrets

from fastapi import Header, Request

from app.core.config import Settings
from app.core.errors import Unauthorized


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def require_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    expected = request.app.state.settings.app_api_key
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise Unauthorized()
