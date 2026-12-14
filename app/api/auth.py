from __future__ import annotations

from hashlib import sha256

from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from app.core.config import Settings
from app.services.tenant_service import DEFAULT_TENANT

SESSION_COOKIE = "cai_session"
_SALT = "company-ai-ui"
_TOKEN_VERSION = 1


def _serializer(settings: Settings) -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(
        settings.session_secret,
        salt=_SALT,
        signer_kwargs={"digest_method": sha256},
    )


def issue_session(settings: Settings, tenant_id: str = DEFAULT_TENANT) -> str:
    return _serializer(settings).dumps({"v": _TOKEN_VERSION, "tid": tenant_id})


def verify_session(settings: Settings, token: str) -> str | None:
    """Return the session's tenant id, or None when the token is invalid."""
    try:
        data = _serializer(settings).loads(
            token,
            max_age=settings.ui_session_max_age_s,
        )
    except (BadSignature, SignatureExpired):
        return None
    if not isinstance(data, dict) or data.get("v") != _TOKEN_VERSION:
        return None
    tenant_id = data.get("tid", DEFAULT_TENANT)
    return tenant_id if isinstance(tenant_id, str) and tenant_id else None


def session_cookie_options(settings: Settings) -> dict:
    return {
        "key": SESSION_COOKIE,
        "httponly": True,
        "samesite": "strict",
        "secure": settings.ui_cookie_secure,
        "max_age": settings.ui_session_max_age_s,
        "path": "/",
    }
