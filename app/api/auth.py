from __future__ import annotations

from hashlib import sha256

from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from app.core.config import Settings

SESSION_COOKIE = "cai_session"
_SALT = "company-ai-ui"
_TOKEN_VERSION = 1


def _serializer(settings: Settings) -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(
        settings.session_secret,
        salt=_SALT,
        signer_kwargs={"digest_method": sha256},
    )


def issue_session(settings: Settings) -> str:
    return _serializer(settings).dumps({"v": _TOKEN_VERSION})


def verify_session(settings: Settings, token: str) -> bool:
    try:
        data = _serializer(settings).loads(
            token,
            max_age=settings.ui_session_max_age_s,
        )
    except (BadSignature, SignatureExpired):
        return False
    return isinstance(data, dict) and data.get("v") == _TOKEN_VERSION


def session_cookie_options(settings: Settings) -> dict:
    return {
        "key": SESSION_COOKIE,
        "httponly": True,
        "samesite": "strict",
        "secure": settings.ui_cookie_secure,
        "max_age": settings.ui_session_max_age_s,
        "path": "/",
    }
