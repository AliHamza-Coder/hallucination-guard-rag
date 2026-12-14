from __future__ import annotations

from html import escape
from pathlib import Path

from fastapi import APIRouter, Form, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

from app.api.auth import (
    SESSION_COOKIE,
    issue_session,
    session_cookie_options,
    verify_session,
)
from app.core.errors import CompanyAIError
from app.core.security import enforce_rate
from app.services.tenant_service import resolve_tenant

UI_DIR = Path(__file__).resolve().parents[2] / "ui"
router = APIRouter(include_in_schema=False)


def _has_session(request: Request) -> bool:
    token = request.cookies.get(SESSION_COOKIE)
    return bool(token and verify_session(request.app.state.settings, token) is not None)


def _login_html(error: str = "") -> str:
    html = (UI_DIR / "login.html").read_text(encoding="utf-8")
    block = f'<p class="error" role="alert">{escape(error)}</p>' if error else ""
    return html.replace("<!-- error -->", block)


@router.get("/ui")
@router.get("/ui/")
def ui_index(request: Request):
    if not _has_session(request):
        return RedirectResponse("/ui/login", status_code=303)
    return FileResponse(UI_DIR / "index.html")


@router.get("/ui/login", response_class=HTMLResponse)
def login_page(request: Request):
    if _has_session(request):
        return RedirectResponse("/ui/", status_code=303)
    return HTMLResponse(_login_html())


@router.post("/ui/login", response_class=HTMLResponse)
def login(request: Request, api_key: str = Form(...)):
    settings = request.app.state.settings
    client = request.client.host if request.client else "unknown"
    try:
        enforce_rate(request.app.state.login_bucket, client)
    except CompanyAIError:
        return HTMLResponse(
            _login_html("Too many attempts. Try again in a minute."),
            status_code=429,
        )

    tenant_id = resolve_tenant(settings, request.app.state.session_factory, api_key)
    if tenant_id is None:
        return HTMLResponse(_login_html("Invalid API key."), status_code=401)

    response = RedirectResponse("/ui/", status_code=303)
    response.set_cookie(
        value=issue_session(settings, tenant_id),
        **session_cookie_options(settings),
    )
    return response


@router.post("/ui/logout")
def logout():
    response = RedirectResponse("/ui/login", status_code=303)
    response.delete_cookie(SESSION_COOKIE, path="/")
    return response
