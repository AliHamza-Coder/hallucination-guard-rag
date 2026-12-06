from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

router = APIRouter()


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.get("/ready")
def ready(request: Request):
    try:
        with request.app.state.session_factory() as session:
            session.execute(text("SELECT 1"))
        stats = request.app.state.store.stats()
    except Exception as exc:  # noqa: BLE001 - readiness must report, not 500
        return JSONResponse(
            {"status": "not_ready", "error": str(exc)}, status_code=503
        )
    return {"status": "ready", "store": stats}
