from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import Response

from app.api.deps import require_auth
from app.core.errors import NotFound
from app.schemas.conversation import (
    CapabilitiesResponse,
    ConversationDetail,
    ConversationSummary,
    RenameRequest,
)
from app.services.conversation_service import ConversationService

router = APIRouter()


def _service(request: Request) -> ConversationService:
    return request.app.state.conversations


@router.get("/capabilities", response_model=CapabilitiesResponse)
def capabilities(
    request: Request,
    tenant_id: str = Depends(require_auth),
) -> CapabilitiesResponse:
    settings = request.app.state.settings
    return CapabilitiesResponse(
        file_types=list(settings.file_types),
        max_upload_mb=settings.max_upload_mb,
    )


@router.get("/conversations", response_model=list[ConversationSummary])
def list_conversations(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    tenant_id: str = Depends(require_auth),
) -> list[ConversationSummary]:
    return _service(request).list(limit=limit, offset=offset, tenant_id=tenant_id)


@router.get(
    "/conversations/{conversation_id}/messages",
    response_model=ConversationDetail,
)
def get_conversation(
    conversation_id: str,
    request: Request,
    limit: int = Query(default=200, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    tenant_id: str = Depends(require_auth),
) -> ConversationDetail:
    detail = _service(request).get(
        conversation_id, limit=limit, offset=offset, tenant_id=tenant_id
    )
    if detail is None:
        raise NotFound("unknown_conversation", "Conversation not found")
    return detail


@router.patch(
    "/conversations/{conversation_id}",
    response_model=ConversationSummary,
)
def rename_conversation(
    conversation_id: str,
    body: RenameRequest,
    request: Request,
    tenant_id: str = Depends(require_auth),
) -> ConversationSummary:
    service = _service(request)
    if not service.rename(conversation_id, body.title, tenant_id=tenant_id):
        raise NotFound("unknown_conversation", "Conversation not found")
    detail = service.get(conversation_id, limit=1, tenant_id=tenant_id)
    if detail is None:  # pragma: no cover - deleted between calls
        raise NotFound("unknown_conversation", "Conversation not found")
    return detail.conversation


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(
    conversation_id: str,
    request: Request,
    tenant_id: str = Depends(require_auth),
) -> Response:
    if not _service(request).delete(conversation_id, tenant_id=tenant_id):
        raise NotFound("unknown_conversation", "Conversation not found")
    return Response(status_code=204)
