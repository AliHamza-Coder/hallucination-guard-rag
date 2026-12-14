from __future__ import annotations

import json

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.api.deps import require_auth
from app.core.security import enforce_rate
from app.core.tenancy import tenant_bucket
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.answer_service import AnswerService

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    request: Request,
    tenant_id: str = Depends(require_auth),
) -> ChatResponse:
    enforce_rate(tenant_bucket(request.app, "chat", tenant_id), tenant_id)
    service = AnswerService(
        request.app.state,
        request.app.state.graph,
        request.app.state.conversations,
        request.app.state.settings,
    )
    return await service.answer(
        body.question, body.conversation_id, tenant_id=tenant_id
    )


@router.post("/chat/stream")
async def chat_stream(
    body: ChatRequest,
    request: Request,
    tenant_id: str = Depends(require_auth),
) -> StreamingResponse:
    """SSE progress + one final verified answer.

    Raw tokens are not streamed: the grounding gate must clear the text before
    the client is allowed to display it.
    """
    enforce_rate(tenant_bucket(request.app, "chat", tenant_id), tenant_id)
    service = AnswerService(
        request.app.state,
        request.app.state.graph,
        request.app.state.conversations,
        request.app.state.settings,
    )

    async def events():
        async for event in service.answer_events(
            body.question, body.conversation_id, tenant_id=tenant_id
        ):
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
