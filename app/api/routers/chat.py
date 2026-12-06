from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from app.api.deps import require_api_key
from app.core.security import enforce_rate
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.answer_service import AnswerService

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    request: Request,
    _: None = Depends(require_api_key),
) -> ChatResponse:
    enforce_rate(request.app.state.chat_bucket, "single-tenant")
    service = AnswerService(
        request.app.state,
        request.app.state.graph,
        request.app.state.session_factory,
        request.app.state.settings,
    )
    return await service.answer(body.question, body.conversation_id)
