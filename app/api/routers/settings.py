from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from app.api.deps import require_auth
from app.schemas.system import KnowledgeBaseStats, SettingsResponse
from app.services.document_service import DocumentService

router = APIRouter()


@router.get("/settings", response_model=SettingsResponse)
def read_settings(
    request: Request,
    tenant_id: str = Depends(require_auth),
) -> SettingsResponse:
    """Read-only runtime and knowledge-base settings for the current tenant.

    Secrets are deliberately omitted: this is safe to render in the UI.
    """
    settings = request.app.state.settings
    documents = DocumentService(
        request.app.state.session_factory, settings
    ).list_documents(tenant_id=tenant_id)

    stats = KnowledgeBaseStats(
        documents=len(documents),
        chunks=sum(document.chunk_count for document in documents),
        ready=sum(1 for document in documents if document.status == "ready"),
        processing=sum(
            1
            for document in documents
            if document.status in {"pending", "processing"}
        ),
        failed=sum(1 for document in documents if document.status == "failed"),
        total_bytes=sum(document.size_bytes for document in documents),
    )
    return SettingsResponse(
        tenant_id=tenant_id,
        data_source="Local uploads",
        file_types=list(settings.file_types),
        max_upload_mb=settings.max_upload_mb,
        embedding_backend=settings.embedding_backend,
        embedding_model=settings.embedding_model,
        embedding_dim=settings.embedding_dim,
        ocr_enabled=settings.ocr_enabled,
        rerank_enabled=settings.rerank_enabled,
        rerank_model=settings.rerank_model,
        claim_verify_enabled=settings.claim_verify_enabled,
        multi_tenancy_enabled=settings.multi_tenancy_enabled,
        worker_enabled=settings.worker_enabled,
        knowledge_base=stats,
    )
