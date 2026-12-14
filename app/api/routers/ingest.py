from __future__ import annotations

import asyncio
import hashlib
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, Request, UploadFile
from fastapi.responses import JSONResponse, Response

from app.api.deps import require_auth
from app.core.security import enforce_rate, sanitize_filename, validate_upload
from app.core.tenancy import bump_corpus_version, tenant_bucket
from app.schemas.ingest import IngestResponse
from app.services.document_service import DocumentService

router = APIRouter()


def _service(request: Request) -> DocumentService:
    return DocumentService(request.app.state.session_factory, request.app.state.settings)


@router.post("/ingest", status_code=202)
async def ingest(
    request: Request,
    file: UploadFile = File(...),
    tenant_id: str = Depends(require_auth),
):
    settings = request.app.state.settings
    enforce_rate(tenant_bucket(request.app, "ingest", tenant_id), tenant_id)
    filename = sanitize_filename(file.filename)
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(dir=str(settings.uploads_dir), suffix=".part")
    tmp_path = Path(tmp_name)
    digest = hashlib.sha256()
    size = 0
    head = b""
    try:
        with open(fd, "wb") as fh:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                if not head:
                    head = chunk[:8]
                size += len(chunk)
                if size > settings.max_upload_mb * 1024 * 1024:
                    raise ValueError("file_too_large")
                digest.update(chunk)
                fh.write(chunk)
    except ValueError:
        tmp_path.unlink(missing_ok=True)
        from app.core.errors import CompanyAIError

        raise CompanyAIError(
            "file_too_large", f"File exceeds {settings.max_upload_mb} MB limit", 413
        ) from None
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    try:
        validate_upload(filename, file.content_type, head, size, settings)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    mime = (file.content_type or "application/pdf").split(";")[0].strip()
    doc, job, created = await asyncio.to_thread(
        _service(request).create_or_get,
        tmp_path,
        filename,
        mime,
        digest.hexdigest(),
        size,
        tenant_id=tenant_id,
    )
    if created:
        bump_corpus_version(request.app.state, tenant_id)

    body = IngestResponse(
        document_id=doc.id,
        job_id=job.id if job else None,
        deduplicated=not created,
    )
    return JSONResponse(status_code=202 if created else 200, content=body.model_dump())


@router.get("/jobs/{job_id}")
def get_job(
    job_id: str,
    request: Request,
    tenant_id: str = Depends(require_auth),
):
    from app.core.errors import NotFound

    job = _service(request).get_job(job_id, tenant_id=tenant_id)
    if job is None:
        raise NotFound("unknown_job", "Job not found")
    return DocumentService.job_response(job).model_dump()


@router.get("/documents")
def list_documents(
    request: Request,
    tenant_id: str = Depends(require_auth),
):
    return [
        d.model_dump()
        for d in _service(request).list_documents(tenant_id=tenant_id)
    ]


@router.delete("/documents/{document_id}", status_code=204)
async def delete_document(
    document_id: str,
    request: Request,
    tenant_id: str = Depends(require_auth),
):
    service = _service(request)
    # Never touch the shared index for a document owned by another tenant.
    if not await asyncio.to_thread(service.owns, document_id, tenant_id=tenant_id):
        return Response(status_code=204)
    # Remove from the index first so a failure cannot leave a deleted document
    # searchable; if this succeeds but the DB delete fails, the join in
    # load_hits already hides non-ready documents.
    await asyncio.to_thread(request.app.state.store.delete_document, document_id)
    await asyncio.to_thread(service.delete, document_id, tenant_id=tenant_id)
    bump_corpus_version(request.app.state, tenant_id)
    return Response(status_code=204)
