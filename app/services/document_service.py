from __future__ import annotations

from pathlib import Path

from sqlalchemy import func, select

from app.core.config import Settings
from app.db.models import Chunk, Document, Job
from app.schemas.ingest import DocumentResponse, JobResponse
from app.services.tenant_service import DEFAULT_TENANT


class DocumentService:
    def __init__(self, session_factory, settings: Settings):
        self.session_factory = session_factory
        self.settings = settings

    def create_or_get(
        self,
        tmp_path: Path,
        filename: str,
        mime: str,
        sha256: str,
        size: int,
        *,
        tenant_id: str = DEFAULT_TENANT,
    ) -> tuple[Document, Job | None, bool]:
        """Persist an upload. Returns (document, job_or_none, created)."""
        with self.session_factory() as session:
            existing = session.scalar(
                select(Document).where(
                    Document.sha256 == sha256,
                    Document.tenant_id == tenant_id,
                )
            )
            if existing and existing.status != "failed":
                tmp_path.unlink(missing_ok=True)
                return existing, None, False

            tenant_dir = self.settings.uploads_dir / tenant_id
            tenant_dir.mkdir(parents=True, exist_ok=True)
            suffix = Path(filename).suffix.lower() or ".pdf"
            dest = tenant_dir / f"{sha256}{suffix}"
            if tmp_path != dest:
                tmp_path.replace(dest)

            if existing:
                existing.status = "pending"
                existing.error = None
                doc = existing
            else:
                doc = Document(
                    tenant_id=tenant_id,
                    filename=filename,
                    source_path=str(dest),
                    sha256=sha256,
                    size_bytes=size,
                    mime=mime,
                    status="pending",
                )
                session.add(doc)

            session.flush()
            job = Job(
                tenant_id=tenant_id,
                document_id=doc.id,
                type="ingest",
                status="queued",
            )
            session.add(job)
            session.commit()
            session.refresh(doc)
            session.refresh(job)
            return doc, job, True

    def get_job(self, job_id: str, *, tenant_id: str = DEFAULT_TENANT) -> Job | None:
        with self.session_factory() as session:
            return session.scalar(
                select(Job).where(Job.id == job_id, Job.tenant_id == tenant_id)
            )

    def owns(self, document_id: str, *, tenant_id: str = DEFAULT_TENANT) -> bool:
        with self.session_factory() as session:
            doc = session.get(Document, document_id)
        return bool(doc is not None and doc.tenant_id == tenant_id)

    def list_documents(
        self, *, tenant_id: str = DEFAULT_TENANT
    ) -> list[DocumentResponse]:
        with self.session_factory() as session:
            rows = session.execute(
                select(Document, func.count(Chunk.id))
                .outerjoin(Chunk, Chunk.document_id == Document.id)
                .where(Document.tenant_id == tenant_id)
                .group_by(Document.id)
                .order_by(Document.created_at.desc())
            ).all()
            return [
                DocumentResponse(
                    id=d.id,
                    filename=d.filename,
                    status=d.status,
                    size_bytes=d.size_bytes,
                    error=d.error,
                    chunk_count=count,
                )
                for d, count in rows
            ]

    def delete(self, document_id: str, *, tenant_id: str = DEFAULT_TENANT) -> bool:
        with self.session_factory() as session:
            doc = session.get(Document, document_id)
            if doc is None or doc.tenant_id != tenant_id:
                return False
            path = Path(doc.source_path)
            session.delete(doc)
            session.commit()
            path.unlink(missing_ok=True)
            return True

    def mark_failed(self, document_id: str, error: str) -> None:
        with self.session_factory() as session:
            doc = session.get(Document, document_id)
            if doc:
                doc.status = "failed"
                doc.error = error[:2000]
                session.commit()

    @staticmethod
    def job_response(job: Job) -> JobResponse:
        return JobResponse(
            id=job.id,
            document_id=job.document_id,
            status=job.status,
            attempts=job.attempts,
            error=job.error,
        )
