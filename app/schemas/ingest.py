from __future__ import annotations

from pydantic import BaseModel


class IngestResponse(BaseModel):
    document_id: str
    job_id: str | None = None
    deduplicated: bool = False


class JobResponse(BaseModel):
    id: str
    document_id: str
    status: str
    attempts: int
    error: str | None = None


class DocumentResponse(BaseModel):
    id: str
    filename: str
    status: str
    size_bytes: int
    error: str | None = None
    chunk_count: int = 0
