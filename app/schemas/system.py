from __future__ import annotations

from pydantic import BaseModel


class KnowledgeBaseStats(BaseModel):
    documents: int
    chunks: int
    ready: int
    processing: int
    failed: int
    total_bytes: int


class SettingsResponse(BaseModel):
    tenant_id: str
    data_source: str
    file_types: list[str]
    max_upload_mb: int
    embedding_backend: str
    embedding_model: str
    embedding_dim: int
    ocr_enabled: bool
    rerank_enabled: bool
    rerank_model: str
    claim_verify_enabled: bool
    multi_tenancy_enabled: bool
    worker_enabled: bool
    knowledge_base: KnowledgeBaseStats
