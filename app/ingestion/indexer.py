from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sqlalchemy import select

from app.core.config import Settings
from app.core.errors import CompanyAIError
from app.core.filetypes import file_type_from_name
from app.db.models import Chunk, Document
from app.ingestion.chunker import chunk_text
from app.ingestion.extractors import extract_document
from app.retrieval.base import VectorRow


@dataclass
class IndexResult:
    chunks: int
    embedded: int
    tenant_id: str = "default"


class Indexer:
    def __init__(self, session_factory, store, embedder, settings: Settings):
        self.session_factory = session_factory
        self.store = store
        self.embedder = embedder
        self.settings = settings

    def index_document(self, document_id: str) -> IndexResult:
        with self.session_factory() as session:
            doc = session.get(Document, document_id)
            if doc is None:
                raise CompanyAIError("unknown_document", "Document not found", 404)

            doc.status = "processing"
            tenant_id = doc.tenant_id
            session.commit()

            text, _meta = extract_document(
                Path(doc.source_path),
                file_type_from_name(doc.filename)
                or Path(doc.source_path).suffix.lstrip(".").lower(),
                ocr_enabled=self.settings.ocr_enabled,
                ocr_dpi=self.settings.ocr_dpi,
            )
            chunks = chunk_text(text, doc.filename, self.settings)

            rows = list(
                session.scalars(
                    select(Chunk).where(Chunk.document_id == document_id)
                ).all()
            )
            reusable = {
                c.content_hash: c
                for c in rows
                if c.embedding_model == self.settings.embedding_model
                and c.dim == self.settings.embedding_dim
            }
            for row in rows:
                if row.content_hash not in reusable:
                    session.delete(row)

            new = [c for c in chunks if c.content_hash not in reusable]
            embeddings = (
                self.embedder.embed([c.content for c in new]) if new else []
            )

            created: list[tuple[Chunk, str, list[float]]] = []
            for chunk_data, vector in zip(new, embeddings, strict=False):
                chunk = Chunk(
                    tenant_id=tenant_id,
                    document_id=document_id,
                    ordinal=chunk_data.ordinal,
                    content=chunk_data.content,
                    token_count=chunk_data.token_count,
                    content_hash=chunk_data.content_hash,
                    embedding=np.asarray(vector, dtype=np.float32).tobytes(),
                    embedding_model=self.settings.embedding_model,
                    dim=self.settings.embedding_dim,
                )
                session.add(chunk)
                created.append((chunk, chunk_data.content, vector))

            session.flush()
            desired_ids = [c.id for c in reusable.values()] + [
                c.id for c, _, _ in created
            ]
            additions = [VectorRow(c.id, content, vec) for c, content, vec in created]
            session.commit()

        # Index first, then flip status: a failed index leaves the doc retryable.
        self.store.sync_document(document_id, desired_ids, additions)

        with self.session_factory() as session:
            doc = session.get(Document, document_id)
            if doc:
                doc.status = "ready"
                doc.error = None
                session.commit()

        return IndexResult(
            chunks=len(desired_ids),
            embedded=len(created),
            tenant_id=tenant_id,
        )
