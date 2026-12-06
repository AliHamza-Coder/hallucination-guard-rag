from __future__ import annotations

from sqlalchemy import select

from app.core.config import Settings
from app.core.errors import CompanyAIError
from app.db.models import Chunk, Document
from app.retrieval.base import SearchHit
from app.retrieval.fusion import mmr, rrf_fuse


class RagService:
    def __init__(self, session_factory, store, embedder, settings: Settings):
        self.session_factory = session_factory
        self.store = store
        self.embedder = embedder
        self.settings = settings

    def _assert_embedding_model_consistent(self) -> None:
        with self.session_factory() as session:
            models = set(
                session.scalars(
                    select(Chunk.embedding_model)
                    .join(Document, Document.id == Chunk.document_id)
                    .where(Document.status == "ready")
                    .distinct()
                ).all()
            )
        if models and models != {self.settings.embedding_model}:
            raise CompanyAIError(
                "embedding_model_mismatch",
                "Stored chunks were embedded with a different model; re-index the corpus",
                409,
            )

    def retrieve(self, question: str) -> list[SearchHit]:
        self._assert_embedding_model_consistent()
        query_vector = self.embedder.embed_one(question)
        vector_hits = self.store.search(query_vector, self.settings.retrieval_depth)
        keyword_hits = self.store.keyword_search(
            question, self.settings.retrieval_depth
        )
        fused = rrf_fuse([vector_hits, keyword_hits], k=self.settings.rrf_k)
        return mmr(
            fused[: self.settings.fused_top],
            query_vector,
            self.settings.final_top,
            self.settings.mmr_lambda,
        )
