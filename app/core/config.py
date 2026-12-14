from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from hmac import new as hmac_new
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.filetypes import SUPPORTED_FILE_TYPES


class Settings(BaseSettings):
    """All configuration comes from the environment (or .env). Secrets have no defaults."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = Field(min_length=1)
    openai_api_key: str = ""
    app_api_key: str = Field(min_length=1)

    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-120b"
    groq_reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] = "low"
    max_completion_tokens: int = 1024

    # local = fastembed on CPU (free, no provider key); openai = hosted embeddings
    embedding_backend: Literal["local", "openai"] = "local"
    embedding_model: str = ""
    embedding_dim: int = 0
    embedding_cache_dir: Path = Path("data/models")

    database_url: str = "sqlite:///./data/app.db"
    checkpoint_db: str = "data/checkpoints.db"
    uploads_dir: Path = Path("data/uploads")
    max_upload_mb: int = 25
    enabled_file_types: str = "pdf,docx,txt,md"

    chunk_tokens: int = 800
    chunk_overlap: int = 120

    retrieval_depth: int = 30
    rrf_k: int = 60
    fused_top: int = 20
    final_top: int = 5
    mmr_lambda: float = 0.7
    rerank_enabled: bool = False
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_cache_dir: Path = Path("data/models")

    # Optional second verification layer: claim extraction + LLM entailment.
    claim_verify_enabled: bool = False
    claim_verify_timeout_s: float = 8.0
    claim_verify_max_claims: int = 8

    # Optional OCR for scanned PDFs (requires the `ocr` extra and tesseract).
    ocr_enabled: bool = False
    ocr_dpi: int = 200

    history_turns: int = 6
    history_token_budget: int = 2000
    rewrite_enabled: bool = True
    rewrite_timeout_s: float = 5.0

    chat_rate_per_min: int = 10
    ingest_rate_per_min: int = 5
    login_rate_per_min: int = 5
    answer_timeout_s: float = 20.0

    worker_enabled: bool = True
    worker_poll_s: float = 1.0

    ui_session_secret: str = ""
    ui_session_max_age_s: int = 7 * 24 * 3600
    ui_cookie_secure: bool = False

    # When true, tenant API keys scope documents, retrieval, conversations,
    # caches, and rate limits. APP_API_KEY still maps to the "default" tenant.
    multi_tenancy_enabled: bool = False

    @model_validator(mode="after")
    def _validate_file_types(self) -> Settings:
        enabled = self.file_types
        if not enabled:
            raise ValueError("ENABLED_FILE_TYPES must not be empty")
        unknown = sorted(set(enabled) - set(SUPPORTED_FILE_TYPES))
        if unknown:
            raise ValueError(
                f"Unsupported file types: {', '.join(unknown)}. "
                f"Supported: {', '.join(SUPPORTED_FILE_TYPES)}"
            )
        return self

    @model_validator(mode="after")
    def _validate_embeddings(self) -> Settings:
        if self.embedding_backend == "openai" and not self.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is required when EMBEDDING_BACKEND=openai; "
                "use EMBEDDING_BACKEND=local for a free local model"
            )
        if not self.embedding_model:
            self.embedding_model = (
                "text-embedding-3-small"
                if self.embedding_backend == "openai"
                else "BAAI/bge-small-en-v1.5"
            )
        if not self.embedding_dim:
            self.embedding_dim = 1536 if self.embedding_backend == "openai" else 384
        if self.embedding_dim <= 0:
            raise ValueError("EMBEDDING_DIM must be positive")
        return self

    @property
    def file_types(self) -> tuple[str, ...]:
        parts = (part.strip().lower() for part in self.enabled_file_types.split(","))
        seen: list[str] = []
        for part in parts:
            if part and part not in seen:
                seen.append(part)
        return tuple(seen)

    @property
    def session_secret(self) -> str:
        if self.ui_session_secret:
            return self.ui_session_secret
        return hmac_new(
            self.app_api_key.encode(),
            b"company-ai-ui-session-v1",
            sha256,
        ).hexdigest()


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # values come from env/.env
