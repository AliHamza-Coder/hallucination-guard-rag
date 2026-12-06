from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration comes from the environment (or .env). Secrets have no defaults."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = Field(min_length=1)
    openai_api_key: str = Field(min_length=1)
    app_api_key: str = Field(min_length=1)

    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-120b"
    groq_reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] = "low"
    max_completion_tokens: int = 1024

    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    database_url: str = "sqlite:///./data/app.db"
    checkpoint_db: str = "data/checkpoints.db"
    uploads_dir: Path = Path("data/uploads")
    max_upload_mb: int = 25

    chunk_tokens: int = 800
    chunk_overlap: int = 120

    retrieval_depth: int = 30
    rrf_k: int = 60
    fused_top: int = 20
    final_top: int = 5
    mmr_lambda: float = 0.7
    rerank_enabled: bool = False

    chat_rate_per_min: int = 10
    ingest_rate_per_min: int = 5
    answer_timeout_s: float = 20.0

    worker_enabled: bool = True
    worker_poll_s: float = 1.0


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # values come from env/.env
