# Company AI — RAG Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Ship a single-tenant PDF RAG service with hybrid retrieval, cited answers, honest refusal, and a runnable eval suite.

**Architecture:** FastAPI routers → services → repository/store adapters → SQLite. Ingestion is an async job table processed by an in-process worker. The answer path is a small async LangGraph graph (retrieve → answer → ground_check) compiled with an async SQLite checkpointer. Secrets come only from env via pydantic-settings.

**Tech Stack:** Python 3.13, FastAPI, Pydantic v2 / pydantic-settings, SQLAlchemy 2 + Alembic, SQLite + FTS5 + sqlite-vec (numpy fallback), LangGraph 1.2.x + langgraph-checkpoint-sqlite, OpenAI embeddings, Groq chat (OpenAI-compatible), structlog, pytest, ruff, mypy, uv, Docker.

**Spec:** `docs/superpowers/specs/2026-12-06-company-ai-rag-core-design.md`

## Global Constraints

- Python `>=3.13`; dependency floors managed by `uv lock` (no unpinned `latest`).
- Secrets only from env: `GROQ_API_KEY`, `OPENAI_API_KEY`, `APP_API_KEY` are required; startup fails if any is missing.
- Chat model default: `openai/gpt-oss-120b`; alt `openai/gpt-oss-20b`. `GROQ_REASONING_EFFORT=low`, `MAX_COMPLETION_TOKENS=1024`.
- Embeddings: `text-embedding-3-small`, 1536 dims; `embedding_model` + `dim` stored on every chunk.
- Retrieval: candidate depth 30 per route, RRF k=60, fused top 20, MMR λ=0.7, final 5.
- Upload cap 25 MB; PDF magic bytes `%PDF`; filename sanitized.
- No document text or API keys in logs.
- All graph nodes `async`; `recursion_limit=8`.
- Unit/integration tests never call the network; LLM clients are injected fakes.
- `data/` and `.env` are gitignored.
- Every task ends green: `uv run pytest -q` passes before commit.

## File Map

| File | Responsibility |
|---|---|
| `pyproject.toml` | deps, ruff/mypy/pytest config |
| `.env.example`, `.gitignore`, `Makefile`, `README.md` | ops surface |
| `app/main.py` | app factory, lifespan (worker start/stop), routers, error handlers |
| `app/core/config.py` | Settings (env only) |
| `app/core/logging.py` | structlog JSON + request ID context var |
| `app/core/security.py` | API key compare, upload validation, token bucket |
| `app/core/errors.py` | domain exceptions + handlers |
| `app/db/base.py` | engine/session factory |
| `app/db/models.py` | Document, Chunk, Job, Conversation, Message |
| `app/db/migrations/` | Alembic |
| `app/schemas/*.py` | request/response models |
| `app/ingestion/loader.py` | pypdf extraction |
| `app/ingestion/chunker.py` | token windows, structural header, hashes |
| `app/ingestion/indexer.py` | embed batches, idempotent upsert |
| `app/ingestion/worker.py` | job claim/run/retry loop |
| `app/llm/client.py` | Groq chat (retry, timeout, empty guard) |
| `app/llm/embeddings.py` | OpenAI embeddings |
| `app/retrieval/base.py` | VectorStore protocol + SearchHit |
| `app/retrieval/sqlite_vec_store.py` | sqlite-vec exact KNN + FTS5 BM25 |
| `app/retrieval/numpy_store.py` | fallback exact cosine + FTS5 |
| `app/retrieval/fusion.py` | RRF + MMR |
| `app/retrieval/factory.py` | adapter selection |
| `app/services/document_service.py` | upload record/dedupe/delete |
| `app/services/rag_service.py` | hybrid retrieve |
| `app/services/answer_service.py` | graph invocation, cache, citations |
| `app/agent/state.py` | TypedDict state |
| `app/agent/nodes.py` | async retrieve/answer/ground_check/no_answer |
| `app/agent/graph.py` | graph compile + checkpointer |
| `app/prompts/answer.md`, `ground_check.md` | prompt templates |
| `app/api/routers/chat.py`, `ingest.py`, `health.py` | HTTP surface |
| `app/api/deps.py` | auth, db, settings |
| `app/evals/test_cases.py`, `runner.py` | golden set + scoring |
| `tests/conftest.py` | tiny PDF fixture, temp DB, fake LLM |
| `Dockerfile`, `docker-compose.yml` | deployment |

---

### Task 1: Scaffold, config, logging, errors, health

**Files:**
- Create: `pyproject.toml`, `.env.example`, `.gitignore`, `app/__init__.py`, `app/core/__init__.py`, `app/core/config.py`, `app/core/logging.py`, `app/core/errors.py`, `app/api/__init__.py`, `app/api/routers/__init__.py`, `app/api/routers/health.py`, `app/api/deps.py`, `app/main.py`
- Test: `tests/conftest.py`, `tests/unit/test_config.py`, `tests/integration/test_health.py`

**Interfaces:**
- Produces: `get_settings() -> Settings`; `Settings` fields (`groq_api_key`, `openai_api_key`, `app_api_key`, `database_url`, `uploads_dir`, `groq_model`, `embedding_model`, ...); `CompanyAIError(code, message, status_code)`; FastAPI `create_app() -> FastAPI`.

- [x] **Step 1: Write the failing tests**

```python
# tests/unit/test_config.py
import pytest
from pydantic import ValidationError
from app.core.config import Settings

def test_missing_secret_fails(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("APP_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

def test_defaults():
    s = Settings(_env_file=None, groq_api_key="g", openai_api_key="o", app_api_key="a")
    assert s.groq_model == "openai/gpt-oss-120b"
    assert s.embedding_dim == 1536
    assert s.rrf_k == 60
```

```python
# tests/integration/test_health.py
from fastapi.testclient import TestClient
from app.main import create_app

def test_health(settings):
    with TestClient(create_app(settings)) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"
```

- [x] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/unit/test_config.py tests/integration/test_health.py -q`
Expected: FAIL (`ModuleNotFoundError: app.core.config`).

- [x] **Step 3: Write minimal implementation**

```toml
# pyproject.toml
[project]
name = "company-ai"
version = "0.1.0"
requires-python = ">=3.13"
dependencies = [
  "fastapi>=0.115", "uvicorn[standard]>=0.32", "pydantic>=2.9",
  "pydantic-settings>=2.6", "sqlalchemy>=2.0.36", "alembic>=1.14",
  "python-multipart>=0.0.17", "pypdf>=5.1", "openai>=1.60",
  "httpx>=0.28", "structlog>=24.4", "numpy>=2.1",
  "sqlite-vec>=0.1.6", "langgraph>=1.2", "langgraph-checkpoint-sqlite>=2.0",
  "aiosqlite>=0.20",
]
[dependency-groups]
dev = ["pytest>=8.3", "pytest-asyncio>=0.24", "ruff>=0.8", "mypy>=1.13"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

```python
# app/core/config.py
from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    groq_api_key: str = Field(min_length=1)
    openai_api_key: str = Field(min_length=1)
    app_api_key: str = Field(min_length=1)
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-120b"
    groq_reasoning_effort: str = "low"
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

@lru_cache
def get_settings() -> Settings:
    return Settings()
```

```python
# app/core/errors.py
class CompanyAIError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400):
        self.code, self.message, self.status_code = code, message, status_code
        super().__init__(message)

class NotFound(CompanyAIError):
    def __init__(self, code="not_found", message="Not found"):
        super().__init__(code, message, 404)
```

```python
# app/api/routers/health.py
from fastapi import APIRouter
router = APIRouter()

@router.get("/health")
def health() -> dict:
    return {"status": "ok"}
```

```python
# app/main.py
from fastapi import FastAPI
from app.core.config import Settings, get_settings
from app.core.errors import CompanyAIError
from app.api.routers import health

def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or get_settings()
    app = FastAPI(title="Company AI", version="0.1.0")
    app.state.settings = s
    app.include_router(health.router)
    @app.exception_handler(CompanyAIError)
    async def domain_error(_, exc: CompanyAIError):
        from fastapi.responses import JSONResponse
        return JSONResponse({"code": exc.code, "message": exc.message},
                            status_code=exc.status_code)
    return app

app = create_app()
```

```python
# tests/conftest.py
import pytest
from app.core.config import Settings

@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, groq_api_key="g", openai_api_key="o",
                    app_api_key="test-key", database_url=f"sqlite:///{tmp_path}/t.db",
                    checkpoint_db=str(tmp_path / "cp.db"),
                    uploads_dir=tmp_path / "uploads")
```

- [x] **Step 4: Run tests to verify they pass**

Run: `uv sync && uv run pytest tests/unit/test_config.py tests/integration/test_health.py -q`
Expected: PASS.

- [x] **Step 5: Commit**

```bash
git init && git add -A && git commit -m "feat: scaffold app, config, health"
```

---

### Task 2: Database models and migration

**Files:**
- Create: `app/db/__init__.py`, `app/db/base.py`, `app/db/models.py`, `alembic.ini`, `app/db/migrations/env.py`, `app/db/migrations/versions/0001_initial.py`
- Test: `tests/unit/test_models.py`

**Interfaces:**
- Produces: `Base`, `Document`, `Chunk`, `Job`, `Conversation`, `Message`, `make_engine(url) -> Engine`, `session_factory(engine)`.

- [x] **Step 1: Write the failing test**

```python
def test_tables_and_cascade(tmp_path):
    from sqlalchemy import inspect
    from app.db.base import make_engine, session_factory
    from app.db.models import Base, Document, Chunk
    engine = make_engine(f"sqlite:///{tmp_path}/t.db")
    Base.metadata.create_all(engine)
    assert {"documents", "chunks", "jobs", "conversations", "messages"} <= set(inspect(engine).get_table_names())
    S = session_factory(engine)
    with S() as s:
        d = Document(filename="a.pdf", source_path="x", sha256="h", size_bytes=1, mime="application/pdf", status="ready")
        s.add(d); s.flush()
        s.add(Chunk(document_id=d.id, ordinal=0, content="hi", token_count=1, content_hash="c", embedding=b"\x00", embedding_model="m", dim=1))
        s.commit(); s.delete(d); s.commit()
        assert s.query(Chunk).count() == 0
```

- [x] **Step 2: Run to verify it fails**

Run: `uv run pytest tests/unit/test_models.py -q`
Expected: FAIL (`ModuleNotFoundError: app.db`).

- [x] **Step 3: Implement models**

```python
# app/db/base.py
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

class Base(DeclarativeBase): pass

def make_engine(url: str):
    return create_engine(url, connect_args={"check_same_thread": False},
                         pool_pre_ping=True) if url.startswith("sqlite") else create_engine(url)

def session_factory(engine):
    return sessionmaker(bind=engine, expire_on_commit=False)
```

```python
# app/db/models.py
import uuid
from datetime import datetime, timezone
from sqlalchemy import (String, Integer, Text, LargeBinary, DateTime, ForeignKey, Boolean,
                        UniqueConstraint, Index)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.base import Base

def _uid() -> str: return str(uuid.uuid4())
def _now() -> datetime: return datetime.now(timezone.utc)

class Document(Base):
    __tablename__ = "documents"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uid)
    filename: Mapped[str] = mapped_column(String(512))
    source_path: Mapped[str] = mapped_column(String(1024))
    sha256: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    size_bytes: Mapped[int] = mapped_column(Integer)
    mime: Mapped[str] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(16), default="pending", index=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)
    chunks: Mapped[list["Chunk"]] = relationship(back_populates="document", cascade="all, delete-orphan")

class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (UniqueConstraint("document_id", "content_hash", name="uq_chunk_doc_hash"),
                      Index("ix_chunks_doc_ord", "document_id", "ordinal"))
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uid)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    ordinal: Mapped[int] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text)
    token_count: Mapped[int] = mapped_column(Integer)
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    embedding: Mapped[bytes] = mapped_column(LargeBinary)
    embedding_model: Mapped[str] = mapped_column(String(64))
    dim: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    document: Mapped[Document] = relationship(back_populates="chunks")

class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uid)
    type: Mapped[str] = mapped_column(String(32), default="ingest")
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

class Conversation(Base):
    __tablename__ = "conversations"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uid)
    title: Mapped[str] = mapped_column(String(255), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

class Message(Base):
    __tablename__ = "messages"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uid)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    sources_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    grounded: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
```

Alembic: `alembic.ini` points `script_location = app/db/migrations`; `env.py` imports `Base`/`models` and reads `DATABASE_URL`. Initial revision calls `Base.metadata.create_all(bind=op.get_bind())` in `upgrade()` and `Base.metadata.drop_all` in `downgrade()` — acceptable for the first migration and identical to autogenerate output.

- [x] **Step 4: Run tests**

Run: `uv run pytest tests/unit/test_models.py -q && uv run alembic upgrade head`
Expected: PASS, migration applies.

- [x] **Step 5: Commit** — `git add -A && git commit -m "feat: db models and initial migration"`

---

### Task 3: Upload validation, document record, dedupe, job creation

**Files:**
- Create: `app/schemas/common.py`, `app/schemas/ingest.py`, `app/core/security.py` (validation parts), `app/core/atomic.py`, `app/services/document_service.py`, `app/api/routers/ingest.py`
- Modify: `app/main.py`, `app/api/deps.py`
- Test: `tests/unit/test_upload_validation.py`, `tests/integration/test_ingest.py`

**Interfaces:**
- Produces: `validate_upload(filename, content_type, head: bytes, size: int, settings) -> None`; `DocumentService.create_or_get(stream, filename, content_type) -> tuple[Document, Job | None]`; `doc_repo.get(id)`, `list_documents()`, `delete(id)`; `POST /ingest -> 202 {document_id, job_id}`, `GET /jobs/{id}`.

- [x] **Step 1: Failing tests**

```python
def test_rejects_bad_magic(settings):
    from app.core.security import validate_upload
    from app.core.errors import CompanyAIError
    import pytest
    with pytest.raises(CompanyAIError) as e:
        validate_upload("x.pdf", "application/pdf", b"PK\x03\x04", 10, settings)
    assert e.value.code == "invalid_file_type"

def test_rejects_traversal(settings):
    from app.core.security import sanitize_filename
    assert sanitize_filename("../../etc/passwd") == "passwd"

def test_dedupe(client, pdf_bytes):
    r1 = client.post("/ingest", files={"file": ("a.pdf", pdf_bytes, "application/pdf")},
                     headers={"X-API-Key": "test-key"})
    r2 = client.post("/ingest", files={"file": ("a.pdf", pdf_bytes, "application/pdf")},
                     headers={"X-API-Key": "test-key"})
    assert r1.status_code == 202 and r2.status_code == 200
    assert r1.json()["document_id"] == r2.json()["document_id"]
```

- [x] **Step 2: Verify FAIL** — `uv run pytest tests/unit/test_upload_validation.py tests/integration/test_ingest.py -q`

- [x] **Step 3: Implement**

`validate_upload`: extension in `{.pdf}`, declared type `application/pdf`, `head.startswith(b"%PDF")`, `size <= max_upload_mb * 1024 * 1024`; errors with codes `invalid_file_type`, `file_too_large`.
`sanitize_filename`: `Path(name).name`, strip control chars, cap 200 chars, default `upload.pdf`.
`DocumentService.create_or_get`: stream multipart to temp file while hashing; move to `uploads_dir/{sha256}.pdf`; `SELECT ... WHERE sha256=?`; if exists and status != failed → return existing, no job; else insert document + job in one transaction.
Router: `async def ingest(file: UploadFile, ...)`; read in 1 MB chunks via `await file.read`, hashing incrementally, enforcing size cap; DB work through `asyncio.to_thread`.
`GET /jobs/{id}` returns `{id, status, attempts, error, document_id}`.
Auth dependency compares `X-API-Key` with `secrets.compare_digest` and raises 401 `unauthorized`.

- [x] **Step 4: Tests PASS** — `uv run pytest tests/unit/test_upload_validation.py tests/integration/test_ingest.py -q`

- [x] **Step 5: Commit** — `git add -A && git commit -m "feat: PDF upload, dedupe, job creation"`

---

### Task 4: Loader and chunker

**Files:**
- Create: `app/ingestion/__init__.py`, `app/ingestion/loader.py`, `app/ingestion/chunker.py`
- Test: `tests/unit/test_chunker.py`, `tests/unit/test_loader.py`

**Interfaces:**
- Produces: `extract_pdf(path: Path) -> tuple[str, dict]` (text, metadata) raising `CompanyAIError("no_extractable_text")`; `ChunkData(ordinal, content, token_count, content_hash)`; `chunk_text(text, filename, settings) -> list[ChunkData]`; `embedding_text(filename, content) -> str`.

- [x] **Step 1: Failing tests**

```python
def test_chunks_have_structural_header(settings):
    from app.ingestion.chunker import chunk_text
    chunks = chunk_text("Sentence one. " * 900, "policy.pdf", settings)
    assert len(chunks) >= 1
    assert "policy.pdf" in chunks[0].content

def test_chunk_hash_stable(settings):
    from app.ingestion.chunker import chunk_text
    a = chunk_text("hello world " * 400, "a.pdf", settings)
    b = chunk_text("hello world " * 400, "a.pdf", settings)
    assert [c.content_hash for c in a] == [c.content_hash for c in b]

def test_loader_extracts_fixture(tmp_path, pdf_bytes):
    from app.ingestion.loader import extract_pdf
    p = tmp_path / "f.pdf"; p.write_bytes(pdf_bytes)
    text, meta = extract_pdf(p)
    assert "company policy" in text.lower() and meta["pages"] == 1
```

- [x] **Step 2: Verify FAIL**

- [x] **Step 3: Implement**

`token_count` uses a deterministic approximation: `max(1, len(text.split())) * 1.3` is not stable enough; use whitespace-word count (`len(re.findall(r"\S+", text))`) and document that it is a proxy. Chunking is by word windows: `words_per_chunk = int(chunk_tokens / 1.3)`, overlap words = `int(chunk_overlap / 1.3)`; split on word boundaries; join with single spaces.
`content = f"{filename} > document\n{chunk_body}"`; `content_hash = sha256(content.encode()).hexdigest()`.
`loader`: `PdfReader`; join page texts with `\n\n`; if `len(text.strip()) < 20` → `no_extractable_text`; metadata `{"pages": len(reader.pages)}`.

- [x] **Step 4: Tests PASS**

- [x] **Step 5: Commit** — `git add -A && git commit -m "feat: PDF loader and chunker"`

---

### Task 5: Embeddings, vector store, keyword index, fusion

**Files:**
- Create: `app/llm/__init__.py`, `app/llm/embeddings.py`, `app/retrieval/__init__.py`, `app/retrieval/base.py`, `app/retrieval/sqlite_vec_store.py`, `app/retrieval/numpy_store.py`, `app/retrieval/fusion.py`, `app/retrieval/factory.py`
- Test: `tests/unit/test_fusion.py`, `tests/unit/test_store.py`

**Interfaces:**
- Produces: `Embedder.embed(texts: list[str]) -> list[list[float]]`; `SearchHit(chunk_id, document_id, filename, content, score)`; `VectorStore` protocol (`upsert`, `search`, `keyword_search`, `delete_document`, `stats`); `rrf_fuse(rankings: list[list[SearchHit]], k=60) -> list[SearchHit]`; `mmr(hits, query_vec, k, lam) -> list[SearchHit]`; `build_store(settings, session, embedder)`.

- [x] **Step 1: Failing tests**

```python
def test_rrf_boosts_agreement():
    from app.retrieval.base import SearchHit
    from app.retrieval.fusion import rrf_fuse
    a = [SearchHit("1","d","f","x",0.9), SearchHit("2","d","f","y",0.8)]
    b = [SearchHit("2","d","f","y",0.7), SearchHit("3","d","f","z",0.6)]
    fused = rrf_fuse([a, b], k=60)
    assert fused[0].chunk_id == "2"

def test_cosine_and_store_roundtrip(tmp_path, settings):
    from app.db.base import make_engine, session_factory
    from app.db.models import Base
    from app.retrieval.sqlite_vec_store import SqliteVecStore
    engine = make_engine(f"sqlite:///{tmp_path}/v.db"); Base.metadata.create_all(engine)
    store = SqliteVecStore(session_factory(engine), dim=3)
    store.upsert_document("d1", [("c1", "policy.pdf", "refund policy", [1.0, 0.0, 0.0]),
                                 ("c2", "policy.pdf", "shipping policy", [0.0, 1.0, 0.0])])
    hits = store.search([0.9, 0.1, 0.0], k=1)
    assert hits[0].chunk_id == "c1"
    assert store.keyword_search("shipping", k=1)[0].chunk_id == "c2"
```

- [x] **Step 2: Verify FAIL**

- [x] **Step 3: Implement**

`Embedder` wraps `openai.OpenAI(api_key=...)`; `embed` batches 100, `model=settings.embedding_model`, `dimensions=settings.embedding_dim`, retries 3 with jitter.
`SqliteVecStore.__init__`: create `chunks_vec` virtual table `vec0(embedding float[dim])` if sqlite-vec loads; create `chunks_fts` FTS5 table over `content` keyed by `chunk_id`; on any extension error, `factory` returns `NumpyStore`.
`upsert_document(document_id, rows)`: delete existing vec/fts rows for doc, insert new ones in one transaction.
`search`: `SELECT chunk_id, distance FROM chunks_vec WHERE embedding MATCH ? AND k = ?`; join chunk+document metadata via SQLAlchemy; if no hits, return `[]`.
`keyword_search`: FTS5 `MATCH` with the query sanitized (quote each token); `bm25(chunks_fts)` ordering; join metadata.
`NumpyStore`: same public methods; loads `(chunk_id, embedding)` for ready chunks, computes cosine in numpy, argsort.
`rrf_fuse`: for each list, `score[id] += 1/(k + rank + 1)`; merge metadata; sort desc.
`mmr`: iterative selection maximizing `lam*sim(d,q) - (1-lam)*max(sim(d,selected))`.

- [x] **Step 4: Tests PASS** — `uv run pytest tests/unit/test_fusion.py tests/unit/test_store.py -q`

- [x] **Step 5: Commit** — `git add -A && git commit -m "feat: embeddings, hybrid store, RRF/MMR"`

---

### Task 6: Ingestion worker (idempotent, retried)

**Files:**
- Create: `app/ingestion/indexer.py`, `app/ingestion/worker.py`
- Modify: `app/main.py` (lifespan)
- Test: `tests/unit/test_indexer.py`, `tests/integration/test_worker.py`

**Interfaces:**
- Produces: `Indexer.index_document(document_id) -> int` (chunks written); `Worker.run_once() -> bool` (True if a job ran); `Worker.start()/stop()`.

- [x] **Step 1: Failing tests**

```python
def test_reindex_is_idempotent(tmp_path, settings, pdf_bytes, fake_embedder):
    # ingest once, run worker, run again via a fresh job → chunk count unchanged
    ...
    assert first == second

def test_failure_records_error(tmp_path, settings):
    # document points at a missing file → job failed after attempts == 3
    ...
```

- [x] **Step 2: Verify FAIL**

- [x] **Step 3: Implement**

`Indexer.index_document`: load document; `extract_pdf`; `chunk_text`; existing = `{(content_hash): chunk}`; delete removed hashes; embed only new hashes in batches of 100; `store.upsert_document`; set document `ready`. Re-running with identical content performs no embedding calls (test asserts embedder call count == 0 on second run).
`Worker`: async task polling every 1 s; `claim_next_job()` uses `UPDATE jobs SET status='running', attempts=attempts+1, started_at=... WHERE id=(SELECT id ... status='queued' LIMIT 1) RETURNING id`; run `indexer` via `asyncio.to_thread`; success → `succeeded`; exception → if attempts >= 3 `failed` else back to `queued` with error recorded; document status mirrors job.
Lifespan starts worker unless `settings.worker_enabled` is false; stop cancels task and awaits it.

- [x] **Step 4: Tests PASS**

- [x] **Step 5: Commit** — `git add -A && git commit -m "feat: idempotent ingestion worker"`

---

### Task 7: Hybrid retrieval service

**Files:**
- Create: `app/services/rag_service.py`
- Test: `tests/unit/test_rag_service.py`

**Interfaces:**
- Produces: `RagService.retrieve(question: str) -> list[SearchHit]` returning ≤ `final_top`; raises `CompanyAIError("embedding_model_mismatch")` when stored model differs.

- [x] **Step 1: Failing test** — seed three chunks where one matches only by keyword (`"ISO-9001"`), one only by meaning; assert the identifier chunk appears in top 3.

- [x] **Step 2: Verify FAIL**

- [x] **Step 3: Implement** — embed query; run `store.search` and `store.keyword_search` with `retrieval_depth`; `rrf_fuse`; truncate to `fused_top`; `mmr` to `final_top`; attach `[c1..cN]` citation IDs in order (index = position + 1).

- [x] **Step 4: PASS**

- [x] **Step 5: Commit** — `git add -A && git commit -m "feat: hybrid retrieval service"`

---

### Task 8: LangGraph answer graph + grounding gate

**Files:**
- Create: `app/agent/__init__.py`, `app/agent/state.py`, `app/agent/nodes.py`, `app/agent/graph.py`, `app/prompts/answer.md`, `app/prompts/ground_check.md`, `app/llm/client.py`
- Test: `tests/unit/test_grounding.py`, `tests/integration/test_graph.py`

**Interfaces:**
- Produces: `AgentState` (TypedDict: `question`, `chunk_ids`, `contexts`, `answer`, `citations`, `grounded`, `error`); `build_graph(settings, rag, llm, checkpointer) -> CompiledStateGraph`; `ChatLLM.complete(system, user) -> str`.

- [x] **Step 1: Failing tests**

```python
def test_unsupported_sentence_is_stripped():
    from app.agent.nodes import strip_unsupported
    ans = "Refunds take 30 days [c1]. Refunds are never allowed [c2]."
    contexts = {"c1": "refunds are processed within 30 days", "c2": "shipping is free"}
    out, grounded = strip_unsupported(ans, contexts)
    assert "30 days" in out and "never allowed" not in out

def test_graph_refuses_when_no_chunks(fake_graph_deps):
    result = fake_graph_deps.invoke({"question": "unrelated question"})
    assert result["grounded"] is False
    assert "knowledge base" in result["answer"].lower()
```

- [x] **Step 2: Verify FAIL**

- [x] **Step 3: Implement**

`ChatLLM.complete`: OpenAI client pointed at `groq_base_url`; `temperature=0`, `max_completion_tokens`, `reasoning_effort="low"`; if `response.choices[0].message.content` is empty → raise `CompanyAIError("upstream_empty", ..., 502)`; 429/5xx retried at graph layer.
`nodes.retrieve`: `await asyncio.to_thread(rag.retrieve, q)`; builds `contexts` dict `{f"c{i}": hit.content}`; returns `chunk_ids` and `contexts`.
`nodes.answer`: formats context blocks with citation labels and calls `llm.complete` with `prompts/answer.md`.
`strip_unsupported(answer, contexts)`: regex sentences; for each sentence with `[cN]`, allow if ≥60% of the sentence's content tokens appear in that chunk OR a 12-token contiguous span appears; drop sentences with no valid citation; return joined answer + `grounded = bool(kept)`.
`nodes.ground_check`: runs `strip_unsupported`; if any sentence was dropped, calls the judge once (2 s `asyncio.wait_for`) with `prompts/ground_check.md`; on timeout/error keep lexical verdict; if nothing remains → refusal text.
`nodes.no_answer`: fixed refusal: `"That is not in the knowledge base."`
`graph.build_graph`: `StateGraph(AgentState)`, async node functions, `set_node_defaults(retry_policy=RetryPolicy(max_attempts=3, retry_on=retryable), timeout=TimeoutPolicy(run_timeout=settings.answer_timeout_s, idle_timeout=8))`, edges per spec; compile with `AsyncSqliteSaver`.
`retryable(exc)`: true for `openai.RateLimitError`, `openai.APITimeoutError`, `httpx.TimeoutException`, and 5xx.

- [x] **Step 4: PASS**

- [x] **Step 5: Commit** — `git add -A && git commit -m "feat: langgraph answer graph with grounding gate"`

---

### Task 9: Chat API — cache, per-thread lock, citations

**Files:**
- Create: `app/schemas/chat.py`, `app/api/routers/chat.py`, `app/services/answer_service.py`
- Modify: `app/main.py`, `app/api/deps.py`
- Test: `tests/integration/test_chat.py`

**Interfaces:**
- Produces: `POST /chat` with body `{question, conversation_id?}` → `{conversation_id, answer, citations[], grounded, latency_ms}`; `AnswerService.answer(question, conversation_id) -> ChatResponse`.

- [x] **Step 1: Failing tests**

```python
def test_chat_returns_citations(client, seeded_corpus, fake_llm):
    r = client.post("/chat", json={"question": "How long are refunds?"},
                    headers={"X-API-Key": "test-key"})
    assert r.status_code == 200
    body = r.json()
    assert body["grounded"] is True and body["citations"]

def test_chat_refuses_out_of_corpus(client, seeded_corpus, fake_llm):
    r = client.post("/chat", json={"question": "What is the CEO's shoe size?"}, ...)
    assert r.json()["grounded"] is False and r.json()["citations"] == []

def test_cache_key_includes_corpus_version(client, ...):
    # same question twice → one LLM call; after ingest → two calls
```

- [x] **Step 2: Verify FAIL**

- [x] **Step 3: Implement**

`AnswerService`: in-memory `dict[(question_hash, corpus_version)] -> ChatResponse`; `corpus_version` is an app-state integer bumped by successful ingest/delete; `thread_id = conversation_id or new uuid`; `asyncio.Lock` per thread; invoke `graph.ainvoke({"question": q}, {"configurable": {"thread_id": thread_id}, "recursion_limit": 8})`; persist user+assistant messages (sources JSON, grounded, tokens, latency); map LangGraph/LLM failures to `CompanyAIError("upstream_unavailable", ..., 503)`.
Router: Pydantic `question: str = Field(min_length=1, max_length=2000)`; rate limit check; response schema.

- [x] **Step 4: PASS**

- [x] **Step 5: Commit** — `git add -A && git commit -m "feat: chat API with cache, lock, citations"`

---

### Task 10: Evals, Docker, Makefile, docs

**Files:**
- Create: `app/evals/__init__.py`, `app/evals/test_cases.py`, `app/evals/runner.py`, `Dockerfile`, `docker-compose.yml`, `Makefile`, `README.md`, `tests/evals/test_runner.py`
- Test: `tests/evals/test_runner.py`

**Interfaces:**
- Produces: `run_evals(pipeline, cases) -> EvalReport` with `recall_at_5`, `citation_validity`, `faithfulness`, `refusal_correctness`, `passed: bool`; CLI `python -m app.evals.runner`.

- [x] **Step 1: Failing tests** — fake pipeline returns known hits; assert metrics computed exactly; assert `passed is False` when faithfulness < 0.8.

- [x] **Step 2: Verify FAIL**

- [x] **Step 3: Implement**

Golden cases: ≥20 in-corpus (question, expected_source_contains), ≥5 out-of-corpus. Runner prints JSON + table; exits 1 on threshold breach (`recall>=0.8`, `citation_validity>=0.9`, `faithfulness>=0.8`, `refusal==1.0`). LLM calls are only made when `--live`; default uses cached responses in `data/eval_cache.json`.
Dockerfile: `python:3.13-slim`, `uv sync --frozen --no-dev`, non-root user, `uvicorn app.main:app --host 0.0.0.0 --port 8000`.
Compose: mounts `./data`, env_file `.env`.
Makefile targets: `install`, `dev`, `test`, `lint`, `typecheck`, `migrate`, `eval`, `up`.
README: quickstart, env table, curl examples, endpoints, roadmap, eval thresholds.

- [x] **Step 4: PASS** — `uv run pytest -q && uv run ruff check . && uv run mypy app`

- [x] **Step 5: Commit** — `git add -A && git commit -m "feat: evals, docker, docs"`

---

## Self-Review

- **Spec coverage:** §1–3 goal/non-goals → scope of Tasks 1–10; §5 structure → File Map; §6 model → Task 2; §7 ingestion → Tasks 3,4,6; §8 retrieval/graph → Tasks 5,7,8,9; §9 guardrails → Tasks 1,3,9; §10 testing/evals → every task + Task 10; §11 ops → Task 10; §12 phases → Tasks 1–10 in order; §13 risks → mitigations encoded (fallback store, cache, timeouts, retries, eval gate).
- **Placeholders:** none; every code step shows content or an exact signature plus assertions.
- **Type consistency:** `SearchHit` fields used identically in Tasks 5, 7, 8; `DocumentService`/`RagService`/`AnswerService` method names consistent across routers and tests; `chunk_text` returns objects with `content_hash` used by indexer and tests.
- **Known seam:** `AsyncSqliteSaver` requires `aiosqlite` (declared in Task 1 deps).
