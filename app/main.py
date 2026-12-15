from __future__ import annotations

from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.agent.graph import build_graph
from app.api.routers import chat, conversations, health, ingest
from app.api.routers import settings as settings_router
from app.api.routers import ui as ui_router
from app.core.config import Settings, get_settings
from app.core.errors import CompanyAIError
from app.core.logging import configure_logging
from app.core.security import TokenBucket
from app.core.tenancy import bump_corpus_version
from app.db.base import make_engine, session_factory, sqlite_path_from_url
from app.db.models import Base
from app.ingestion.indexer import Indexer
from app.ingestion.worker import Worker
from app.llm.client import ChatLLM
from app.llm.embeddings import Embedder, build_embedder
from app.retrieval.factory import build_store
from app.retrieval.reranker import build_reranker
from app.services.conversation_service import ConversationService
from app.services.rag_service import RagService


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    llm: ChatLLM | None = None,
) -> FastAPI:
    s = settings or get_settings()
    configure_logging()

    db_path = sqlite_path_from_url(s.database_url)
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    engine = make_engine(s.database_url)
    Base.metadata.create_all(engine)
    s.uploads_dir.mkdir(parents=True, exist_ok=True)
    Path(s.checkpoint_db).parent.mkdir(parents=True, exist_ok=True)

    store = build_store(db_path, s.embedding_dim)
    session_f = session_factory(engine)

    active_embedder = embedder or build_embedder(s)
    active_llm = llm or ChatLLM(s)
    reranker = build_reranker(s)
    rag = RagService(session_f, store, active_embedder, s, reranker=reranker)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        stack = AsyncExitStack()
        saver = await stack.enter_async_context(
            AsyncSqliteSaver.from_conn_string(s.checkpoint_db)
        )
        app.state.graph = build_graph(rag, active_llm, s, checkpointer=saver)

        worker = None
        if s.worker_enabled:
            indexer = Indexer(session_f, store, active_embedder, s)

            def _bump(tenant_id: str) -> None:
                bump_corpus_version(app.state, tenant_id)

            worker = Worker(session_f, indexer, poll_s=s.worker_poll_s, on_success=_bump)
            await worker.start()
            app.state.worker = worker
        try:
            yield
        finally:
            if worker:
                await worker.stop()
            await stack.aclose()

    app = FastAPI(title="Company AI", version="0.1.0", lifespan=lifespan)
    app.state.settings = s
    app.state.engine = engine
    app.state.session_factory = session_f
    app.state.store = store
    app.state.llm = active_llm
    app.state.embedder = active_embedder
    app.state.corpus_version = 0
    app.state.corpus_versions = {}
    app.state.answer_cache = {}
    app.state.thread_locks = {}
    app.state.conversations = ConversationService(session_f, s)
    app.state.chat_bucket = TokenBucket(s.chat_rate_per_min, burst=s.chat_rate_per_min)
    app.state.ingest_bucket = TokenBucket(
        s.ingest_rate_per_min, burst=s.ingest_rate_per_min
    )
    app.state.chat_buckets = {}
    app.state.ingest_buckets = {}
    app.state.login_bucket = TokenBucket(
        s.login_rate_per_min, burst=s.login_rate_per_min
    )

    app.include_router(health.router)
    app.include_router(ingest.router)
    app.include_router(chat.router)
    app.include_router(conversations.router)
    app.include_router(settings_router.router)
    app.include_router(ui_router.router)
    app.mount(
        "/ui/static",
        StaticFiles(directory=str(ui_router.UI_DIR / "static")),
        name="ui-static",
    )

    @app.exception_handler(CompanyAIError)
    async def _domain_error(_: Request, exc: CompanyAIError) -> JSONResponse:
        return JSONResponse(
            {"code": exc.code, "message": exc.message},
            status_code=exc.status_code,
        )

    return app
