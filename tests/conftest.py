import pytest
from fastapi.testclient import TestClient
from fpdf import FPDF

from app.core.config import Settings
from app.main import create_app


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        groq_api_key="g",
        openai_api_key="o",
        app_api_key="test-key",
        database_url=f"sqlite:///{tmp_path}/t.db",
        checkpoint_db=str(tmp_path / "cp.db"),
        uploads_dir=tmp_path / "uploads",
        worker_enabled=False,
    )


@pytest.fixture
def pdf_bytes() -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 10, "Company policy refunds are processed within 30 days.")
    return bytes(pdf.output())


@pytest.fixture
def docx_bytes() -> bytes:
    import io

    from docx import Document

    document = Document()
    document.add_heading("Refund Policy", level=1)
    document.add_paragraph("Refunds are processed within 30 days.")
    document.add_heading("Shipping", level=2)
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Region"
    table.cell(0, 1).text = "Window"
    table.cell(1, 0).text = "EU"
    table.cell(1, 1).text = "14 days"
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


@pytest.fixture
def txt_bytes() -> bytes:
    return b"Refunds are processed within 30 days.\n"


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


class FakeEmbedder:
    """Deterministic offline embedder: unit vector seeded by text hash."""

    def __init__(self, dim: int = 16):
        self.dim = dim
        self.calls = 0
        self.embedded_texts: list[str] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        import hashlib

        import numpy as np

        self.calls += 1
        out = []
        for text in texts:
            self.embedded_texts.append(text)
            seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
            vec = np.random.default_rng(seed).normal(size=self.dim)
            out.append((vec / np.linalg.norm(vec)).tolist())
        return out

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


@pytest.fixture
def session_f(settings):
    from app.db.base import make_engine, session_factory
    from app.db.models import Base

    engine = make_engine(settings.database_url)
    Base.metadata.create_all(engine)
    return session_factory(engine)


@pytest.fixture
def fake_embedder(settings):
    return FakeEmbedder(settings.embedding_dim)


class KeywordEmbedder:
    """3-dim toy embedder so chat tests are deterministic and offline."""

    dim = 3

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]

    def embed_one(self, text: str) -> list[float]:
        lowered = text.lower()
        if "refund" in lowered:
            return [1.0, 0.0, 0.0]
        if "shipping" in lowered:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


class FakeChatLLM:
    """Answers only the seeded refund question; counts real completions.

    Records every system prompt so tests can assert that conversation history
    reached the answer prompt. Rewrite prompts are recognized by their opening
    line and answered with a standalone refund question.
    """

    def __init__(self) -> None:
        self.calls = 0
        self.systems: list[str] = []
        self.rewrites = 0

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        self.calls += 1
        self.systems.append(system)
        lowered_system = system.lower()
        if system.lstrip().startswith("You rewrite follow-up questions"):
            self.rewrites += 1
            return "How long are refunds?"
        if "internal company knowledge assistant" in lowered_system:
            if "refunds are processed within 30 days" in lowered_system:
                return "Refunds are processed within 30 days [c1]."
            return "That is not in the knowledge base."
        if "refund" in user.lower():
            return "Refunds are processed within 30 days [c1]."
        return "That is not in the knowledge base."


@pytest.fixture
def chat_client(settings):
    """App with fake embedder/LLM and a two-chunk seeded corpus."""
    import numpy as np

    from app.db.models import Chunk, Document
    from app.retrieval.base import VectorRow

    small = settings.model_copy(update={"embedding_dim": 3})
    embedder = KeywordEmbedder()
    llm = FakeChatLLM()
    app = create_app(small, embedder=embedder, llm=llm)
    with TestClient(app) as c:
        session_f = c.app.state.session_factory
        with session_f() as session:
            doc = Document(
                filename="policy.pdf",
                source_path="seed",
                sha256="seed",
                size_bytes=1,
                mime="application/pdf",
                status="ready",
            )
            session.add(doc)
            session.flush()
            refund = Chunk(
                document_id=doc.id,
                ordinal=0,
                content="Refunds are processed within 30 days.",
                token_count=7,
                content_hash="refund",
                embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32).tobytes(),
                embedding_model=small.embedding_model,
                dim=3,
            )
            shipping = Chunk(
                document_id=doc.id,
                ordinal=1,
                content="Shipping is free for all orders.",
                token_count=6,
                content_hash="shipping",
                embedding=np.array([0.0, 1.0, 0.0], dtype=np.float32).tobytes(),
                embedding_model=small.embedding_model,
                dim=3,
            )
            session.add_all([refund, shipping])
            session.commit()
            doc_id = doc.id
            ids = (refund.id, shipping.id)
        c.app.state.store.sync_document(
            doc_id,
            list(ids),
            [
                VectorRow(ids[0], "Refunds are processed within 30 days.", [1.0, 0.0, 0.0]),
                VectorRow(ids[1], "Shipping is free for all orders.", [0.0, 1.0, 0.0]),
            ],
        )
        yield c

