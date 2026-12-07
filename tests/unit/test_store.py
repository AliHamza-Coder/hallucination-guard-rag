import numpy as np
import pytest


def _seed(engine, dim=3):
    from app.db.base import session_factory
    from app.db.models import Base, Chunk, Document

    Base.metadata.create_all(engine)
    S = session_factory(engine)
    with S() as s:
        d = Document(
            filename="policy.pdf",
            source_path="x",
            sha256="h",
            size_bytes=1,
            mime="application/pdf",
            status="ready",
        )
        s.add(d)
        s.flush()
        c1 = Chunk(
            document_id=d.id,
            ordinal=0,
            content="refund policy",
            token_count=2,
            content_hash="h1",
            embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32).tobytes(),
            embedding_model="m",
            dim=dim,
        )
        c2 = Chunk(
            document_id=d.id,
            ordinal=1,
            content="shipping policy",
            token_count=2,
            content_hash="h2",
            embedding=np.array([0.0, 1.0, 0.0], dtype=np.float32).tobytes(),
            embedding_model="m",
            dim=dim,
        )
        s.add_all([c1, c2])
        s.commit()
        return d.id, c1.id, c2.id


@pytest.mark.parametrize(
    "store_cls_name", ["SqliteVecStore", "NumpyCosineStore"]
)
def test_store_roundtrip(tmp_path, store_cls_name):
    import app.retrieval.numpy_store as np_mod
    import app.retrieval.sqlite_vec_store as vec_mod
    from app.db.base import make_engine
    from app.retrieval.base import VectorRow

    engine = make_engine(f"sqlite:///{tmp_path}/v.db")
    doc_id, c1, c2 = _seed(engine)
    cls = getattr(vec_mod, store_cls_name, None) or getattr(np_mod, store_cls_name)

    store = cls(tmp_path / "v.db", 3)
    store.sync_document(
        doc_id,
        [c1, c2],
        [
            VectorRow(c1, "refund policy", [1.0, 0.0, 0.0]),
            VectorRow(c2, "shipping policy", [0.0, 1.0, 0.0]),
        ],
    )

    hits = store.search([0.9, 0.1, 0.0], k=1)
    assert hits and hits[0].chunk_id == c1

    kw = store.keyword_search("shipping", k=1)
    assert kw and kw[0].chunk_id == c2

    store.delete_document(doc_id)
    assert store.stats()["keywords"] == 0


def test_store_recreates_an_empty_index_with_a_new_dim(tmp_path):
    from app.retrieval.sqlite_vec_store import SqliteVecStore

    SqliteVecStore(tmp_path / "v.db", 3)
    store = SqliteVecStore(tmp_path / "v.db", 4)

    assert store.dim == 4
    assert store.stats()["vectors"] == 0


def test_store_refuses_to_mix_vector_dimensions(tmp_path):
    from app.core.errors import CompanyAIError
    from app.retrieval.base import VectorRow
    from app.retrieval.sqlite_vec_store import SqliteVecStore

    store = SqliteVecStore(tmp_path / "v.db", 3)
    store.sync_document(
        "doc-1",
        ["chunk-1"],
        [VectorRow("chunk-1", "refund policy", [1.0, 0.0, 0.0])],
    )

    with pytest.raises(CompanyAIError) as exc:
        SqliteVecStore(tmp_path / "v.db", 4)

    assert exc.value.code == "embedding_dim_mismatch"
