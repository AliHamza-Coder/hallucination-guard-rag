def test_tables_and_cascade(tmp_path):
    from sqlalchemy import inspect

    from app.db.base import make_engine, session_factory
    from app.db.models import Base, Chunk, Document

    engine = make_engine(f"sqlite:///{tmp_path}/t.db")
    Base.metadata.create_all(engine)
    assert {"documents", "chunks", "jobs", "conversations", "messages"} <= set(
        inspect(engine).get_table_names()
    )
    session_factory_ = session_factory(engine)
    with session_factory_() as s:
        d = Document(
            filename="a.pdf",
            source_path="x",
            sha256="h",
            size_bytes=1,
            mime="application/pdf",
            status="ready",
        )
        s.add(d)
        s.flush()
        s.add(
            Chunk(
                document_id=d.id,
                ordinal=0,
                content="hi",
                token_count=1,
                content_hash="c",
                embedding=b"\x00",
                embedding_model="m",
                dim=1,
            )
        )
        s.commit()
        s.delete(d)
        s.commit()
        assert s.query(Chunk).count() == 0
