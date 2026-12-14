from __future__ import annotations

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

REPO_ROOT = Path(__file__).resolve().parents[2]


def _alembic_config(db_path: Path, monkeypatch) -> Config:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(REPO_ROOT / "app/db/migrations"))
    config.set_main_option("sqlalchemy.url", f"sqlite:///{db_path}")
    return config


def _columns(db_path: Path, table: str) -> set[str]:
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        return {column["name"] for column in inspect(engine).get_columns(table)}
    finally:
        engine.dispose()


def _indexes(db_path: Path, table: str) -> set[str]:
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        return {index["name"] for index in inspect(engine).get_indexes(table)}
    finally:
        engine.dispose()


def test_upgrade_head_on_fresh_database(tmp_path, monkeypatch):
    db = tmp_path / "fresh.db"
    config = _alembic_config(db, monkeypatch)

    command.upgrade(config, "head")

    assert "updated_at" in _columns(db, "conversations")
    assert "ix_messages_conv_created" in _indexes(db, "messages")
    for table in ("documents", "chunks", "jobs", "conversations"):
        assert "tenant_id" in _columns(db, table)
    assert "ix_documents_tenant_status" in _indexes(db, "documents")
    assert "ix_documents_tenant_created" in _indexes(db, "documents")
    assert "ix_jobs_tenant_status" in _indexes(db, "jobs")
    assert "ix_conversations_tenant_created" in _indexes(db, "conversations")


def test_upgrade_backfills_tenants_on_a_pre_0003_database(tmp_path, monkeypatch):
    db = tmp_path / "tenants.db"
    engine = create_engine(f"sqlite:///{db}")
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE documents (id VARCHAR(36) PRIMARY KEY, "
            "sha256 VARCHAR(64), status VARCHAR(16))"
        )
        connection.exec_driver_sql(
            "CREATE TABLE chunks (id VARCHAR(36) PRIMARY KEY, document_id VARCHAR(36))"
        )
        connection.exec_driver_sql(
            "CREATE TABLE jobs (id VARCHAR(36) PRIMARY KEY, document_id VARCHAR(36), "
            "status VARCHAR(16))"
        )
        connection.exec_driver_sql(
            "CREATE TABLE conversations (id VARCHAR(36) PRIMARY KEY, "
            "title VARCHAR(255), created_at DATETIME, updated_at DATETIME)"
        )
        connection.exec_driver_sql(
            "INSERT INTO documents (id, sha256, status) VALUES ('d1', 'sha', 'ready')"
        )
    engine.dispose()

    config = _alembic_config(db, monkeypatch)
    command.stamp(config, "0002")
    command.upgrade(config, "head")

    for table in ("documents", "chunks", "jobs", "conversations"):
        assert "tenant_id" in _columns(db, table)
    engine = create_engine(f"sqlite:///{db}")
    with engine.connect() as connection:
        tenant_id = connection.execute(
            text("SELECT tenant_id FROM documents WHERE id = 'd1'")
        ).scalar_one()
    engine.dispose()
    assert tenant_id == "default"


def test_documents_unique_sha_is_per_tenant(tmp_path, monkeypatch):
    from sqlalchemy.exc import IntegrityError

    db = tmp_path / "unique.db"
    config = _alembic_config(db, monkeypatch)
    command.upgrade(config, "head")

    engine = create_engine(f"sqlite:///{db}")
    insert = text(
        "INSERT INTO documents "
        "(id, tenant_id, filename, source_path, sha256, size_bytes, mime, status,"
        " created_at, updated_at) "
        "VALUES (:id, :tenant, 'f.pdf', 'x', 'same-sha', 1, 'application/pdf',"
        " 'ready', '2026-01-01 00:00:00', '2026-01-01 00:00:00')"
    )
    with engine.begin() as connection:
        connection.execute(insert, {"id": "d1", "tenant": "tenant-a"})
        connection.execute(insert, {"id": "d2", "tenant": "tenant-b"})
        with pytest.raises(IntegrityError):
            connection.execute(insert, {"id": "d3", "tenant": "tenant-a"})
    engine.dispose()


def test_upgrade_backfills_and_indexes_a_pre_0002_database(tmp_path, monkeypatch):
    db = tmp_path / "legacy.db"
    engine = create_engine(f"sqlite:///{db}")
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE conversations ("
            "id VARCHAR(36) PRIMARY KEY, title VARCHAR(255) NOT NULL DEFAULT '', "
            "created_at DATETIME NOT NULL)"
        )
        connection.exec_driver_sql(
            "CREATE TABLE messages ("
            "id VARCHAR(36) PRIMARY KEY, conversation_id VARCHAR(36), "
            "created_at DATETIME)"
        )
        connection.exec_driver_sql(
            "INSERT INTO conversations (id, title, created_at) "
            "VALUES ('c1', 'Legacy', '2026-01-01 00:00:00')"
        )
    engine.dispose()

    config = _alembic_config(db, monkeypatch)
    command.stamp(config, "0001")
    command.upgrade(config, "head")

    assert "updated_at" in _columns(db, "conversations")
    assert "ix_messages_conv_created" in _indexes(db, "messages")

    engine = create_engine(f"sqlite:///{db}")
    with engine.connect() as connection:
        updated_at = connection.execute(
            text("SELECT updated_at FROM conversations WHERE id = 'c1'")
        ).scalar_one()
    engine.dispose()
    assert updated_at is not None


def test_downgrade_to_0001_removes_the_history_and_tenant_objects(
    tmp_path, monkeypatch
):
    db = tmp_path / "downgrade.db"
    config = _alembic_config(db, monkeypatch)

    command.upgrade(config, "head")
    command.downgrade(config, "0001")

    assert "updated_at" not in _columns(db, "conversations")
    assert "ix_messages_conv_created" not in _indexes(db, "messages")
    for table in ("documents", "chunks", "jobs", "conversations"):
        assert "tenant_id" not in _columns(db, table)
    assert "ix_documents_tenant_status" not in _indexes(db, "documents")
    assert "ix_jobs_tenant_status" not in _indexes(db, "jobs")


@pytest.mark.parametrize("revision", ["0001", "0002", "0003"])
def test_revisions_exist(revision):
    script = (REPO_ROOT / "app/db/migrations/versions").glob(f"{revision}_*.py")
    assert list(script), f"missing migration {revision}"
