"""tenant scoping

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-14

Idempotent by design: 0001 imports the live models and uses create_all, so a
fresh database already contains the tenant columns and indexes by the time this
migration runs. We inspect before altering.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

_TABLES = ("documents", "chunks", "jobs", "conversations")


def _columns(bind, table: str) -> set[str]:
    return {column["name"] for column in inspect(bind).get_columns(table)}


def _indexes(bind, table: str) -> dict[str, dict]:
    return {index["name"]: index for index in inspect(bind).get_indexes(table)}


def _present(bind, table: str) -> bool:
    return inspect(bind).has_table(table)


def upgrade() -> None:
    bind = op.get_bind()
    tables = [table for table in _TABLES if _present(bind, table)]

    if not inspect(bind).has_table("tenants"):
        op.create_table(
            "tenants",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column("name", sa.String(255), nullable=False),
            sa.Column("api_key_hash", sa.String(64), nullable=False),
            sa.Column("active", sa.Boolean(), nullable=False, server_default="1"),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )

    for table in tables:
        if "tenant_id" not in _columns(bind, table):
            op.add_column(
                table,
                sa.Column(
                    "tenant_id",
                    sa.String(36),
                    nullable=False,
                    server_default="default",
                ),
            )
        op.execute(
            f"UPDATE {table} SET tenant_id = 'default' WHERE tenant_id IS NULL"
        )

    for table in tables:
        indexes = _indexes(bind, table)
        name = f"ix_{table}_tenant_id"
        if name not in indexes:
            op.create_index(name, table, ["tenant_id"])

    composites = [
        ("ix_documents_tenant_status", "documents", ["tenant_id", "status"]),
        ("ix_documents_tenant_created", "documents", ["tenant_id", "created_at"]),
        ("ix_jobs_tenant_status", "jobs", ["tenant_id", "status"]),
        (
            "ix_conversations_tenant_created",
            "conversations",
            ["tenant_id", "created_at"],
        ),
    ]
    for name, table, columns in composites:
        if table not in tables or name in _indexes(bind, table):
            continue
        if set(columns).issubset(_columns(bind, table)):
            op.create_index(name, table, columns)

    if "documents" not in tables:
        return

    # The old documents.sha256 index was globally unique; dedupe must now be
    # per tenant, so replace it with a non-unique index plus a composite unique.
    doc_indexes = _indexes(bind, "documents")
    sha_index = doc_indexes.get("ix_documents_sha256")
    if sha_index is not None and sha_index.get("unique"):
        op.drop_index("ix_documents_sha256", table_name="documents")
        doc_indexes.pop("ix_documents_sha256", None)
    if "ix_documents_sha256" not in doc_indexes:
        op.create_index("ix_documents_sha256", "documents", ["sha256"])
    if "uq_documents_tenant_sha" not in doc_indexes:
        op.create_index(
            "uq_documents_tenant_sha",
            "documents",
            ["tenant_id", "sha256"],
            unique=True,
        )


def downgrade() -> None:
    bind = op.get_bind()
    tables = [table for table in _TABLES if _present(bind, table)]

    if "documents" in tables:
        doc_indexes = _indexes(bind, "documents")
        if "uq_documents_tenant_sha" in doc_indexes:
            op.drop_index("uq_documents_tenant_sha", table_name="documents")

    composites = [
        ("ix_documents_tenant_status", "documents"),
        ("ix_documents_tenant_created", "documents"),
        ("ix_jobs_tenant_status", "jobs"),
        ("ix_conversations_tenant_created", "conversations"),
    ]
    for name, table in composites:
        if table in tables and name in _indexes(bind, table):
            op.drop_index(name, table_name=table)

    for table in tables:
        name = f"ix_{table}_tenant_id"
        if name in _indexes(bind, table):
            op.drop_index(name, table_name=table)

    for table in tables:
        if "tenant_id" in _columns(bind, table):
            op.drop_column(table, "tenant_id")

    if "documents" in tables:
        doc_indexes = _indexes(bind, "documents")
        if "ix_documents_sha256" in doc_indexes:
            op.drop_index("ix_documents_sha256", table_name="documents")
            op.create_index(
                "ix_documents_sha256", "documents", ["sha256"], unique=True
            )

    if inspect(bind).has_table("tenants"):
        op.drop_table("tenants")
