"""conversation history support

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-06

Idempotent by design: 0001 imports the live models and uses create_all, so a
fresh database may already contain these objects by the time this migration
runs. We inspect before altering.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)

    columns = {column["name"] for column in inspector.get_columns("conversations")}
    if "updated_at" not in columns:
        op.add_column(
            "conversations",
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        )
        op.execute(
            "UPDATE conversations SET updated_at = created_at "
            "WHERE updated_at IS NULL"
        )

    indexes = {index["name"] for index in inspector.get_indexes("messages")}
    if "ix_messages_conv_created" not in indexes:
        op.create_index(
            "ix_messages_conv_created",
            "messages",
            ["conversation_id", "created_at"],
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)

    indexes = {index["name"] for index in inspector.get_indexes("messages")}
    if "ix_messages_conv_created" in indexes:
        op.drop_index("ix_messages_conv_created", table_name="messages")

    columns = {column["name"] for column in inspector.get_columns("conversations")}
    if "updated_at" in columns:
        op.drop_column("conversations", "updated_at")
