"""Create conversations and messages tables with partial unique index.

Revision ID: 20261212_0004
Revises: 20261212_0003
Create Date: 2026-12-12 00:30:00+00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

from ecommerce_customer_agent.config import Settings

revision: str = "20261212_0004"
down_revision: str | Sequence[str] | None = "20261212_0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLES = ("conversations", "messages")


def upgrade() -> None:
    op.create_table(
        "conversations",
        sa.Column("conversation_id", sa.String(length=64), nullable=False),
        sa.Column("thread_id", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.String(length=64), nullable=False),
        sa.Column(
            "status",
            sa.String(length=32),
            server_default=sa.text("'active'"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("clock_timestamp()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("clock_timestamp()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('active', 'awaiting_approval', 'handoff', 'closed')",
            name=op.f("ck_conversations_status_valid"),
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.user_id"],
            name=op.f("fk_conversations_user_id_users"),
        ),
        sa.PrimaryKeyConstraint("conversation_id", name=op.f("pk_conversations")),
        sa.UniqueConstraint("thread_id", name=op.f("uq_conversations_thread_id")),
    )
    op.create_index(
        "idx_conversations_user_updated",
        "conversations",
        ["user_id", sa.text("updated_at DESC")],
        unique=False,
    )

    op.create_table(
        "messages",
        sa.Column("message_id", sa.String(length=64), nullable=False),
        sa.Column("conversation_id", sa.String(length=64), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("risk_level", sa.String(length=16), nullable=True),
        sa.Column("tool_summary", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("citations", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("trace_id", sa.String(length=64), nullable=False),
        sa.Column("idempotency_key", sa.String(length=160), nullable=False),
        sa.Column("client_message_id", sa.String(length=64), nullable=True),
        sa.Column("request_digest", sa.String(length=128), nullable=True),
        sa.Column("turn_status", sa.String(length=32), nullable=True),
        sa.Column("result_code", sa.String(length=64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("clock_timestamp()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "role IN ('user', 'assistant', 'agent_human', 'system')",
            name=op.f("ck_messages_role_valid"),
        ),
        sa.CheckConstraint(
            "risk_level IS NULL OR risk_level IN ('low', 'high')",
            name=op.f("ck_messages_risk_level_valid"),
        ),
        sa.CheckConstraint(
            "(role = 'user' AND turn_status IN ('running', 'completed', 'retryable', 'failed')) "
            "OR (role <> 'user' AND turn_status IS NULL)",
            name=op.f("ck_messages_turn_status_role_valid"),
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.conversation_id"],
            name=op.f("fk_messages_conversation_id_conversations"),
        ),
        sa.PrimaryKeyConstraint("message_id", name=op.f("pk_messages")),
        sa.UniqueConstraint("idempotency_key", name=op.f("uq_messages_idempotency_key")),
    )
    op.create_index(
        "uq_messages_turn_role",
        "messages",
        ["conversation_id", "client_message_id", "role"],
        unique=True,
        postgresql_where=sa.text("client_message_id IS NOT NULL AND role IN ('user', 'assistant')"),
    )
    op.create_index(
        "idx_messages_conv_history",
        "messages",
        ["conversation_id", "created_at", "message_id"],
        unique=False,
    )

    app_role = Settings().db_app_role
    for table_name in _TABLES:
        op.execute(f"REVOKE ALL ON TABLE {table_name} FROM PUBLIC")
        op.execute(
            f"""
            DO $$
            BEGIN
                IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{app_role}') THEN
                    EXECUTE format(
                        'REVOKE ALL ON TABLE {table_name} FROM %I',
                        '{app_role}'
                    );
                    EXECUTE format(
                        'GRANT SELECT, INSERT, UPDATE ON TABLE {table_name} TO %I',
                        '{app_role}'
                    );
                END IF;
            END
            $$;
            """
        )


def downgrade() -> None:
    op.drop_index("idx_messages_conv_history", table_name="messages")
    op.drop_index("uq_messages_turn_role", table_name="messages")
    op.drop_table("messages")
    op.drop_index("idx_conversations_user_updated", table_name="conversations")
    op.drop_table("conversations")
