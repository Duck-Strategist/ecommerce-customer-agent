"""Create user_confirmations table for M2 customer two-step confirmations.

Revision ID: 20261213_0007
Revises: 20261213_0006
Create Date: 2026-12-13 13:15:00+00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

from ecommerce_customer_agent.config import Settings

revision: str = "20261213_0007"
down_revision: str | Sequence[str] | None = "20261213_0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "user_confirmations",
        sa.Column("confirmation_id", sa.String(length=64), nullable=False),
        sa.Column("conversation_id", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.String(length=64), nullable=False),
        sa.Column("action_id", sa.String(length=64), nullable=False),
        sa.Column("action_type", sa.String(length=32), nullable=False),
        sa.Column("source_client_message_id", sa.String(length=128), nullable=False),
        sa.Column("consumed_client_message_id", sa.String(length=128), nullable=True),
        sa.Column(
            "action_payload",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column("payload_hash", sa.String(length=128), nullable=False),
        sa.Column(
            "status",
            sa.String(length=24),
            server_default=sa.text("'pending'"),
            nullable=False,
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("confirmed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("clock_timestamp()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "action_type IN ('address_change', 'after_sales_submit', 'after_sales_cancel')",
            name=op.f("ck_user_confirmations_action_type_valid"),
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'confirmed', 'declined', 'expired', 'invalidated')",
            name=op.f("ck_user_confirmations_status_valid"),
        ),
        sa.CheckConstraint(
            "jsonb_typeof(action_payload) = 'object'",
            name=op.f("ck_user_confirmations_action_payload_is_object"),
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.conversation_id"],
            name=op.f("fk_user_confirmations_conversation_id_conversations"),
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.user_id"],
            name=op.f("fk_user_confirmations_user_id_users"),
        ),
        sa.PrimaryKeyConstraint("confirmation_id", name=op.f("pk_user_confirmations")),
        sa.UniqueConstraint("action_id", name=op.f("uq_user_confirmations_action_id")),
        sa.UniqueConstraint(
            "conversation_id",
            "source_client_message_id",
            name=op.f("uq_user_confirmations_conv_source_msg"),
        ),
    )
    op.create_index(
        "idx_user_confirmations_conv_status",
        "user_confirmations",
        ["conversation_id", "status", "created_at"],
        unique=False,
    )

    app_role = Settings().db_app_role
    op.execute("REVOKE ALL ON TABLE user_confirmations FROM PUBLIC")
    op.execute(
        f"""
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{app_role}') THEN
                EXECUTE format('REVOKE ALL ON TABLE user_confirmations FROM %I', '{app_role}');
                EXECUTE format(
                    'GRANT SELECT, INSERT, UPDATE ON TABLE user_confirmations TO %I',
                    '{app_role}'
                );
            END IF;
        END
        $$;
        """
    )


def downgrade() -> None:
    op.drop_index("idx_user_confirmations_conv_status", table_name="user_confirmations")
    op.drop_table("user_confirmations")
