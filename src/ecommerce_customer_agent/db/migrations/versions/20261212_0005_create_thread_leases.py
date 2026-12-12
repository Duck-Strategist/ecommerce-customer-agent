"""Create thread_execution_leases table for cross-process mutex.

Revision ID: 20261212_0005
Revises: 20261212_0004
Create Date: 2026-12-12 00:40:00+00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from ecommerce_customer_agent.config import Settings

revision: str = "20261212_0005"
down_revision: str | Sequence[str] | None = "20261212_0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "thread_execution_leases",
        sa.Column("thread_id", sa.String(length=64), nullable=False),
        sa.Column("lease_owner", sa.String(length=128), nullable=False),
        sa.Column("lease_token", sa.String(length=64), nullable=False),
        sa.Column("operation_type", sa.String(length=32), nullable=False),
        sa.Column(
            "acquired_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("clock_timestamp()"),
            nullable=False,
        ),
        sa.Column(
            "heartbeat_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("clock_timestamp()"),
            nullable=False,
        ),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "operation_type IN ('chat', 'approval_resume', 'compensation_resume', 'reconcile')",
            name=op.f("ck_thread_execution_leases_operation_type_valid"),
        ),
        sa.ForeignKeyConstraint(
            ["thread_id"],
            ["conversations.thread_id"],
            name=op.f("fk_thread_execution_leases_thread_id_conversations"),
        ),
        sa.PrimaryKeyConstraint("thread_id", name=op.f("pk_thread_execution_leases")),
    )
    op.create_index(
        "idx_thread_execution_leases_expires",
        "thread_execution_leases",
        ["lease_expires_at"],
        unique=False,
    )

    app_role = Settings().db_app_role
    op.execute("REVOKE ALL ON TABLE thread_execution_leases FROM PUBLIC")
    op.execute(
        f"""
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{app_role}') THEN
                EXECUTE format('REVOKE ALL ON TABLE thread_execution_leases FROM %I', '{app_role}');
                EXECUTE format(
                    'GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE thread_execution_leases TO %I',
                    '{app_role}'
                );
            END IF;
        END
        $$;
        """
    )


def downgrade() -> None:
    op.drop_index("idx_thread_execution_leases_expires", table_name="thread_execution_leases")
    op.drop_table("thread_execution_leases")
