"""Create audit_logs table and restrict application role permissions.

Revision ID: 20261212_0001
Revises:
Create Date: 2026-12-12 00:00:00+00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

from ecommerce_customer_agent.config import Settings

revision: str = "20261212_0001"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "audit_logs",
        sa.Column("audit_id", sa.String(length=64), nullable=False),
        sa.Column("actor_type", sa.String(length=32), nullable=False),
        sa.Column("actor_id", sa.String(length=64), nullable=False),
        sa.Column("action", sa.String(length=64), nullable=False),
        sa.Column("resource_type", sa.String(length=64), nullable=False),
        sa.Column("resource_id", sa.String(length=64), nullable=False),
        sa.Column("trace_id", sa.String(length=64), nullable=False),
        sa.Column(
            "detail",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("clock_timestamp()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "actor_type IN ('user', 'reviewer', 'system', 'agent')",
            name=op.f("ck_audit_logs_actor_type_valid"),
        ),
        sa.PrimaryKeyConstraint("audit_id", name=op.f("pk_audit_logs")),
    )
    op.create_index(
        "idx_audit_logs_resource_created",
        "audit_logs",
        ["resource_type", "resource_id", sa.text("created_at DESC")],
        unique=False,
    )
    op.create_index(
        "idx_audit_logs_trace_id",
        "audit_logs",
        ["trace_id"],
        unique=False,
    )

    # Role separation (SPEC §5.1): application role may only append and read audit_logs.
    app_role = Settings().db_app_role
    op.execute("REVOKE ALL ON TABLE audit_logs FROM PUBLIC")
    op.execute(
        f"""
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{app_role}') THEN
                EXECUTE format('REVOKE ALL ON TABLE audit_logs FROM %I', '{app_role}');
                EXECUTE format('GRANT SELECT, INSERT ON TABLE audit_logs TO %I', '{app_role}');
            END IF;
        END
        $$;
        """
    )


def downgrade() -> None:
    op.drop_index("idx_audit_logs_trace_id", table_name="audit_logs")
    op.drop_index("idx_audit_logs_resource_created", table_name="audit_logs")
    op.drop_table("audit_logs")
