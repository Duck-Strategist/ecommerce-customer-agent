"""Create users table with tier constraint and application role grants.

Revision ID: 20261212_0002
Revises: 20261212_0001
Create Date: 2026-12-12 00:10:00+00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from ecommerce_customer_agent.config import Settings

revision: str = "20261212_0002"
down_revision: str | Sequence[str] | None = "20261212_0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("user_id", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("tier", sa.String(length=32), nullable=False),
        sa.Column("default_address", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("clock_timestamp()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "tier IN ('standard', 'vip')",
            name=op.f("ck_users_tier_valid"),
        ),
        sa.PrimaryKeyConstraint("user_id", name=op.f("pk_users")),
    )

    app_role = Settings().db_app_role
    op.execute("REVOKE ALL ON TABLE users FROM PUBLIC")
    op.execute(
        f"""
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{app_role}') THEN
                EXECUTE format('REVOKE ALL ON TABLE users FROM %I', '{app_role}');
                EXECUTE format('GRANT SELECT, INSERT, UPDATE ON TABLE users TO %I', '{app_role}');
            END IF;
        END
        $$;
        """
    )


def downgrade() -> None:
    op.drop_table("users")
