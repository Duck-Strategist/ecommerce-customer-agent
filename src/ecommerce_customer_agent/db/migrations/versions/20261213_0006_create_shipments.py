"""Create shipments table for M2 owner-scoped logistics tracking.

Revision ID: 20261213_0006
Revises: 20261212_0005
Create Date: 2026-12-13 12:30:00+00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

from ecommerce_customer_agent.config import Settings

revision: str = "20261213_0006"
down_revision: str | Sequence[str] | None = "20261212_0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "shipments",
        sa.Column("tracking_no", sa.String(length=128), nullable=False),
        sa.Column("order_id", sa.String(length=64), nullable=False),
        sa.Column("carrier", sa.String(length=64), nullable=False),
        sa.Column("current_status", sa.String(length=32), nullable=False),
        sa.Column(
            "timeline",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("clock_timestamp()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "current_status IN "
            "('pending', 'in_transit', 'out_for_delivery', 'delivered', 'exception')",
            name=op.f("ck_shipments_current_status_valid"),
        ),
        sa.CheckConstraint(
            "jsonb_typeof(timeline) = 'array'",
            name=op.f("ck_shipments_timeline_is_array"),
        ),
        sa.ForeignKeyConstraint(
            ["order_id"],
            ["orders.order_id"],
            name=op.f("fk_shipments_order_id_orders"),
        ),
        sa.PrimaryKeyConstraint("tracking_no", name=op.f("pk_shipments")),
        sa.UniqueConstraint("order_id", name=op.f("uq_shipments_order_id")),
    )

    app_role = Settings().db_app_role
    op.execute("REVOKE ALL ON TABLE shipments FROM PUBLIC")
    op.execute(
        f"""
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{app_role}') THEN
                EXECUTE format('REVOKE ALL ON TABLE shipments FROM %I', '{app_role}');
                EXECUTE format(
                    'GRANT SELECT, INSERT, UPDATE ON TABLE shipments TO %I',
                    '{app_role}'
                );
            END IF;
        END
        $$;
        """
    )


def downgrade() -> None:
    op.drop_table("shipments")
