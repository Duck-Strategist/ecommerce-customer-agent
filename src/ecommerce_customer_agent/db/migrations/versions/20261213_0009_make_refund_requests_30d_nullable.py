"""Make risk_assessments.refund_requests_30d nullable with no default (SPEC §6.1).

Revision ID: 20261213_0009
Revises: 20261213_0008
Create Date: 2026-12-13 21:45:00+00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261213_0009"
down_revision: str | Sequence[str] | None = "20261213_0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_constraint(
        op.f("ck_risk_assessments_refund_requests_30d_non_negative"),
        "risk_assessments",
        type_="check",
    )
    op.alter_column(
        "risk_assessments",
        "refund_requests_30d",
        existing_type=sa.Integer(),
        nullable=True,
        server_default=None,
    )
    op.create_check_constraint(
        op.f("ck_risk_assessments_refund_requests_30d_non_negative"),
        "risk_assessments",
        "refund_requests_30d IS NULL OR refund_requests_30d >= 0",
    )


def downgrade() -> None:
    op.execute(
        "UPDATE risk_assessments SET refund_requests_30d = 0 WHERE refund_requests_30d IS NULL"
    )
    op.drop_constraint(
        op.f("ck_risk_assessments_refund_requests_30d_non_negative"),
        "risk_assessments",
        type_="check",
    )
    op.alter_column(
        "risk_assessments",
        "refund_requests_30d",
        existing_type=sa.Integer(),
        nullable=False,
        server_default=sa.text("0"),
    )
    op.create_check_constraint(
        op.f("ck_risk_assessments_refund_requests_30d_non_negative"),
        "risk_assessments",
        "refund_requests_30d >= 0",
    )
