"""After-sales ticket and authoritative risk assessment ORM models (SPEC §5.1, M3 scope)."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from ecommerce_customer_agent.db.base import Base

AFTER_SALES_TICKET_TYPES = ("refund", "return_refund", "exchange", "warranty")
AFTER_SALES_TICKET_STATUSES = (
    "submitted",
    "pending_review",
    "approved",
    "rejected",
    "processing",
    "completed",
    "cancelled",
    "failed",
)
ACTIVE_AFTER_SALES_STATUSES = ("submitted", "pending_review", "approved", "processing")
AFTER_SALES_REASON_CODES = ("normal", "quality", "exception")
RISK_ASSESSMENT_STAGES = ("authoritative",)
RISK_ASSESSMENT_DECISIONS = ("auto_approve", "require_review", "reject")


class AfterSalesTicket(Base):
    """Item-level after-sales ticket with active-item partial unique protection."""

    __tablename__ = "after_sales_tickets"
    __table_args__ = (
        CheckConstraint(
            "ticket_type IN ('refund', 'return_refund', 'exchange', 'warranty')",
            name="ticket_type_valid",
        ),
        CheckConstraint(
            "status IN ('submitted', 'pending_review', 'approved', 'rejected', "
            "'processing', 'completed', 'cancelled', 'failed')",
            name="status_valid",
        ),
        CheckConstraint(
            "reason_code IN ('normal', 'quality', 'exception')",
            name="reason_code_valid",
        ),
        CheckConstraint("refund_amount >= 0", name="refund_amount_non_negative"),
        CheckConstraint(
            "ticket_type NOT IN ('exchange', 'warranty') OR refund_amount = 0",
            name="zero_refund_for_non_refund_types",
        ),
        UniqueConstraint("action_id", name="uq_after_sales_tickets_action_id"),
        UniqueConstraint("idempotency_key", name="uq_after_sales_tickets_idempotency_key"),
        Index(
            "uq_active_after_sales_item",
            "order_item_id",
            unique=True,
            postgresql_where=text(
                "status IN ('submitted', 'pending_review', 'approved', 'processing')"
            ),
        ),
        Index(
            "idx_after_sales_user_created",
            "user_id",
            text("created_at DESC"),
        ),
    )

    ticket_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    order_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("orders.order_id"),
        nullable=False,
    )
    order_item_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("order_items.order_item_id"),
        nullable=False,
    )
    user_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("users.user_id"),
        nullable=False,
    )
    action_id: Mapped[str] = mapped_column(String(64), nullable=False)
    ticket_type: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        server_default=text("'submitted'"),
    )
    refund_amount: Mapped[Decimal] = mapped_column(
        Numeric(12, 2),
        nullable=False,
        server_default=text("0.00"),
    )
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    reason_code: Mapped[str] = mapped_column(String(32), nullable=False)
    outcome_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    idempotency_key: Mapped[str] = mapped_column(String(160), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("clock_timestamp()"),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("clock_timestamp()"),
    )


class RiskAssessment(Base):
    """Append-only authoritative risk evaluation persisted after customer confirmation."""

    __tablename__ = "risk_assessments"
    __table_args__ = (
        CheckConstraint("stage = 'authoritative'", name="stage_valid"),
        CheckConstraint(
            "risk_level IS NULL OR risk_level IN ('low', 'high')",
            name="risk_level_valid",
        ),
        CheckConstraint(
            "decision IN ('auto_approve', 'require_review', 'reject')",
            name="decision_valid",
        ),
        CheckConstraint(
            "refund_requests_30d IS NULL OR refund_requests_30d >= 0",
            name="refund_requests_30d_non_negative",
        ),
        CheckConstraint("jsonb_typeof(hit_rules) = 'array'", name="hit_rules_is_array"),
        CheckConstraint(
            "(decision = 'reject' AND ticket_id IS NULL AND risk_level IS NULL) "
            "OR (decision = 'auto_approve' AND ticket_id IS NOT NULL AND risk_level = 'low') "
            "OR (decision = 'require_review' AND ticket_id IS NOT NULL AND risk_level = 'high')",
            name="decision_ticket_risk_consistency",
        ),
        UniqueConstraint("ticket_id", name="uq_risk_assessments_ticket_id"),
        UniqueConstraint("action_id", name="uq_risk_assessments_action_id"),
    )

    assessment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    ticket_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("after_sales_tickets.ticket_id"),
        nullable=True,
    )
    user_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("users.user_id"),
        nullable=False,
    )
    order_item_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("order_items.order_item_id"),
        nullable=False,
    )
    action_id: Mapped[str] = mapped_column(String(64), nullable=False)
    stage: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        server_default=text("'authoritative'"),
    )
    policy_version: Mapped[str] = mapped_column(String(64), nullable=False)
    hit_rules: Mapped[list[Any]] = mapped_column(
        JSONB,
        nullable=False,
        server_default=text("'[]'::jsonb"),
    )
    refund_requests_30d: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    risk_level: Mapped[str | None] = mapped_column(String(16), nullable=True)
    decision: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("clock_timestamp()"),
    )
