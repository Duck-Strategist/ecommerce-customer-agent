"""Approval request and decision ORM models for M3 HITL workflow (SPEC §5.1, §6.2)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from ecommerce_customer_agent.db.base import Base

APPROVAL_PENDING_ACTORS = ("reviewer",)
APPROVAL_STATUSES = (
    "pending",
    "approved",
    "rejected",
    "expired",
    "invalidated",
    "cancelled",
)
APPROVAL_RESUME_STATUSES = (
    "not_started",
    "resuming",
    "resumed",
    "failed",
    "reconciling",
    "exhausted",
)
APPROVAL_DECISIONS = ("approved", "rejected")


class ApprovalRequest(Base):
    """Reviewer approval request with fencing lease and recovery state tracking."""

    __tablename__ = "approval_requests"
    __table_args__ = (
        CheckConstraint("pending_actor = 'reviewer'", name="pending_actor_valid"),
        CheckConstraint(
            "status IN ('pending', 'approved', 'rejected', 'expired', 'invalidated', 'cancelled')",
            name="status_valid",
        ),
        CheckConstraint(
            "resume_status IN ('not_started', 'resuming', 'resumed', 'failed', "
            "'reconciling', 'exhausted')",
            name="resume_status_valid",
        ),
        CheckConstraint("resume_attempts >= 0", name="resume_attempts_non_negative"),
        CheckConstraint(
            "jsonb_typeof(action_payload) = 'object'",
            name="action_payload_is_object",
        ),
        CheckConstraint(
            "jsonb_typeof(risk_reasons) = 'array'",
            name="risk_reasons_is_array",
        ),
        UniqueConstraint("assessment_id", name="uq_approval_requests_assessment_id"),
        UniqueConstraint("action_id", name="uq_approval_requests_action_id"),
        Index(
            "uq_pending_approval_per_ticket",
            "ticket_id",
            unique=True,
            postgresql_where=text("status = 'pending'"),
        ),
        Index(
            "idx_approval_resume_claimable",
            "resume_status",
            "lease_expires_at",
            "updated_at",
            postgresql_where=text(
                "status IN ('approved', 'rejected', 'expired', 'cancelled', 'invalidated') "
                "AND resume_status IN ('not_started', 'failed', 'resuming', 'reconciling')"
            ),
        ),
        Index(
            "idx_pending_approval_expiry",
            "expires_at",
            postgresql_where=text("status = 'pending'"),
        ),
    )

    approval_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    ticket_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("after_sales_tickets.ticket_id"),
        nullable=False,
    )
    assessment_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("risk_assessments.assessment_id"),
        nullable=False,
    )
    conversation_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("conversations.conversation_id"),
        nullable=False,
    )
    thread_id: Mapped[str] = mapped_column(String(64), nullable=False)
    action_id: Mapped[str] = mapped_column(String(64), nullable=False)
    pending_actor: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        server_default=text("'reviewer'"),
    )
    review_scope: Mapped[str] = mapped_column(String(64), nullable=False)
    origin_client_message_id: Mapped[str] = mapped_column(String(128), nullable=False)
    action_payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    payload_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    policy_version: Mapped[str] = mapped_column(String(64), nullable=False)
    risk_reasons: Mapped[list[Any]] = mapped_column(
        JSONB,
        nullable=False,
        server_default=text("'[]'::jsonb"),
    )
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        server_default=text("'pending'"),
    )
    resume_status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        server_default=text("'not_started'"),
    )
    resume_attempts: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default=text("0"),
    )
    lease_owner: Mapped[str | None] = mapped_column(String(128), nullable=True)
    lease_token: Mapped[str | None] = mapped_column(String(128), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    last_resume_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    decided_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    interrupt_ready_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    business_applied_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    resolution_reason: Mapped[str | None] = mapped_column(String(128), nullable=True)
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


class ApprovalDecision(Base):
    """Immutable reviewer decision record; revalidation fields are write-once from NULL."""

    __tablename__ = "approval_decisions"
    __table_args__ = (
        CheckConstraint("decision IN ('approved', 'rejected')", name="decision_valid"),
        CheckConstraint(
            "revalidation_detail IS NULL OR jsonb_typeof(revalidation_detail) = 'object'",
            name="revalidation_detail_is_object",
        ),
        UniqueConstraint("approval_id", name="uq_approval_decisions_approval_id"),
    )

    decision_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    approval_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("approval_requests.approval_id"),
        nullable=False,
    )
    reviewer_id: Mapped[str] = mapped_column(String(64), nullable=False)
    decision: Mapped[str] = mapped_column(String(32), nullable=False)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    revalidation_passed: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    revalidation_detail: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("clock_timestamp()"),
    )
