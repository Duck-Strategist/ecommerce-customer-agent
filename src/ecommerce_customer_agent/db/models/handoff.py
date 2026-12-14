"""Human handoff ticket ORM model (SPEC §5.1, §6.3, M3 scope)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, String, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from ecommerce_customer_agent.db.base import Base

HANDOFF_TRIGGER_REASONS = (
    "negative_sentiment",
    "user_request",
    "tool_failure",
    "policy_dispute",
)
HANDOFF_STATUSES = ("open", "resolved")


class HandoffTicket(Base):
    """Business human-handoff ticket with per-turn idempotency."""

    __tablename__ = "handoff_tickets"
    __table_args__ = (
        CheckConstraint(
            "trigger_reason IN ('negative_sentiment', 'user_request', "
            "'tool_failure', 'policy_dispute')",
            name="trigger_reason_valid",
        ),
        CheckConstraint("status IN ('open', 'resolved')", name="status_valid"),
        CheckConstraint(
            "jsonb_typeof(structured_summary) = 'object'",
            name="structured_summary_is_object",
        ),
        UniqueConstraint(
            "conversation_id",
            "source_client_message_id",
            name="uq_handoff_tickets_conv_source_msg",
        ),
    )

    handoff_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("users.user_id"),
        nullable=False,
    )
    conversation_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("conversations.conversation_id"),
        nullable=False,
    )
    thread_id: Mapped[str] = mapped_column(String(64), nullable=False)
    source_client_message_id: Mapped[str] = mapped_column(String(128), nullable=False)
    review_scope: Mapped[str] = mapped_column(String(64), nullable=False)
    trigger_reason: Mapped[str] = mapped_column(String(32), nullable=False)
    structured_summary: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        server_default=text("'open'"),
    )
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
