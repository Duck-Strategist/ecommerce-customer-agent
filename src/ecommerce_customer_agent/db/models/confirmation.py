"""User confirmation ORM model for M2+ customer two-step confirmations (SPEC §5.1, §5.3)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from ecommerce_customer_agent.db.base import Base

CONFIRMATION_ACTION_TYPES = (
    "address_change",
    "after_sales_submit",
    "after_sales_cancel",
)
CONFIRMATION_STATUSES = (
    "pending",
    "confirmed",
    "declined",
    "expired",
    "invalidated",
)


class UserConfirmation(Base):
    """Customer two-step confirmation snapshot bound by canonical HMAC-SHA256.

    Restricted address fields inside ``action_payload`` are stored ONLY as
    ``AddressCipher`` ciphertext (never plaintext).
    """

    __tablename__ = "user_confirmations"
    __table_args__ = (
        CheckConstraint(
            "action_type IN ('address_change', 'after_sales_submit', 'after_sales_cancel')",
            name="action_type_valid",
        ),
        CheckConstraint(
            "status IN ('pending', 'confirmed', 'declined', 'expired', 'invalidated')",
            name="status_valid",
        ),
        CheckConstraint(
            "jsonb_typeof(action_payload) = 'object'",
            name="action_payload_is_object",
        ),
        UniqueConstraint("action_id", name="uq_user_confirmations_action_id"),
        UniqueConstraint(
            "conversation_id",
            "source_client_message_id",
            name="uq_user_confirmations_conv_source_msg",
        ),
        Index(
            "idx_user_confirmations_conv_status",
            "conversation_id",
            "status",
            "created_at",
        ),
    )

    confirmation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("conversations.conversation_id"),
        nullable=False,
    )
    user_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("users.user_id"),
        nullable=False,
    )
    action_id: Mapped[str] = mapped_column(String(64), nullable=False)
    action_type: Mapped[str] = mapped_column(String(32), nullable=False)
    source_client_message_id: Mapped[str] = mapped_column(String(128), nullable=False)
    consumed_client_message_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    action_payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    payload_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(
        String(24),
        nullable=False,
        server_default=text("'pending'"),
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("clock_timestamp()"),
    )
