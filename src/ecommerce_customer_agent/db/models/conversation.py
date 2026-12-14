"""Conversation and Message ORM models (SPEC §5.1, M1 scope)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, String, Text, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ecommerce_customer_agent.db.base import Base

CONVERSATION_STATUSES = ("active", "awaiting_approval", "handoff", "closed")
MESSAGE_ROLES = ("user", "assistant", "agent_human", "system")
TURN_STATUSES = ("running", "completed", "retryable", "failed")
RISK_LEVELS = ("low", "high")


class Conversation(Base):
    """Customer conversation mapped 1:1 to a LangGraph checkpoint thread_id."""

    __tablename__ = "conversations"
    __table_args__ = (
        CheckConstraint(
            "status IN ('active', 'awaiting_approval', 'handoff', 'closed')",
            name="status_valid",
        ),
        Index("idx_conversations_user_updated", "user_id", text("updated_at DESC")),
    )

    conversation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    thread_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    user_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("users.user_id"),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        server_default=text("'active'"),
    )
    active_pending_approval_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey(
            "approval_requests.approval_id",
            name="fk_conversations_active_pending_approval_id_approval_requests",
            use_alter=True,
        ),
        nullable=True,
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

    messages: Mapped[list[Message]] = relationship(
        back_populates="conversation",
        order_by="(Message.created_at, Message.message_id)",
    )


class Message(Base):
    """Sanitized business chat message persisted independently of LangGraph checkpoints."""

    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint(
            "role IN ('user', 'assistant', 'agent_human', 'system')",
            name="role_valid",
        ),
        CheckConstraint(
            "risk_level IS NULL OR risk_level IN ('low', 'high')",
            name="risk_level_valid",
        ),
        CheckConstraint(
            "(role = 'user' AND turn_status IN ('running', 'completed', 'retryable', 'failed')) "
            "OR (role <> 'user' AND turn_status IS NULL)",
            name="turn_status_role_valid",
        ),
        Index(
            "uq_messages_turn_role",
            "conversation_id",
            "client_message_id",
            "role",
            unique=True,
            postgresql_where=text(
                "client_message_id IS NOT NULL AND role IN ('user', 'assistant')"
            ),
        ),
        Index(
            "idx_messages_conv_history",
            "conversation_id",
            "created_at",
            "message_id",
        ),
    )

    message_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("conversations.conversation_id"),
        nullable=False,
    )
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    risk_level: Mapped[str | None] = mapped_column(String(16), nullable=True)
    tool_summary: Mapped[dict[str, Any] | list[Any] | None] = mapped_column(
        JSONB,
        nullable=True,
    )
    citations: Mapped[list[dict[str, Any]] | None] = mapped_column(
        JSONB,
        nullable=True,
    )
    trace_id: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(160), nullable=False, unique=True)
    client_message_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    request_digest: Mapped[str | None] = mapped_column(String(128), nullable=True)
    turn_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    result_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("clock_timestamp()"),
    )

    conversation: Mapped[Conversation] = relationship(back_populates="messages")
