"""Thread execution lease ORM model (SPEC §5.1, §6.2)."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, String, text
from sqlalchemy.orm import Mapped, mapped_column

from ecommerce_customer_agent.db.base import Base

LEASE_OPERATION_TYPES = (
    "chat",
    "approval_resume",
    "compensation_resume",
    "reconcile",
)


class ThreadExecutionLease(Base):
    """Cross-process exclusive execution lease keyed by ``thread_id``."""

    __tablename__ = "thread_execution_leases"
    __table_args__ = (
        CheckConstraint(
            "operation_type IN ('chat', 'approval_resume', 'compensation_resume', 'reconcile')",
            name="operation_type_valid",
        ),
        Index("idx_thread_execution_leases_expires", "lease_expires_at"),
    )

    thread_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("conversations.thread_id"),
        primary_key=True,
    )
    lease_owner: Mapped[str] = mapped_column(String(128), nullable=False)
    lease_token: Mapped[str] = mapped_column(String(64), nullable=False)
    operation_type: Mapped[str] = mapped_column(String(32), nullable=False)
    acquired_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("clock_timestamp()"),
    )
    heartbeat_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("clock_timestamp()"),
    )
    lease_expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
