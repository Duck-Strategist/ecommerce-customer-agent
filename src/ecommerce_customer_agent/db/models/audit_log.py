"""Audit log ORM model (SPEC §5.1)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import CheckConstraint, DateTime, Index, String, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from ecommerce_customer_agent.db.base import Base

AUDIT_ACTOR_TYPES = ("user", "reviewer", "system", "agent")


class AuditLog(Base):
    """Append-only business audit trail persisted in PostgreSQL."""

    __tablename__ = "audit_logs"
    __table_args__ = (
        CheckConstraint(
            "actor_type IN ('user', 'reviewer', 'system', 'agent')",
            name="actor_type_valid",
        ),
        Index(
            "idx_audit_logs_resource_created",
            "resource_type",
            "resource_id",
            text("created_at DESC"),
        ),
        Index("idx_audit_logs_trace_id", "trace_id"),
    )

    audit_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    actor_type: Mapped[str] = mapped_column(String(32), nullable=False)
    actor_id: Mapped[str] = mapped_column(String(64), nullable=False)
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[str] = mapped_column(String(64), nullable=False)
    trace_id: Mapped[str] = mapped_column(String(64), nullable=False)
    detail: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        server_default=text("'{}'::jsonb"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("clock_timestamp()"),
    )
