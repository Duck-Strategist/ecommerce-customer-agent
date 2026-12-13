"""Shipment ORM model for M2 owner-scoped logistics tracking (SPEC §5.1)."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, String, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ecommerce_customer_agent.db.base import Base

if TYPE_CHECKING:
    from ecommerce_customer_agent.db.models.order import Order

SHIPMENT_STATUSES = (
    "pending",
    "in_transit",
    "out_for_delivery",
    "delivered",
    "exception",
)


class Shipment(Base):
    """Order shipment and logistics timeline entity (SPEC §5.1)."""

    __tablename__ = "shipments"
    __table_args__ = (
        CheckConstraint(
            "current_status IN "
            "('pending', 'in_transit', 'out_for_delivery', 'delivered', 'exception')",
            name="current_status_valid",
        ),
        CheckConstraint(
            "jsonb_typeof(timeline) = 'array'",
            name="timeline_is_array",
        ),
    )

    tracking_no: Mapped[str] = mapped_column(String(128), primary_key=True)
    order_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("orders.order_id"),
        nullable=False,
        unique=True,
    )
    carrier: Mapped[str] = mapped_column(String(64), nullable=False)
    current_status: Mapped[str] = mapped_column(String(32), nullable=False)
    timeline: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB,
        nullable=False,
        server_default=text("'[]'::jsonb"),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("clock_timestamp()"),
    )

    order: Mapped[Order] = relationship(back_populates="shipment")
