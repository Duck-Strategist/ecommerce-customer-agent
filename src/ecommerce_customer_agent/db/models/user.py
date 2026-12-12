"""User ORM model (SPEC §5.1)."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, String, Text, text
from sqlalchemy.orm import Mapped, mapped_column

from ecommerce_customer_agent.db.base import Base

USER_TIERS = ("standard", "vip")


class User(Base):
    """Synthetic customer profile persisted in PostgreSQL.

    ``default_address`` stores Fernet-encrypted ciphertext (``enc:v1:...``),
    never plaintext, and is only decrypted inside authorized fulfillment services.
    """

    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint(
            "tier IN ('standard', 'vip')",
            name="tier_valid",
        ),
    )

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    tier: Mapped[str] = mapped_column(String(32), nullable=False)
    default_address: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("clock_timestamp()"),
    )
