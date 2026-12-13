"""Product, SKU, Order, and OrderItem ORM models (SPEC §5.1)."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ecommerce_customer_agent.db.base import Base

if TYPE_CHECKING:
    from ecommerce_customer_agent.db.models.shipment import Shipment

PRODUCT_CATEGORIES = ("phone", "audio", "laptop", "accessory")
ORDER_STATUSES = ("pending", "paid", "shipped", "delivered", "completed", "cancelled")


class Product(Base):
    """3C product catalog entity."""

    __tablename__ = "products"
    __table_args__ = (
        CheckConstraint(
            "category IN ('phone', 'audio', 'laptop', 'accessory')",
            name="category_valid",
        ),
    )

    product_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_code: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    category: Mapped[str] = mapped_column(String(32), nullable=False)
    specs: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        server_default=text("'{}'::jsonb"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("clock_timestamp()"),
    )

    skus: Mapped[list[ProductSku]] = relationship(back_populates="product")


class ProductSku(Base):
    """Concrete purchasable SKU under a 3C product."""

    __tablename__ = "product_skus"
    __table_args__ = (
        CheckConstraint("price >= 0", name="price_non_negative"),
        CheckConstraint("stock_qty >= 0", name="stock_qty_non_negative"),
    )

    sku_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    product_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("products.product_id"),
        nullable=False,
    )
    variant_name: Mapped[str] = mapped_column(String(200), nullable=False)
    price: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False)
    stock_qty: Mapped[int] = mapped_column(Integer, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("clock_timestamp()"),
    )

    product: Mapped[Product] = relationship(back_populates="skus")


class Order(Base):
    """Customer order entity with encrypted restricted shipping address."""

    __tablename__ = "orders"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'paid', 'shipped', 'delivered', 'completed', 'cancelled')",
            name="status_valid",
        ),
        CheckConstraint("total_amount >= 0", name="total_amount_non_negative"),
        Index("idx_orders_user_created", "user_id", text("created_at DESC")),
    )

    order_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("users.user_id"),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    total_amount: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False)
    shipping_address: Mapped[str] = mapped_column(Text, nullable=False)
    delivered_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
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

    items: Mapped[list[OrderItem]] = relationship(
        back_populates="order",
        order_by="OrderItem.order_item_id",
    )
    shipment: Mapped[Shipment | None] = relationship(
        back_populates="order",
        uselist=False,
    )


class OrderItem(Base):
    """Line item belonging to an order (SPEC §5.1, §5.3)."""

    __tablename__ = "order_items"
    __table_args__ = (
        CheckConstraint("quantity > 0", name="quantity_positive"),
        CheckConstraint("unit_price >= 0", name="unit_price_non_negative"),
        CheckConstraint(
            "(NOT requires_activation) OR (quantity = 1)",
            name="activation_requires_single_quantity",
        ),
        CheckConstraint(
            "(NOT is_activated) OR is_opened",
            name="activated_requires_opened",
        ),
        Index("idx_order_items_order_id", "order_id"),
    )

    order_item_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    order_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("orders.order_id"),
        nullable=False,
    )
    sku_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("product_skus.sku_id"),
        nullable=False,
    )
    product_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("products.product_id"),
        nullable=False,
    )
    product_model_snapshot: Mapped[str] = mapped_column(String(64), nullable=False)
    product_name_snapshot: Mapped[str] = mapped_column(String(200), nullable=False)
    variant_snapshot: Mapped[str] = mapped_column(String(200), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_price: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False)
    is_activated: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default=text("false"),
    )
    is_opened: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default=text("false"),
    )
    requires_activation: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default=text("false"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("clock_timestamp()"),
    )

    order: Mapped[Order] = relationship(back_populates="items")
