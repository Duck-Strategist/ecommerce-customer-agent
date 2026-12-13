"""Read-only product catalog and owner-scoped customer context repositories (SPEC §3.1, §4.1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ecommerce_customer_agent.db.models.order import Order, OrderItem, Product, ProductSku
from ecommerce_customer_agent.db.models.user import User


@dataclass(frozen=True, slots=True)
class CustomerProfileRow:
    """Minimal non-PII customer profile projection for context snapshots."""

    user_id: str
    tier: str


@dataclass(frozen=True, slots=True)
class PurchasedItemRow:
    """Minimal non-PII historical order item projection for context snapshots."""

    order_id: str
    order_status: str
    order_created_at: datetime
    order_item_id: str
    sku_id: str
    product_id: str
    product_model_snapshot: str
    product_name_snapshot: str
    variant_snapshot: str
    quantity: int


class ProductRepository:
    """Read-only repository for real-time ``products`` and ``product_skus`` queries.

    Uses ``populate_existing=True`` on queries so updated catalog prices or stock
    quantities are always read fresh from PostgreSQL rather than stale identity-map
    state. Never queries unlaunched M2/M3 tables.
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def list_all_products(self) -> list[Product]:
        """Return all catalog products with their SKUs ordered deterministically."""
        stmt = (
            select(Product)
            .options(selectinload(Product.skus))
            .order_by(Product.model_code.asc(), Product.product_id.asc())
            .execution_options(populate_existing=True)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_product_by_model_code(self, *, model_code: str) -> Product | None:
        """Return a product matching ``model_code`` (case-insensitive) with its SKUs."""
        stmt = (
            select(Product)
            .where(func.upper(Product.model_code) == model_code.strip().upper())
            .options(selectinload(Product.skus))
            .execution_options(populate_existing=True)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_product_by_id(self, *, product_id: str) -> Product | None:
        """Return a product matching ``product_id`` with its SKUs."""
        stmt = (
            select(Product)
            .where(Product.product_id == product_id.strip())
            .options(selectinload(Product.skus))
            .execution_options(populate_existing=True)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_products_by_model_codes(self, *, model_codes: Sequence[str]) -> list[Product]:
        """Return products matching any of ``model_codes`` (case-insensitive) with SKUs."""
        normalized = [code.strip().upper() for code in model_codes if code.strip()]
        if not normalized:
            return []
        stmt = (
            select(Product)
            .where(func.upper(Product.model_code).in_(normalized))
            .options(selectinload(Product.skus))
            .order_by(Product.model_code.asc(), Product.product_id.asc())
            .execution_options(populate_existing=True)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_sku_with_product(self, *, sku_id: str) -> ProductSku | None:
        """Fetch real-time SKU stock and price along with its parent product."""
        stmt = (
            select(ProductSku)
            .where(func.upper(ProductSku.sku_id) == sku_id.strip().upper())
            .options(selectinload(ProductSku.product))
            .execution_options(populate_existing=True)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()


class CustomerContextRepository:
    """Owner-scoped read-only repository for customer context snapshots.

    Explicitly projects only non-PII columns from ``users``, ``orders``, and
    ``order_items`` (never selects ``default_address`` or ``shipping_address``),
    and strictly filters by ``user_id``. Never queries unlaunched M2/M3 tables.
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_user_profile(self, *, user_id: str) -> CustomerProfileRow | None:
        """Return the customer's membership tier without loading PII columns."""
        stmt = select(User.user_id, User.tier).where(User.user_id == user_id)
        result = await self._session.execute(stmt)
        row = result.one_or_none()
        if row is None:
            return None
        return CustomerProfileRow(user_id=row.user_id, tier=row.tier)

    async def list_purchased_items_for_user(self, *, user_id: str) -> list[PurchasedItemRow]:
        """Return historically purchased items for ``user_id`` ordered newest first."""
        stmt = (
            select(
                Order.order_id,
                Order.status,
                Order.created_at,
                OrderItem.order_item_id,
                OrderItem.sku_id,
                OrderItem.product_id,
                OrderItem.product_model_snapshot,
                OrderItem.product_name_snapshot,
                OrderItem.variant_snapshot,
                OrderItem.quantity,
            )
            .join(OrderItem, OrderItem.order_id == Order.order_id)
            .where(Order.user_id == user_id)
            .order_by(
                Order.created_at.desc(),
                Order.order_id.asc(),
                OrderItem.order_item_id.asc(),
            )
        )
        result = await self._session.execute(stmt)
        return [
            PurchasedItemRow(
                order_id=row.order_id,
                order_status=row.status,
                order_created_at=row.created_at,
                order_item_id=row.order_item_id,
                sku_id=row.sku_id,
                product_id=row.product_id,
                product_model_snapshot=row.product_model_snapshot,
                product_name_snapshot=row.product_name_snapshot,
                variant_snapshot=row.variant_snapshot,
                quantity=row.quantity,
            )
            for row in result.all()
        ]
