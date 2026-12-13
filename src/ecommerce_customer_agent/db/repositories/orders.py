"""Owner-scoped order repository (M1 orders/items + optional M2 shipments)."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ecommerce_customer_agent.db.models.order import Order


class OrderRepository:
    """Read-only owner-scoped order queries.

    Every query binds ``Order.user_id == user_id`` so callers can never read
    orders belonging to another customer. Never queries ``shipments`` unless
    ``include_shipment=True``, and never queries unmigrated M3 tables.
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def list_by_user(
        self,
        *,
        user_id: str,
        include_shipment: bool = False,
    ) -> list[Order]:
        """Return all orders owned by ``user_id`` ordered newest first.

        When ``include_shipment=True``, batch-loads ``Order.shipment`` via
        ``selectinload`` to avoid N+1 queries while preserving deterministic
        order and line-item ordering.
        """
        options = [selectinload(Order.items)]
        if include_shipment:
            options.append(selectinload(Order.shipment))
        stmt = (
            select(Order)
            .where(Order.user_id == user_id)
            .options(*options)
            .order_by(Order.created_at.desc(), Order.order_id.asc())
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_id_for_user(
        self,
        *,
        user_id: str,
        order_id: str,
        include_shipment: bool = False,
    ) -> Order | None:
        """Return a single order if and only if it belongs to ``user_id``."""
        options = [selectinload(Order.items)]
        if include_shipment:
            options.append(selectinload(Order.shipment))
        stmt = (
            select(Order)
            .where(Order.order_id == order_id, Order.user_id == user_id)
            .options(*options)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()
