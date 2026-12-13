"""Isolated M2 PR-07 shipment and shipped-order fixtures.

Keeps M1's original 3 orders (ORD-1001, ORD-1002, ORD-2001) and M1 seed assertions
completely intact while providing:
- Multi-event shipment tracking for Customer B's ORD-2001
- Customer A's shipped order ORD-1003 with multi-event shipment tracking
- Helper for Customer A's shipped-but-empty-timeline order (ORD-1004, timeline=[])
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.personas import DEMO_PERSONAS
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.order import Order, OrderItem
from ecommerce_customer_agent.db.models.shipment import Shipment
from ecommerce_customer_agent.db.seed import (
    SeedOrder,
    SeedOrderItem,
    validate_seed_order_totals,
)
from ecommerce_customer_agent.db.session import (
    create_async_db_engine,
    create_session_factory,
)


@dataclass(frozen=True, slots=True)
class SeedShipment:
    """Synthetic shipment tracking fixture bound to an existing order."""

    tracking_no: str
    order_id: str
    carrier: str
    current_status: str
    timeline: tuple[dict[str, Any], ...]
    updated_at: datetime


M2_SHIPMENT_ORDERS: tuple[SeedOrder, ...] = (
    # Customer A — shipped test order with multi-event logistics timeline (ORD-1003)
    SeedOrder(
        order_id="ORD-1003",
        user_id="USER-A",
        status="shipped",
        total_amount=Decimal("799.00"),
        shipping_address=DEMO_PERSONAS["customer_a"].seed_default_address or "",
        delivered_at=None,
        created_at=datetime(2026, 12, 11, 10, 0, 0, tzinfo=UTC),
        items=(
            SeedOrderItem(
                order_item_id="ITEM-1003-1",
                sku_id="SKU-BUDS2-WHT",
                product_id="PROD-AUDIO-B2",
                product_model_snapshot="SONIC-BUDS-2",
                product_name_snapshot="声境 Sonic Buds 2 主动降噪耳机",
                variant_snapshot="云雾白",
                quantity=1,
                unit_price=Decimal("799.00"),
                is_activated=False,
                is_opened=False,
                requires_activation=False,
            ),
        ),
    ),
)

M2_SHIPMENTS: tuple[SeedShipment, ...] = (
    # Customer B — ORD-2001 multi-event in-transit shipment
    SeedShipment(
        tracking_no="XC-20261209-2001",
        order_id="ORD-2001",
        carrier="星辰速运",
        current_status="in_transit",
        timeline=(
            {
                "timestamp": "2026-12-09T16:00:00Z",
                "location": "上海青浦自营仓",
                "status": "picked_up",
                "description": "包裹已完成出库并由星辰速运揽收",
            },
            {
                "timestamp": "2026-12-10T02:30:00Z",
                "location": "华东干线分拨站",
                "status": "in_transit",
                "description": "快件已发往华北转运节点",
            },
            {
                "timestamp": "2026-12-10T18:45:00Z",
                "location": "北京顺义分拨站",
                "status": "in_transit",
                "description": "快件已到达目的地分拨站，等待分派网点",
            },
        ),
        updated_at=datetime(2026, 12, 10, 18, 45, 0, tzinfo=UTC),
    ),
    # Customer A — ORD-1003 multi-event out-for-delivery shipment
    SeedShipment(
        tracking_no="XC-20261211-1003",
        order_id="ORD-1003",
        carrier="星辰速运",
        current_status="out_for_delivery",
        timeline=(
            {
                "timestamp": "2026-12-11T12:15:00Z",
                "location": "上海青浦自营仓",
                "status": "picked_up",
                "description": "包裹已完成出库并由星辰速运揽收",
            },
            {
                "timestamp": "2026-12-11T21:10:00Z",
                "location": "上海浦东分拨站",
                "status": "in_transit",
                "description": "快件已到达浦东分拨站",
            },
            {
                "timestamp": "2026-12-12T01:20:00Z",
                "location": "上海张江配送网点",
                "status": "out_for_delivery",
                "description": "配送员已出发安排投递",
            },
        ),
        updated_at=datetime(2026, 12, 12, 1, 20, 0, tzinfo=UTC),
    ),
)

M2_EMPTY_TIMELINE_ORDER = SeedOrder(
    order_id="ORD-1004",
    user_id="USER-A",
    status="shipped",
    total_amount=Decimal("149.00"),
    shipping_address=DEMO_PERSONAS["customer_a"].seed_default_address or "",
    delivered_at=None,
    created_at=datetime(2026, 12, 12, 4, 0, 0, tzinfo=UTC),
    items=(
        SeedOrderItem(
            order_item_id="ITEM-1004-1",
            sku_id="SKU-CASE-X1-BLK",
            product_id="PROD-ACC-CASE",
            product_model_snapshot="MAG-CASE-X1",
            product_name_snapshot="星辰 Nova X1 Pro 磁吸凯夫拉保护壳",
            variant_snapshot="碳黑磁吸版",
            quantity=1,
            unit_price=Decimal("149.00"),
            is_activated=False,
            is_opened=False,
            requires_activation=False,
        ),
    ),
)

M2_EMPTY_TIMELINE_SHIPMENT = SeedShipment(
    tracking_no="XC-20261212-1004",
    order_id="ORD-1004",
    carrier="星辰速运",
    current_status="pending",
    timeline=(),
    updated_at=datetime(2026, 12, 12, 4, 30, 0, tzinfo=UTC),
)


async def _upsert_seed_order(
    session: AsyncSession,
    cipher: AddressCipher,
    order: SeedOrder,
) -> None:
    encrypted_shipping = cipher.encrypt(order.shipping_address)
    await session.execute(
        pg_insert(Order)
        .values(
            order_id=order.order_id,
            user_id=order.user_id,
            status=order.status,
            total_amount=order.total_amount,
            shipping_address=encrypted_shipping,
            delivered_at=order.delivered_at,
            created_at=order.created_at,
            updated_at=order.created_at,
        )
        .on_conflict_do_update(
            index_elements=[Order.order_id],
            set_={
                "user_id": order.user_id,
                "status": order.status,
                "total_amount": order.total_amount,
                "shipping_address": encrypted_shipping,
                "delivered_at": order.delivered_at,
            },
        )
    )
    for item in order.items:
        await session.execute(
            pg_insert(OrderItem)
            .values(
                order_item_id=item.order_item_id,
                order_id=order.order_id,
                sku_id=item.sku_id,
                product_id=item.product_id,
                product_model_snapshot=item.product_model_snapshot,
                product_name_snapshot=item.product_name_snapshot,
                variant_snapshot=item.variant_snapshot,
                quantity=item.quantity,
                unit_price=item.unit_price,
                is_activated=item.is_activated,
                is_opened=item.is_opened,
                requires_activation=item.requires_activation,
            )
            .on_conflict_do_update(
                index_elements=[OrderItem.order_item_id],
                set_={
                    "quantity": item.quantity,
                    "unit_price": item.unit_price,
                    "is_activated": item.is_activated,
                    "is_opened": item.is_opened,
                    "requires_activation": item.requires_activation,
                },
            )
        )


async def _upsert_seed_shipment(session: AsyncSession, shipment: SeedShipment) -> None:
    await session.execute(
        pg_insert(Shipment)
        .values(
            tracking_no=shipment.tracking_no,
            order_id=shipment.order_id,
            carrier=shipment.carrier,
            current_status=shipment.current_status,
            timeline=list(shipment.timeline),
            updated_at=shipment.updated_at,
        )
        .on_conflict_do_update(
            index_elements=[Shipment.tracking_no],
            set_={
                "order_id": shipment.order_id,
                "carrier": shipment.carrier,
                "current_status": shipment.current_status,
                "timeline": list(shipment.timeline),
                "updated_at": shipment.updated_at,
            },
        )
    )


async def seed_m2_shipment_samples(
    session: AsyncSession,
    cipher: AddressCipher,
) -> dict[str, int]:
    """Idempotently upsert M2 shipped order ORD-1003 and shipment tracking records.

    Requires M1 base users/products/orders (especially ORD-2001) to be seeded first.
    Leaves ORD-1001 unshipped (paid) and does not modify M1 order rows.
    """
    validate_seed_order_totals(M2_SHIPMENT_ORDERS)
    for order in M2_SHIPMENT_ORDERS:
        await _upsert_seed_order(session, cipher, order)
    for shipment in M2_SHIPMENTS:
        await _upsert_seed_shipment(session, shipment)
    await session.commit()
    return {"orders": len(M2_SHIPMENT_ORDERS), "shipments": len(M2_SHIPMENTS)}


async def seed_shipped_empty_timeline_order(
    session: AsyncSession,
    cipher: AddressCipher,
) -> dict[str, int]:
    """Idempotently upsert Customer A's shipped order ORD-1004 with empty timeline ``[]``."""
    validate_seed_order_totals((M2_EMPTY_TIMELINE_ORDER,))
    await _upsert_seed_order(session, cipher, M2_EMPTY_TIMELINE_ORDER)
    await _upsert_seed_shipment(session, M2_EMPTY_TIMELINE_SHIPMENT)
    await session.commit()
    return {"orders": 1, "shipments": 1}


async def run_m2_shipment_seed(settings: Settings | None = None) -> dict[str, int]:
    """Run isolated M2 shipment sample seed against the configured PostgreSQL database."""
    resolved = settings or Settings()
    cipher = AddressCipher.from_settings(resolved)
    engine = create_async_db_engine(resolved)
    try:
        factory = create_session_factory(engine)
        async with factory() as session:
            return await seed_m2_shipment_samples(session, cipher)
    finally:
        await engine.dispose()
