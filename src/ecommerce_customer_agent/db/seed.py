"""Idempotent M1 seed routines (users, 3C catalog, SKUs, and customer orders)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.personas import DEMO_PERSONAS, get_customer_personas
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.order import Order, OrderItem, Product, ProductSku
from ecommerce_customer_agent.db.models.user import User
from ecommerce_customer_agent.db.session import (
    create_async_db_engine,
    create_session_factory,
)


@dataclass(frozen=True, slots=True)
class SeedProduct:
    product_id: str
    model_code: str
    name: str
    category: str
    specs: dict[str, Any]


@dataclass(frozen=True, slots=True)
class SeedSku:
    sku_id: str
    product_id: str
    variant_name: str
    price: Decimal
    stock_qty: int


@dataclass(frozen=True, slots=True)
class SeedOrderItem:
    order_item_id: str
    sku_id: str
    product_id: str
    product_model_snapshot: str
    product_name_snapshot: str
    variant_snapshot: str
    quantity: int
    unit_price: Decimal
    is_activated: bool
    is_opened: bool
    requires_activation: bool


@dataclass(frozen=True, slots=True)
class SeedOrder:
    order_id: str
    user_id: str
    status: str
    total_amount: Decimal
    shipping_address: str
    delivered_at: datetime | None
    created_at: datetime
    items: tuple[SeedOrderItem, ...]


SEED_PRODUCTS: tuple[SeedProduct, ...] = (
    SeedProduct(
        product_id="PROD-PHONE-X1",
        model_code="NOVA-X1-PRO",
        name="星辰 Nova X1 Pro 5G 智能手机",
        category="phone",
        specs={"chip": "Snapdragon 8 Gen 4", "battery_mah": 5500, "screen": "6.78 OLED"},
    ),
    SeedProduct(
        product_id="PROD-AUDIO-B2",
        model_code="SONIC-BUDS-2",
        name="声境 Sonic Buds 2 主动降噪耳机",
        category="audio",
        specs={"anc_db": 48, "battery_hours": 36, "bluetooth": "5.4"},
    ),
    SeedProduct(
        product_id="PROD-LAPTOP-A14",
        model_code="AERO-BOOK-14",
        name="极光 AeroBook 14 轻薄笔记本",
        category="laptop",
        specs={"cpu": "Ultra 7", "ram_gb": 32, "ssd_tb": 1},
    ),
    SeedProduct(
        product_id="PROD-ACC-CASE",
        model_code="MAG-CASE-X1",
        name="星辰 Nova X1 Pro 磁吸凯夫拉保护壳",
        category="accessory",
        specs={"material": "aramid_fiber", "magsafe": True},
    ),
)

SEED_SKUS: tuple[SeedSku, ...] = (
    SeedSku(
        sku_id="SKU-X1-256-BLK",
        product_id="PROD-PHONE-X1",
        variant_name="曜石黑 12GB+256GB",
        price=Decimal("4299.00"),
        stock_qty=35,
    ),
    SeedSku(
        sku_id="SKU-X1-512-SLV",
        product_id="PROD-PHONE-X1",
        variant_name="钛空银 16GB+512GB",
        price=Decimal("4999.00"),
        stock_qty=20,
    ),
    SeedSku(
        sku_id="SKU-BUDS2-WHT",
        product_id="PROD-AUDIO-B2",
        variant_name="云雾白",
        price=Decimal("799.00"),
        stock_qty=80,
    ),
    SeedSku(
        sku_id="SKU-AERO14-32G",
        product_id="PROD-LAPTOP-A14",
        variant_name="深空灰 32GB+1TB",
        price=Decimal("6999.00"),
        stock_qty=12,
    ),
    SeedSku(
        sku_id="SKU-CASE-X1-BLK",
        product_id="PROD-ACC-CASE",
        variant_name="碳黑磁吸版",
        price=Decimal("149.00"),
        stock_qty=150,
    ),
)

SEED_ORDERS: tuple[SeedOrder, ...] = (
    # Customer A — paid multi-item order (activatable device + accessory)
    SeedOrder(
        order_id="ORD-1001",
        user_id="USER-A",
        status="paid",
        total_amount=Decimal("4597.00"),
        shipping_address=DEMO_PERSONAS["customer_a"].seed_default_address or "",
        delivered_at=None,
        created_at=datetime(2026, 12, 10, 8, 30, 0, tzinfo=UTC),
        items=(
            SeedOrderItem(
                order_item_id="ITEM-1001-1",
                sku_id="SKU-X1-256-BLK",
                product_id="PROD-PHONE-X1",
                product_model_snapshot="NOVA-X1-PRO",
                product_name_snapshot="星辰 Nova X1 Pro 5G 智能手机",
                variant_snapshot="曜石黑 12GB+256GB",
                quantity=1,
                unit_price=Decimal("4299.00"),
                is_activated=False,
                is_opened=False,
                requires_activation=True,
            ),
            SeedOrderItem(
                order_item_id="ITEM-1001-2",
                sku_id="SKU-CASE-X1-BLK",
                product_id="PROD-ACC-CASE",
                product_model_snapshot="MAG-CASE-X1",
                product_name_snapshot="星辰 Nova X1 Pro 磁吸凯夫拉保护壳",
                variant_snapshot="碳黑磁吸版",
                quantity=2,
                unit_price=Decimal("149.00"),
                is_activated=False,
                is_opened=False,
                requires_activation=False,
            ),
        ),
    ),
    # Customer A — delivered order with 2 independent activatable devices (1 activated, 1 unopened)
    SeedOrder(
        order_id="ORD-1002",
        user_id="USER-A",
        status="delivered",
        total_amount=Decimal("9298.00"),
        shipping_address=DEMO_PERSONAS["customer_a"].seed_default_address or "",
        delivered_at=datetime(2026, 12, 5, 11, 20, 0, tzinfo=UTC),
        created_at=datetime(2026, 12, 2, 6, 0, 0, tzinfo=UTC),
        items=(
            SeedOrderItem(
                order_item_id="ITEM-1002-1",
                sku_id="SKU-X1-256-BLK",
                product_id="PROD-PHONE-X1",
                product_model_snapshot="NOVA-X1-PRO",
                product_name_snapshot="星辰 Nova X1 Pro 5G 智能手机",
                variant_snapshot="曜石黑 12GB+256GB",
                quantity=1,
                unit_price=Decimal("4299.00"),
                is_activated=True,
                is_opened=True,
                requires_activation=True,
            ),
            SeedOrderItem(
                order_item_id="ITEM-1002-2",
                sku_id="SKU-X1-512-SLV",
                product_id="PROD-PHONE-X1",
                product_model_snapshot="NOVA-X1-PRO",
                product_name_snapshot="星辰 Nova X1 Pro 5G 智能手机",
                variant_snapshot="钛空银 16GB+512GB",
                quantity=1,
                unit_price=Decimal("4999.00"),
                is_activated=False,
                is_opened=False,
                requires_activation=True,
            ),
        ),
    ),
    # Customer B — shipped order with laptop + ANC earbuds (for IDOR & cross-user isolation tests)
    SeedOrder(
        order_id="ORD-2001",
        user_id="USER-B",
        status="shipped",
        total_amount=Decimal("7798.00"),
        shipping_address=DEMO_PERSONAS["customer_b"].seed_default_address or "",
        delivered_at=None,
        created_at=datetime(2026, 12, 9, 14, 15, 0, tzinfo=UTC),
        items=(
            SeedOrderItem(
                order_item_id="ITEM-2001-1",
                sku_id="SKU-AERO14-32G",
                product_id="PROD-LAPTOP-A14",
                product_model_snapshot="AERO-BOOK-14",
                product_name_snapshot="极光 AeroBook 14 轻薄笔记本",
                variant_snapshot="深空灰 32GB+1TB",
                quantity=1,
                unit_price=Decimal("6999.00"),
                is_activated=False,
                is_opened=False,
                requires_activation=True,
            ),
            SeedOrderItem(
                order_item_id="ITEM-2001-2",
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


def validate_seed_order_totals(orders: tuple[SeedOrder, ...] = SEED_ORDERS) -> None:
    """Assert every seed order's total_amount equals the exact sum of its line items."""
    for order in orders:
        computed = sum(
            (item.unit_price * item.quantity for item in order.items),
            start=Decimal("0.00"),
        )
        if computed != order.total_amount:
            raise ValueError(
                f"Seed order {order.order_id} total_amount mismatch: "
                f"{order.total_amount} != {computed}"
            )


async def seed_users(session: AsyncSession, cipher: AddressCipher) -> int:
    """Idempotently upsert synthetic customer A and B with encrypted addresses."""
    customers = get_customer_personas()
    for persona in customers:
        if persona.tier is None or persona.seed_default_address is None:
            raise ValueError(f"Customer persona {persona.persona_id!r} missing tier or address")

        encrypted_address = cipher.encrypt(persona.seed_default_address)
        stmt = (
            pg_insert(User)
            .values(
                user_id=persona.user_id,
                name=persona.display_name,
                tier=persona.tier,
                default_address=encrypted_address,
            )
            .on_conflict_do_update(
                index_elements=[User.user_id],
                set_={
                    "name": persona.display_name,
                    "tier": persona.tier,
                    "default_address": encrypted_address,
                },
            )
        )
        await session.execute(stmt)

    await session.commit()
    return len(customers)


async def seed_orders(session: AsyncSession, cipher: AddressCipher) -> int:
    """Idempotently upsert synthetic 3C products, SKUs, orders, and order items."""
    validate_seed_order_totals()

    for prod in SEED_PRODUCTS:
        await session.execute(
            pg_insert(Product)
            .values(
                product_id=prod.product_id,
                model_code=prod.model_code,
                name=prod.name,
                category=prod.category,
                specs=prod.specs,
            )
            .on_conflict_do_update(
                index_elements=[Product.product_id],
                set_={
                    "model_code": prod.model_code,
                    "name": prod.name,
                    "category": prod.category,
                    "specs": prod.specs,
                },
            )
        )

    for sku in SEED_SKUS:
        await session.execute(
            pg_insert(ProductSku)
            .values(
                sku_id=sku.sku_id,
                product_id=sku.product_id,
                variant_name=sku.variant_name,
                price=sku.price,
                stock_qty=sku.stock_qty,
            )
            .on_conflict_do_update(
                index_elements=[ProductSku.sku_id],
                set_={
                    "variant_name": sku.variant_name,
                    "price": sku.price,
                    "stock_qty": sku.stock_qty,
                },
            )
        )

    for order in SEED_ORDERS:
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

    await session.commit()
    return len(SEED_ORDERS)


async def seed_all_m1(session: AsyncSession, cipher: AddressCipher) -> dict[str, int]:
    """Run all idempotent M1 seeds in dependency order."""
    users_count = await seed_users(session, cipher)
    orders_count = await seed_orders(session, cipher)
    return {"users": users_count, "orders": orders_count}


async def run_seed(settings: Settings | None = None) -> dict[str, int]:
    """Run idempotent M1 seeds against the configured PostgreSQL database."""
    resolved = settings or Settings()
    cipher = AddressCipher.from_settings(resolved)
    engine = create_async_db_engine(resolved)
    try:
        factory = create_session_factory(engine)
        async with factory() as session:
            return await seed_all_m1(session, cipher)
    finally:
        await engine.dispose()
