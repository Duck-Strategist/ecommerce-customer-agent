"""Isolated M2 PR-01 catalog sample fixtures (comparable phone, out-of-stock SKU, price change).

Keeps M1's original 3 orders (ORD-1001, ORD-1002, ORD-2001) and M1 seed products/SKUs
completely intact while providing isolated M2 presales catalog comparison, out-of-stock,
and catalog price-change scenarios.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy import text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.order import Product, ProductSku
from ecommerce_customer_agent.db.seed import SeedProduct, SeedSku
from ecommerce_customer_agent.db.session import (
    create_async_db_engine,
    create_session_factory,
)


@dataclass(frozen=True, slots=True)
class PriceChangeScenario:
    """Isolated catalog price-change scenario that must not alter historical orders."""

    sku_id: str
    original_price: Decimal
    new_price: Decimal
    affected_historical_order_ids: tuple[str, ...]


M2_CATALOG_PRODUCTS: tuple[SeedProduct, ...] = (
    # Comparable 5G smartphone model to NOVA-X1-PRO (shares chip/battery_mah/screen, adds weight_g)
    SeedProduct(
        product_id="PROD-PHONE-X2",
        model_code="NOVA-X1-AIR",
        name="星辰 Nova X1 Air 5G 轻薄手机",
        category="phone",
        specs={
            "chip": "Snapdragon 8s Gen 3",
            "battery_mah": 5000,
            "screen": "6.67 OLED",
            "weight_g": 178,
        },
    ),
)

M2_CATALOG_SKUS: tuple[SeedSku, ...] = (
    # Two capacity SKUs for NOVA-X1-AIR (preserving 256GB/512GB contrast + out-of-stock SKU)
    SeedSku(
        sku_id="SKU-X1A-256-WHT",
        product_id="PROD-PHONE-X2",
        variant_name="冰川白 12GB+256GB",
        price=Decimal("3299.00"),
        stock_qty=25,
    ),
    SeedSku(
        sku_id="SKU-X1A-512-GRN",
        product_id="PROD-PHONE-X2",
        variant_name="松林绿 16GB+512GB",
        price=Decimal("3799.00"),
        stock_qty=0,
    ),
)

M2_PRICE_CHANGE_SCENARIO = PriceChangeScenario(
    sku_id="SKU-X1-256-BLK",
    original_price=Decimal("4299.00"),
    new_price=Decimal("3999.00"),
    affected_historical_order_ids=("ORD-1001", "ORD-1002"),
)


async def seed_m2_catalog_samples(session: AsyncSession) -> dict[str, int]:
    """Idempotently upsert isolated M2 catalog sample products and SKUs.

    Does not touch M1 orders (ORD-1001, ORD-1002, ORD-2001) or users.
    """
    for prod in M2_CATALOG_PRODUCTS:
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

    for sku in M2_CATALOG_SKUS:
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

    await session.commit()
    return {"products": len(M2_CATALOG_PRODUCTS), "skus": len(M2_CATALOG_SKUS)}


async def apply_catalog_price_change(
    session: AsyncSession,
    *,
    sku_id: str,
    new_price: Decimal,
) -> None:
    """Update catalog SKU price in PostgreSQL without altering historical order items."""
    quantized = new_price.quantize(Decimal("0.01"))
    if quantized < Decimal("0.00"):
        raise ValueError("Catalog SKU price must be non-negative")
    await session.execute(
        update(ProductSku)
        .where(ProductSku.sku_id == sku_id)
        .values(price=quantized, updated_at=text("clock_timestamp()"))
    )
    await session.commit()


async def apply_catalog_stock_change(
    session: AsyncSession,
    *,
    sku_id: str,
    new_stock_qty: int,
) -> None:
    """Update real-time SKU stock quantity in PostgreSQL."""
    if new_stock_qty < 0:
        raise ValueError("Catalog SKU stock_qty must be non-negative")
    await session.execute(
        update(ProductSku)
        .where(ProductSku.sku_id == sku_id)
        .values(stock_qty=new_stock_qty, updated_at=text("clock_timestamp()"))
    )
    await session.commit()


async def run_m2_catalog_seed(settings: Settings | None = None) -> dict[str, int]:
    """Run isolated M2 catalog sample seed against the configured PostgreSQL database."""
    resolved = settings or Settings()
    engine = create_async_db_engine(resolved)
    try:
        factory = create_session_factory(engine)
        async with factory() as session:
            return await seed_m2_catalog_samples(session)
    finally:
        await engine.dispose()
