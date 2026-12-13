"""Additional synthetic catalog records for the isolated M2 evaluation database."""

from dataclasses import asdict
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from ecommerce_customer_agent.db.models.order import Product, ProductSku
from ecommerce_customer_agent.db.seed import SeedProduct, SeedSku

EVAL_PRODUCTS = (
    SeedProduct(
        "PROD-AUDIO-B2L",
        "SONIC-BUDS-2-LITE",
        "声境 Sonic Buds 2 Lite 耳机",
        "audio",
        {"anc_db": 32, "battery_hours": 28, "bluetooth": "5.3"},
    ),
    SeedProduct(
        "PROD-LAPTOP-A16",
        "AERO-BOOK-16",
        "极光 AeroBook 16 创作笔记本",
        "laptop",
        {"cpu": "Ultra 9", "ram_gb": 64, "ssd_tb": 2, "weight_g": 1900},
    ),
    SeedProduct(
        "PROD-ARC-65",
        "ARC-PD-65",
        "弧光 Arc 双口旅行充电器",
        "accessory",
        {"charging_w": 65, "weight_g": 118},
    ),
    SeedProduct(
        "PROD-ARC-100",
        "ARC-PD-100",
        "弧光 Arc 三口桌面充电器",
        "accessory",
        {"charging_w": 100, "weight_g": 205},
    ),
)

EVAL_SKUS = (
    SeedSku("SKU-B2L-WHT", "PROD-AUDIO-B2L", "云雾白", Decimal("399.00"), 16),
    SeedSku("SKU-B2L-BLU", "PROD-AUDIO-B2L", "海盐蓝", Decimal("399.00"), 0),
    SeedSku("SKU-A16-GRY", "PROD-LAPTOP-A16", "岩灰 64GB+2TB", Decimal("9599.00"), 6),
    SeedSku("SKU-A16-SLV", "PROD-LAPTOP-A16", "月银 64GB+2TB", Decimal("9699.00"), 3),
    SeedSku("SKU-ARC65-WHT", "PROD-ARC-65", "白色标准版", Decimal("169.00"), 40),
    SeedSku("SKU-ARC65-BLK", "PROD-ARC-65", "黑色含线版", Decimal("199.00"), 11),
    SeedSku("SKU-ARC100-WHT", "PROD-ARC-100", "白色标准版", Decimal("269.00"), 0),
    SeedSku("SKU-ARC100-BLK", "PROD-ARC-100", "黑色含线版", Decimal("299.00"), 7),
)


async def seed_m2_eval_samples(session: AsyncSession) -> dict[str, int]:
    """Insert only the extension. Reject divergent existing rows without resetting them."""
    for product in EVAL_PRODUCTS:
        await session.execute(insert(Product).values(**asdict(product)).on_conflict_do_nothing())
    for sku in EVAL_SKUS:
        await session.execute(insert(ProductSku).values(**asdict(sku)).on_conflict_do_nothing())

    products = (
        await session.scalars(
            select(Product)
            .where(Product.product_id.in_([p.product_id for p in EVAL_PRODUCTS]))
            .execution_options(populate_existing=True)
        )
    ).all()
    skus = (
        await session.scalars(
            select(ProductSku)
            .where(ProductSku.sku_id.in_([s.sku_id for s in EVAL_SKUS]))
            .execution_options(populate_existing=True)
        )
    ).all()
    actual = {
        p.product_id: SeedProduct(p.product_id, p.model_code, p.name, p.category, p.specs)
        for p in products
    }
    variants = {
        s.sku_id: SeedSku(s.sku_id, s.product_id, s.variant_name, s.price, s.stock_qty)
        for s in skus
    }
    if actual != {p.product_id: p for p in EVAL_PRODUCTS} or variants != {
        s.sku_id: s for s in EVAL_SKUS
    }:
        raise ValueError("M2 evaluation catalog conflicts with existing records")
    return {"products": len(products), "skus": len(skus)}
