"""Verify M2 labels against PG, including history after a catalog price change."""

import json
from decimal import Decimal

import pytest
from evals.runners.m2_cases import CASE_SCHEMA, Clarification, Comparison, Spec, Stock
from evals.runners.m2_preflight import DATA
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.m2_catalog_seed import (
    M2_PRICE_CHANGE_SCENARIO,
    apply_catalog_price_change,
    seed_m2_catalog_samples,
)
from ecommerce_customer_agent.db.m2_eval_seed import seed_m2_eval_samples
from ecommerce_customer_agent.db.seed import seed_all_m1


async def _verify_labels(session: AsyncSession) -> None:
    rows = await session.execute(text("SELECT model_code, specs FROM products"))
    products = {row.model_code: row.specs for row in rows}
    for line in (DATA / "catalog.jsonl").read_bytes().splitlines():
        case = CASE_SCHEMA.validate_python(json.loads(line))
        if isinstance(case, (Spec, Comparison)):
            for model, specs in case.facts.items():
                assert model in products
                assert {k: products[model].get(k) for k in specs} == specs
        elif isinstance(case, Clarification):
            matches = await session.scalars(
                text(
                    "SELECT model_code FROM products WHERE replace(lower(model_code), '-', '') "
                    "LIKE replace(lower(:prefix), ' ', '') || '%'"
                ),
                {"prefix": case.args.query},
            )
            assert set(matches) == set(case.candidates)
        else:
            assert isinstance(case, Stock)
            if case.scenario == "price_change":
                change = M2_PRICE_CHANGE_SCENARIO
                await apply_catalog_price_change(
                    session, sku_id=change.sku_id, new_price=change.new_price
                )
                history = await session.execute(
                    text(
                        "SELECT order_id, unit_price FROM order_items "
                        "WHERE sku_id=:sku ORDER BY order_id"
                    ),
                    {"sku": case.args.sku_id},
                )
                assert case.historical_price is not None
                assert history.all() == [
                    (order_id, Decimal(case.historical_price))
                    for order_id in change.affected_historical_order_ids
                ]
            sku = (
                await session.execute(
                    text("SELECT price, stock_qty FROM product_skus WHERE sku_id=:sku"),
                    {"sku": case.args.sku_id},
                )
            ).one()
            assert sku == (Decimal(case.price), case.stock_qty)


async def test_eval_catalog_idempotence_and_sql_facts(
    app_db_engine: AsyncEngine, test_settings: Settings
) -> None:
    # Existing baseline helpers commit. Savepoints keep even those commits local to this test.
    async with app_db_engine.connect() as conn:
        await conn.begin()
        try:
            async with AsyncSession(bind=conn, join_transaction_mode="create_savepoint") as session:
                await seed_all_m1(session, AddressCipher.from_settings(test_settings))
                await seed_m2_catalog_samples(session)
                orders = text(
                    "SELECT order_id,user_id,status,total_amount FROM orders ORDER BY order_id"
                )
                items = text(
                    "SELECT order_item_id,sku_id,quantity,unit_price "
                    "FROM order_items ORDER BY order_item_id"
                )
                original_orders = (await session.execute(orders)).all()
                original_items = (await session.execute(items)).all()
                assert len(original_orders) == 3
                assert len(original_items) == 6
                assert await seed_m2_eval_samples(session) == {"products": 4, "skus": 8}
                await session.commit()
                catalog = text(
                    "SELECT p.product_id,p.model_code,p.name,p.specs,s.sku_id,s.variant_name,"
                    "s.price,s.stock_qty FROM products p JOIN product_skus s "
                    "ON s.product_id=p.product_id ORDER BY s.sku_id"
                )
                first = (await session.execute(catalog)).all()
                assert len({row.product_id for row in first}) == 9
                assert len({row.sku_id for row in first}) == 15
                assert await seed_m2_eval_samples(session) == {"products": 4, "skus": 8}
                assert (await session.execute(catalog)).all() == first
                await _verify_labels(session)
                assert (await session.execute(orders)).all() == original_orders
                assert (await session.execute(items)).all() == original_items
                await session.execute(
                    text("UPDATE product_skus SET stock_qty=123 WHERE sku_id='SKU-B2L-WHT'")
                )
                with pytest.raises(ValueError, match="conflicts"):
                    await seed_m2_eval_samples(session)
                assert (
                    await session.scalar(
                        text("SELECT stock_qty FROM product_skus WHERE sku_id='SKU-B2L-WHT'")
                    )
                    == 123
                )
        finally:
            await conn.rollback()
