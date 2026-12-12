"""Real PostgreSQL 16 integration tests for PR-03 owner-scoped orders & tool."""

from __future__ import annotations

from decimal import Decimal

import httpx
import pytest
from sqlalchemy import event, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ecommerce_customer_agent.api.app import create_app
from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.auth.personas import DEMO_PERSONAS
from ecommerce_customer_agent.auth.tokens import issue_demo_token
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.order import Order, OrderItem
from ecommerce_customer_agent.db.repositories.orders import OrderRepository
from ecommerce_customer_agent.db.seed import seed_all_m1
from ecommerce_customer_agent.services.order_service import OrderService
from ecommerce_customer_agent.tools.orders import get_order_detail

_UNMIGRATED_FUTURE_TABLES = (
    "shipments",
    "user_confirmations",
    "after_sales_tickets",
    "risk_assessments",
    "approval_requests",
    "approval_decisions",
    "handoff_tickets",
)


async def _cleanup_seeded_rows(migration_session: AsyncSession) -> None:
    await migration_session.execute(
        text("DELETE FROM order_items WHERE order_id IN ('ORD-1001', 'ORD-1002', 'ORD-2001')")
    )
    await migration_session.execute(
        text("DELETE FROM orders WHERE order_id IN ('ORD-1001', 'ORD-1002', 'ORD-2001')")
    )
    await migration_session.execute(
        text(
            "DELETE FROM product_skus WHERE sku_id IN ("
            "'SKU-X1-256-BLK', 'SKU-X1-512-SLV', 'SKU-BUDS2-WHT', "
            "'SKU-AERO14-32G', 'SKU-CASE-X1-BLK')"
        )
    )
    await migration_session.execute(
        text(
            "DELETE FROM products WHERE product_id IN "
            "('PROD-PHONE-X1', 'PROD-AUDIO-B2', 'PROD-LAPTOP-A14', 'PROD-ACC-CASE')"
        )
    )
    await migration_session.execute(text("DELETE FROM users WHERE user_id IN ('USER-A', 'USER-B')"))
    await migration_session.commit()


async def test_orders_rest_and_tool_owner_isolation_on_real_postgres(
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
) -> None:
    cipher = AddressCipher.from_settings(test_settings)
    executed_sql: list[str] = []

    def _capture_sql(
        _conn: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: bool,
    ) -> None:
        executed_sql.append(statement.lower())

    try:
        # 1. Seed idempotently twice and verify encrypted shipping_address in DB
        first = await seed_all_m1(app_db_session, cipher)
        second = await seed_all_m1(app_db_session, cipher)
        assert first == {"users": 2, "orders": 3}
        assert second == {"users": 2, "orders": 3}

        raw_order = (
            await app_db_session.execute(select(Order).where(Order.order_id == "ORD-1001"))
        ).scalar_one()
        assert AddressCipher.is_encrypted(raw_order.shipping_address)
        assert "张江高科路108号2栋601室" not in raw_order.shipping_address

        # Attach SQL listener to verify read queries never touch unmigrated M2/M3 tables
        event.listen(app_db_engine.sync_engine, "before_cursor_execute", _capture_sql)

        # 2. Issue tokens for customer A and preset reviewer
        token_a = issue_demo_token(DEMO_PERSONAS["customer_a"], test_settings).access_token
        token_rev = issue_demo_token(DEMO_PERSONAS["reviewer_demo"], test_settings).access_token

        app = create_app(test_settings, configure_log=False)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # Customer A lists own orders only
                list_resp = await client.get(
                    "/api/v1/orders",
                    headers={"Authorization": f"Bearer {token_a}"},
                )
                assert list_resp.status_code == 200
                list_body = list_resp.json()
                assert {o["order_id"] for o in list_body["orders"]} == {"ORD-1001", "ORD-1002"}
                assert list_body["capabilities"] == {
                    "shipment": False,
                    "after_sales": False,
                    "approval": False,
                }
                assert "张江高科路108号2栋601室" not in list_resp.text
                assert "enc:v1:" not in list_resp.text

                # Customer A fetches own order detail (ORD-1002: 2 activatable devices)
                detail_resp = await client.get(
                    "/api/v1/orders/ORD-1002",
                    headers={"Authorization": f"Bearer {token_a}"},
                )
                assert detail_resp.status_code == 200
                detail = detail_resp.json()
                assert detail["order_id"] == "ORD-1002"
                assert detail["status"] == "delivered"
                assert Decimal(detail["total_amount"]) == Decimal("9298.00")
                assert len(detail["items"]) == 2
                assert detail["masked_shipping_address"].startswith("上海市浦东新区")
                assert "张江高科路108号2栋601室" not in detail_resp.text

                # M1-02: Other customer's order vs non-existent order return identical public 404
                other_resp = await client.get(
                    "/api/v1/orders/ORD-2001",
                    headers={"Authorization": f"Bearer {token_a}"},
                )
                missing_resp = await client.get(
                    "/api/v1/orders/ORD-9999",
                    headers={"Authorization": f"Bearer {token_a}"},
                )
                assert other_resp.status_code == 404
                assert missing_resp.status_code == 404
                assert other_resp.json()["detail"]["code"] == missing_resp.json()["detail"]["code"]
                assert (
                    other_resp.json()["detail"]["retryable"]
                    == missing_resp.json()["detail"]["retryable"]
                )
                assert "USER-B" not in other_resp.text
                assert "AeroBook" not in other_resp.text

                # Reviewer cannot call customer order endpoints
                rev_resp = await client.get(
                    "/api/v1/orders",
                    headers={"Authorization": f"Bearer {token_rev}"},
                )
                assert rev_resp.status_code == 403

        # 3. Tool get_order_detail shares the exact same owner-scoped logic
        principal_a = Principal(user_id="USER-A", role="customer", scope="demo-store")
        order_service = OrderService(OrderRepository(app_db_session), cipher)

        hit = await get_order_detail(
            {"order_id": "ORD-1001"},
            principal=principal_a,
            order_service=order_service,
        )
        assert hit.ok is True
        assert hit.data is not None
        assert hit.data["order_id"] == "ORD-1001"
        assert Decimal(hit.data["total_amount"]) == Decimal("4597.00")
        assert "张江高科路108号2栋601室" not in str(hit.data)

        other_tool = await get_order_detail(
            {"order_id": "ORD-2001"},
            principal=principal_a,
            order_service=order_service,
        )
        missing_tool = await get_order_detail(
            {"order_id": "ORD-9999"},
            principal=principal_a,
            order_service=order_service,
        )
        assert other_tool.ok is False
        assert other_tool == missing_tool

        # Forged user_id is rejected before DB execution
        sql_count_before = len(executed_sql)
        forged_tool = await get_order_detail(
            {"order_id": "ORD-2001", "user_id": "USER-B"},
            principal=principal_a,
            order_service=order_service,
        )
        assert forged_tool.ok is False
        assert forged_tool.error_code == "forged_identity_argument"
        assert len(executed_sql) == sql_count_before

        # Assert no SQL statement touched any unmigrated M2/M3 table
        for sql in executed_sql:
            for future_table in _UNMIGRATED_FUTURE_TABLES:
                assert future_table not in sql, f"Unexpected query to future table {future_table}"

        # 4. DB check constraints on order_items (activation => qty=1 & opened)
        app_db_session.add(
            OrderItem(
                order_item_id="ITEM-BAD-QTY",
                order_id="ORD-1001",
                sku_id="SKU-X1-256-BLK",
                product_id="PROD-PHONE-X1",
                product_model_snapshot="NOVA-X1-PRO",
                product_name_snapshot="Bad Qty",
                variant_snapshot="v",
                quantity=2,
                unit_price=Decimal("4299.00"),
                is_activated=False,
                is_opened=False,
                requires_activation=True,
            )
        )
        with pytest.raises(IntegrityError):
            await app_db_session.commit()
        await app_db_session.rollback()

        app_db_session.add(
            OrderItem(
                order_item_id="ITEM-BAD-ACT",
                order_id="ORD-1001",
                sku_id="SKU-X1-256-BLK",
                product_id="PROD-PHONE-X1",
                product_model_snapshot="NOVA-X1-PRO",
                product_name_snapshot="Bad Activated",
                variant_snapshot="v",
                quantity=1,
                unit_price=Decimal("4299.00"),
                is_activated=True,
                is_opened=False,
                requires_activation=True,
            )
        )
        with pytest.raises(IntegrityError):
            await app_db_session.commit()
        await app_db_session.rollback()
    finally:
        if event.contains(app_db_engine.sync_engine, "before_cursor_execute", _capture_sql):
            event.remove(app_db_engine.sync_engine, "before_cursor_execute", _capture_sql)
        await _cleanup_seeded_rows(migration_db_session)
