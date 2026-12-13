"""Real PostgreSQL 16 integration tests for M2 PR-01 catalog tools & context snapshots."""

from __future__ import annotations

from decimal import Decimal

from sqlalchemy import event, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.m2_catalog_seed import (
    M2_PRICE_CHANGE_SCENARIO,
    apply_catalog_price_change,
    apply_catalog_stock_change,
    seed_m2_catalog_samples,
)
from ecommerce_customer_agent.db.models.user import User
from ecommerce_customer_agent.db.repositories.orders import OrderRepository
from ecommerce_customer_agent.db.repositories.products import (
    CustomerContextRepository,
    ProductRepository,
)
from ecommerce_customer_agent.db.seed import seed_all_m1
from ecommerce_customer_agent.services.catalog_service import CatalogService
from ecommerce_customer_agent.services.context_snapshot import (
    ContextSnapshotService,
    resolve_target_model,
)
from ecommerce_customer_agent.services.order_service import OrderService
from ecommerce_customer_agent.tools.presales import (
    check_sku_stock,
    compare_products,
    get_product_by_query,
)

_UNLAUNCHED_TABLES = (
    "shipments",
    "user_confirmations",
    "after_sales_tickets",
    "risk_assessments",
    "approval_requests",
    "approval_decisions",
    "handoff_tickets",
)


async def _cleanup_rows(migration_session: AsyncSession) -> None:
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
            "'SKU-AERO14-32G', 'SKU-CASE-X1-BLK', "
            "'SKU-X1A-256-WHT', 'SKU-X1A-512-GRN')"
        )
    )
    await migration_session.execute(
        text(
            "DELETE FROM products WHERE product_id IN ("
            "'PROD-PHONE-X1', 'PROD-PHONE-X2', 'PROD-AUDIO-B2', "
            "'PROD-LAPTOP-A14', 'PROD-ACC-CASE')"
        )
    )
    await migration_session.execute(
        text("DELETE FROM users WHERE user_id IN ('USER-A', 'USER-B', 'USER-M2-EMPTY')")
    )
    await migration_session.commit()


async def test_catalog_tools_price_stock_updates_and_context_isolation_on_postgres(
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
        # 1. Seed M1 baseline + isolated M2 catalog samples idempotently
        m1_counts = await seed_all_m1(app_db_session, cipher)
        m2_counts_first = await seed_m2_catalog_samples(app_db_session)
        m2_counts_second = await seed_m2_catalog_samples(app_db_session)
        assert m1_counts == {"users": 2, "orders": 3}
        assert m2_counts_first == {"products": 1, "skus": 2}
        assert m2_counts_second == {"products": 1, "skus": 2}

        # Insert an extra synthetic customer with zero orders for empty-history snapshot check
        encrypted_empty_addr = cipher.encrypt("北京市朝阳区建国路88号1栋101室")
        await app_db_session.execute(
            pg_insert(User)
            .values(
                user_id="USER-M2-EMPTY",
                name="测试空历史顾客",
                tier="standard",
                default_address=encrypted_empty_addr,
            )
            .on_conflict_do_nothing(index_elements=[User.user_id])
        )
        await app_db_session.commit()

        # Attach SQL listener after seeding to inspect all runtime queries
        event.listen(app_db_engine.sync_engine, "before_cursor_execute", _capture_sql)

        principal_a = Principal(user_id="USER-A", role="customer", scope="demo-store")
        principal_b = Principal(user_id="USER-B", role="customer", scope="demo-store")
        principal_empty = Principal(user_id="USER-M2-EMPTY", role="customer", scope="demo-store")

        catalog_service = CatalogService(ProductRepository(app_db_session))
        order_service = OrderService(OrderRepository(app_db_session), cipher)
        snapshot_service = ContextSnapshotService(CustomerContextRepository(app_db_session))

        # 2. Ambiguous vs exact query and cross-model comparison
        ambiguous = await get_product_by_query(
            {"query": "Nova X1"},
            principal=principal_a,
            catalog_service=catalog_service,
        )
        assert ambiguous.ok is False
        assert ambiguous.error_code == "ambiguous_product_query"
        assert ambiguous.data is not None
        assert {c["model_code"] for c in ambiguous.data["candidates"]} == {
            "NOVA-X1-PRO",
            "NOVA-X1-AIR",
        }

        compared = await compare_products(
            {"queries": ["NOVA-X1-PRO", "nova x1 air"]},
            principal=principal_a,
            catalog_service=catalog_service,
        )
        assert compared.ok is True
        assert compared.data is not None
        spec_rows = {row["spec_key"]: row for row in compared.data["spec_rows"]}
        assert spec_rows["battery_mah"]["unit"] == "mAh"
        assert spec_rows["battery_mah"]["values"] == {
            "NOVA-X1-PRO": 5500,
            "NOVA-X1-AIR": 5000,
        }
        assert spec_rows["weight_g"]["unit"] == "g"
        assert spec_rows["weight_g"]["values"] == {
            "NOVA-X1-PRO": None,
            "NOVA-X1-AIR": 178,
        }

        # 3. Real-time stock check: out-of-stock SKU vs in-stock SKU
        oos = await check_sku_stock(
            {"sku_id": "SKU-X1A-512-GRN"},
            principal=principal_a,
            catalog_service=catalog_service,
        )
        assert oos.ok is True
        assert oos.data is not None
        assert oos.data["status"] == "out_of_stock"
        assert oos.data["stock_qty"] == 0

        # 4. Mutate catalog price and stock; verify catalog reflects new values while
        #    historical order unit_price remains completely unchanged (M2-01)
        await apply_catalog_price_change(
            app_db_session,
            sku_id=M2_PRICE_CHANGE_SCENARIO.sku_id,
            new_price=M2_PRICE_CHANGE_SCENARIO.new_price,
        )
        await apply_catalog_stock_change(
            app_db_session,
            sku_id=M2_PRICE_CHANGE_SCENARIO.sku_id,
            new_stock_qty=0,
        )

        updated_stock = await check_sku_stock(
            {"sku_id": M2_PRICE_CHANGE_SCENARIO.sku_id},
            principal=principal_a,
            catalog_service=catalog_service,
        )
        assert updated_stock.ok is True
        assert updated_stock.data is not None
        assert updated_stock.data["status"] == "out_of_stock"
        assert updated_stock.data["stock_qty"] == 0
        assert Decimal(updated_stock.data["price"]) == M2_PRICE_CHANGE_SCENARIO.new_price

        updated_product = await get_product_by_query(
            {"query": "NOVA-X1-PRO"},
            principal=principal_a,
            catalog_service=catalog_service,
        )
        assert updated_product.ok is True
        assert updated_product.data is not None
        assert Decimal(updated_product.data["product"]["min_price"]) == Decimal("3999.00")

        # Historical M1 orders ORD-1001 and ORD-1002 retain original unit_price = 4299.00
        ord_1001 = await order_service.get_order_detail(principal_a, "ORD-1001")
        ord_1002 = await order_service.get_order_detail(principal_a, "ORD-1002")
        assert ord_1001 is not None
        assert ord_1002 is not None
        item_1001_phone = next(i for i in ord_1001.items if i.sku_id == "SKU-X1-256-BLK")
        item_1002_phone = next(i for i in ord_1002.items if i.sku_id == "SKU-X1-256-BLK")
        assert item_1001_phone.unit_price == Decimal("4299.00")
        assert item_1002_phone.unit_price == Decimal("4299.00")
        assert ord_1001.total_amount == Decimal("4597.00")
        assert ord_1002.total_amount == Decimal("9298.00")

        # 5. Customer Context Snapshot isolation & empty history on real PG
        snap_a = await snapshot_service.build_snapshot(principal_a)
        snap_b = await snapshot_service.build_snapshot(principal_b)
        snap_empty = await snapshot_service.build_snapshot(principal_empty)

        assert snap_a.membership_tier == "standard"
        assert {m.model_code for m in snap_a.purchased_models} == {"NOVA-X1-PRO", "MAG-CASE-X1"}
        assert "AERO-BOOK-14" not in snap_a.summary_text
        assert "SONIC-BUDS-2" not in snap_a.summary_text
        assert "张江高科路108号2栋601室" not in snap_a.summary_text
        assert "enc:v1:" not in snap_a.summary_text

        assert snap_b.membership_tier == "vip"
        assert {m.model_code for m in snap_b.purchased_models} == {"AERO-BOOK-14", "SONIC-BUDS-2"}
        assert "NOVA-X1-PRO" not in snap_b.summary_text
        assert "MAG-CASE-X1" not in snap_b.summary_text
        assert "enc:v1:" not in snap_b.summary_text

        assert snap_empty.has_order_history is False
        assert snap_empty.purchased_models == []
        assert "暂无历史订单记录" in snap_empty.summary_text
        assert "建国路88号" not in snap_empty.summary_text

        # Disambiguation: multiple models require clarification, explicit input overrides
        assert resolve_target_model(explicit_model=None, snapshot=snap_a).status == (
            "clarify_required"
        )
        explicit = resolve_target_model(explicit_model="NOVA-X1-AIR", snapshot=snap_a)
        assert explicit.status == "resolved"
        assert explicit.resolved_model == "NOVA-X1-AIR"

        # 6. Forged identity arguments execute ZERO SQL queries
        sql_before_forged = len(executed_sql)
        forged = await get_product_by_query(
            {"query": "NOVA-X1-PRO", "user_id": "USER-B", "thread_id": "T-1"},
            principal=principal_a,
            catalog_service=catalog_service,
        )
        assert forged.ok is False
        assert forged.error_code == "forged_identity_argument"
        assert len(executed_sql) == sql_before_forged

        # 7. Verify ZERO SQL statements touched any unlaunched M2/M3 tables
        for sql in executed_sql:
            for unlaunched in _UNLAUNCHED_TABLES:
                assert unlaunched not in sql, f"Unexpected query to unlaunched table {unlaunched}"
    finally:
        if event.contains(app_db_engine.sync_engine, "before_cursor_execute", _capture_sql):
            event.remove(app_db_engine.sync_engine, "before_cursor_execute", _capture_sql)
        await _cleanup_rows(migration_db_session)
