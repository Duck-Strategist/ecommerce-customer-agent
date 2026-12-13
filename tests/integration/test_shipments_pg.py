"""Real PostgreSQL 16 integration tests for M2 PR-07 owner-scoped orders & shipments."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import httpx
import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from pydantic import SecretStr
from sqlalchemy import event, text
from sqlalchemy.exc import IntegrityError, ProgrammingError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ecommerce_customer_agent.api.app import create_app
from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.auth.personas import DEMO_PERSONAS
from ecommerce_customer_agent.auth.tokens import issue_demo_token
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.m2_shipment_seed import (
    seed_m2_shipment_samples,
    seed_shipped_empty_timeline_order,
)
from ecommerce_customer_agent.db.models.shipment import Shipment
from ecommerce_customer_agent.db.repositories.conversations import ConversationRepository
from ecommerce_customer_agent.db.repositories.orders import OrderRepository
from ecommerce_customer_agent.db.seed import seed_all_m1
from ecommerce_customer_agent.db.session import create_session_factory
from ecommerce_customer_agent.graph.checkpoint_schema import (
    setup_checkpoint_tables,
    to_psycopg_conninfo,
)
from ecommerce_customer_agent.graph.checkpointer import (
    THREAD_LEASE_CONFIG_KEY,
    FencedAsyncPostgresSaver,
)
from ecommerce_customer_agent.graph.llm import MockLLMClient
from ecommerce_customer_agent.graph.order_agent import (
    LLM_CLIENT_CONFIG_KEY,
    ORDER_SERVICE_CONFIG_KEY,
    PRINCIPAL_CONFIG_KEY,
    build_order_lookup_graph,
)
from ecommerce_customer_agent.services.conversation_service import ConversationService
from ecommerce_customer_agent.services.order_service import OrderService
from ecommerce_customer_agent.services.thread_lease import ThreadLeaseManager
from ecommerce_customer_agent.tools.orders import get_shipment_tracking, list_user_orders

_M3_TABLES = (
    "user_confirmations",
    "after_sales_tickets",
    "risk_assessments",
    "approval_requests",
    "approval_decisions",
    "handoff_tickets",
)


async def _cleanup_all_seeded_rows(migration_session: AsyncSession) -> None:
    await migration_session.execute(
        text(
            "DELETE FROM shipments WHERE order_id IN "
            "('ORD-1001', 'ORD-1002', 'ORD-1003', 'ORD-1004', 'ORD-2001')"
        )
    )
    await migration_session.execute(
        text(
            "DELETE FROM order_items WHERE order_id IN "
            "('ORD-1001', 'ORD-1002', 'ORD-1003', 'ORD-1004', 'ORD-2001')"
        )
    )
    await migration_session.execute(
        text(
            "DELETE FROM orders WHERE order_id IN "
            "('ORD-1001', 'ORD-1002', 'ORD-1003', 'ORD-1004', 'ORD-2001')"
        )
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
    await migration_session.execute(
        text(
            "DELETE FROM users u WHERE u.user_id IN ('USER-A', 'USER-B') "
            "AND NOT EXISTS (SELECT 1 FROM conversations c WHERE c.user_id = u.user_id) "
            "AND NOT EXISTS (SELECT 1 FROM orders o WHERE o.user_id = u.user_id)"
        )
    )
    await migration_session.commit()


async def test_shipments_schema_constraints_and_least_privilege_on_pg(
    test_settings: Settings,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
) -> None:
    cipher = AddressCipher.from_settings(test_settings)
    try:
        await seed_all_m1(app_db_session, cipher)
        first = await seed_m2_shipment_samples(app_db_session, cipher)
        second = await seed_m2_shipment_samples(app_db_session, cipher)
        assert first == {"orders": 1, "shipments": 2}
        assert second == {"orders": 1, "shipments": 2}

        # 1. Unique order_id constraint rejects second shipment for ORD-2001
        app_db_session.add(
            Shipment(
                tracking_no="XC-DUP-2001",
                order_id="ORD-2001",
                carrier="星辰速运",
                current_status="in_transit",
                timeline=[],
                updated_at=datetime.now(UTC),
            )
        )
        with pytest.raises(IntegrityError):
            await app_db_session.commit()
        await app_db_session.rollback()

        # 2. Invalid current_status rejected by check constraint
        app_db_session.add(
            Shipment(
                tracking_no="XC-BAD-STATUS",
                order_id="ORD-1001",
                carrier="星辰速运",
                current_status="teleported",
                timeline=[],
                updated_at=datetime.now(UTC),
            )
        )
        with pytest.raises(IntegrityError):
            await app_db_session.commit()
        await app_db_session.rollback()

        # 3. Non-array timeline rejected by jsonb_typeof check constraint
        with pytest.raises(IntegrityError):
            await app_db_session.execute(
                text(
                    "INSERT INTO shipments "
                    "(tracking_no, order_id, carrier, current_status, timeline) "
                    "VALUES ('XC-BAD-JSON', 'ORD-1001', '星辰速运', 'pending', '{}'::jsonb)"
                )
            )
            await app_db_session.commit()
        await app_db_session.rollback()

        # 4. Least-privilege: restricted app role cannot DELETE from shipments
        with pytest.raises(ProgrammingError):
            await app_db_session.execute(
                text("DELETE FROM shipments WHERE tracking_no = 'XC-20261209-2001'")
            )
            await app_db_session.commit()
        await app_db_session.rollback()
    finally:
        await _cleanup_all_seeded_rows(migration_db_session)


async def test_shipments_capability_toggle_owner_isolation_and_sql_capture_on_pg(
    test_app_database_url: str,
    test_migration_database_url: str,
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
) -> None:
    disabled_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="dev",
        database_url=SecretStr(test_app_database_url),
        migration_database_url=SecretStr(test_migration_database_url),
        shipment_tracking_enabled=False,
    )
    enabled_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="dev",
        database_url=SecretStr(test_app_database_url),
        migration_database_url=SecretStr(test_migration_database_url),
        shipment_tracking_enabled=True,
    )
    cipher = AddressCipher.from_settings(disabled_settings)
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
        await seed_all_m1(app_db_session, cipher)
        await seed_m2_shipment_samples(app_db_session, cipher)
        await seed_shipped_empty_timeline_order(app_db_session, cipher)

        token_a = issue_demo_token(DEMO_PERSONAS["customer_a"], enabled_settings).access_token
        token_b = issue_demo_token(DEMO_PERSONAS["customer_b"], enabled_settings).access_token
        principal_a = Principal(user_id="USER-A", role="customer", scope="demo-store")
        principal_b = Principal(user_id="USER-B", role="customer", scope="demo-store")

        event.listen(app_db_engine.sync_engine, "before_cursor_execute", _capture_sql)

        # --- Phase A: Disabled capability -> ZERO queries to shipments or M3 tables ---
        executed_sql.clear()
        disabled_service = OrderService(
            OrderRepository(app_db_session),
            cipher,
            shipment_tracking_enabled=False,
        )
        disabled_list = await list_user_orders(
            {},
            principal=principal_a,
            order_service=disabled_service,
        )
        assert disabled_list.ok is True
        assert disabled_list.data is not None
        assert disabled_list.data["capabilities"] == {
            "shipment": False,
            "after_sales": False,
            "approval": False,
        }
        for order_row in disabled_list.data["orders"]:
            assert "shipments" not in order_row

        disabled_track = await get_shipment_tracking(
            {"order_id": "ORD-1003"},
            principal=principal_a,
            order_service=disabled_service,
        )
        assert disabled_track.ok is False
        assert disabled_track.error_code == "feature_disabled"

        for sql in executed_sql:
            assert "shipments" not in sql, f"Disabled mode unexpectedly queried shipments: {sql}"
            for m3_table in _M3_TABLES:
                assert m3_table not in sql, f"Unexpected query to M3 table {m3_table}"

        # REST API with shipment_tracking_enabled=False omits shipments field
        app_disabled = create_app(disabled_settings, configure_log=False)
        async with app_disabled.router.lifespan_context(app_disabled):
            transport = httpx.ASGITransport(app=app_disabled)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.get(
                    "/api/v1/orders",
                    headers={"Authorization": f"Bearer {token_a}"},
                )
                assert resp.status_code == 200
                body = resp.json()
                assert body["capabilities"]["shipment"] is False
                assert all("shipments" not in o for o in body["orders"])

        # --- Phase B: Enabled capability -> batch-load shipments, ZERO M3 queries ---
        executed_sql.clear()
        enabled_service = OrderService(
            OrderRepository(app_db_session),
            cipher,
            shipment_tracking_enabled=True,
        )

        # Batch loading for Customer A's 4 orders (ORD-1004, ORD-1003, ORD-1001, ORD-1002)
        list_res = await list_user_orders({}, principal=principal_a, order_service=enabled_service)
        assert list_res.ok is True
        assert list_res.data is not None
        order_ids = [o["order_id"] for o in list_res.data["orders"]]
        assert order_ids == ["ORD-1004", "ORD-1003", "ORD-1001", "ORD-1002"]
        shipment_queries = [sql for sql in executed_sql if "from shipments" in sql]
        assert len(shipment_queries) == 1, (
            f"Expected 1 batch shipment query, got {shipment_queries}"
        )

        by_id = {o["order_id"]: o for o in list_res.data["orders"]}
        assert by_id["ORD-1001"]["shipments"] == []
        assert len(by_id["ORD-1003"]["shipments"]) == 1
        assert len(by_id["ORD-1003"]["shipments"][0]["timeline"]) == 3
        assert len(by_id["ORD-1004"]["shipments"]) == 1
        assert by_id["ORD-1004"]["shipments"][0]["timeline"] == []

        # Customer B positive control: own ORD-2001 tracking succeeds with 3 events
        b_track = await get_shipment_tracking(
            {"order_id": "ORD-2001"},
            principal=principal_b,
            order_service=enabled_service,
        )
        assert b_track.ok is True
        assert b_track.data is not None
        assert b_track.data["order_id"] == "ORD-2001"
        assert b_track.data["shipped"] is True
        assert b_track.data["tracking_no"] == "XC-20261209-2001"
        assert len(b_track.data["timeline"]) == 3

        # Customer A queries Customer B's ORD-2001 vs non-existent ORD-9999 -> identical
        a_foreign = await get_shipment_tracking(
            {"order_id": "ORD-2001"},
            principal=principal_a,
            order_service=enabled_service,
        )
        a_missing = await get_shipment_tracking(
            {"order_id": "ORD-9999"},
            principal=principal_a,
            order_service=enabled_service,
        )
        assert a_foreign.ok is False
        assert a_foreign.error_code == "order_not_found"
        assert a_foreign == a_missing

        # Customer A distinct cases: unshipped ORD-1001, empty-timeline ORD-1004,
        # and multi-event ORD-1003
        a_unshipped = await get_shipment_tracking(
            {"order_id": "ORD-1001"},
            principal=principal_a,
            order_service=enabled_service,
        )
        assert a_unshipped.ok is True
        assert a_unshipped.data is not None
        assert a_unshipped.data["shipped"] is False
        assert a_unshipped.data["timeline"] == []

        a_empty_tl = await get_shipment_tracking(
            {"order_id": "ORD-1004"},
            principal=principal_a,
            order_service=enabled_service,
        )
        assert a_empty_tl.ok is True
        assert a_empty_tl.data is not None
        assert a_empty_tl.data["shipped"] is True
        assert a_empty_tl.data["tracking_no"] == "XC-20261212-1004"
        assert a_empty_tl.data["timeline"] == []

        a_multi = await get_shipment_tracking(
            {"order_id": "ORD-1003"},
            principal=principal_a,
            order_service=enabled_service,
        )
        assert a_multi.ok is True
        assert a_multi.data is not None
        assert a_multi.data["shipped"] is True
        assert a_multi.data["tracking_no"] == "XC-20261211-1003"
        assert len(a_multi.data["timeline"]) == 3

        # Forged user_id executes ZERO SQL queries
        sql_before_forged = len(executed_sql)
        forged_list = await list_user_orders(
            {"user_id": "USER-B"},
            principal=principal_a,
            order_service=enabled_service,
        )
        forged_track = await get_shipment_tracking(
            {"order_id": "ORD-2001", "user_id": "USER-B"},
            principal=principal_a,
            order_service=enabled_service,
        )
        assert forged_list.error_code == "forged_identity_argument"
        assert forged_track.error_code == "forged_identity_argument"
        assert len(executed_sql) == sql_before_forged

        for sql in executed_sql:
            for m3_table in _M3_TABLES:
                assert m3_table not in sql, f"Unexpected query to M3 table {m3_table}"

        # REST API with shipment_tracking_enabled=True exposes unified capabilities & shipments
        app_enabled = create_app(enabled_settings, configure_log=False)
        async with app_enabled.router.lifespan_context(app_enabled):
            transport = httpx.ASGITransport(app=app_enabled)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resp_a = await client.get(
                    "/api/v1/orders",
                    headers={"Authorization": f"Bearer {token_a}"},
                )
                assert resp_a.status_code == 200
                body_a = resp_a.json()
                assert body_a["capabilities"] == {
                    "shipment": True,
                    "after_sales": False,
                    "approval": False,
                }
                orders_by_id = {o["order_id"]: o for o in body_a["orders"]}
                assert orders_by_id["ORD-1001"]["shipments"] == []
                assert orders_by_id["ORD-1003"]["shipments"][0]["tracking_no"] == "XC-20261211-1003"

                resp_b = await client.get(
                    "/api/v1/orders/ORD-2001",
                    headers={"Authorization": f"Bearer {token_b}"},
                )
                assert resp_b.status_code == 200
                body_b = resp_b.json()
                assert body_b["capabilities"]["shipment"] is True
                assert body_b["shipments"][0]["tracking_no"] == "XC-20261209-2001"
    finally:
        if event.contains(app_db_engine.sync_engine, "before_cursor_execute", _capture_sql):
            event.remove(app_db_engine.sync_engine, "before_cursor_execute", _capture_sql)
        await _cleanup_all_seeded_rows(migration_db_session)


async def test_order_agent_graph_list_and_shipment_tracking_on_pg(
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    migration_db_session: AsyncSession,
) -> None:
    mig_url = test_settings.sqlalchemy_migration_database_url
    app_url = test_settings.sqlalchemy_database_url
    await setup_checkpoint_tables(mig_url, app_role=test_settings.db_app_role)

    factory = create_session_factory(app_db_engine)
    cipher = AddressCipher.from_settings(test_settings)
    lease_mgr = ThreadLeaseManager(factory, ttl_seconds=30.0)
    principal_a = Principal(user_id="USER-A", role="customer", scope="demo-store")
    principal_b = Principal(user_id="USER-B", role="customer", scope="demo-store")

    created_convs: list[str] = []
    created_threads: list[str] = []
    try:
        async with factory() as session:
            await seed_all_m1(session, cipher)
            await seed_m2_shipment_samples(session, cipher)
            conv_svc = ConversationService(
                ConversationRepository(session),
                hmac_secret=test_settings.hmac_signing_secret.get_secret_value(),
            )
            conv_a = await conv_svc.create_conversation(principal_a)
            conv_b = await conv_svc.create_conversation(principal_b)
            created_convs.extend([conv_a.conversation_id, conv_b.conversation_id])
            created_threads.extend([conv_a.thread_id, conv_b.thread_id])

        lease_a = await lease_mgr.acquire(conv_a.thread_id, owner="pr07-test-a")
        lease_b = await lease_mgr.acquire(conv_b.thread_id, owner="pr07-test-b")
        assert lease_a is not None and lease_b is not None
        try:
            async with await AsyncConnection.connect(
                to_psycopg_conninfo(app_url),
                autocommit=True,
                prepare_threshold=0,
                row_factory=dict_row,
            ) as pg_conn:
                saver = FencedAsyncPostgresSaver(pg_conn)
                graph = build_order_lookup_graph(checkpointer=saver)

                async def _invoke(
                    *,
                    principal: Principal,
                    conv_id: str,
                    thread_id: str,
                    lease: object,
                    prompt: str,
                    shipment_enabled: bool = True,
                ) -> dict[str, object]:
                    cmid = str(uuid.uuid4())
                    async with factory() as order_session:
                        order_svc = OrderService(
                            OrderRepository(order_session),
                            cipher,
                            shipment_tracking_enabled=shipment_enabled,
                        )
                        cfg: RunnableConfig = {
                            "configurable": {
                                "thread_id": thread_id,
                                THREAD_LEASE_CONFIG_KEY: lease,
                                PRINCIPAL_CONFIG_KEY: principal,
                                ORDER_SERVICE_CONFIG_KEY: order_svc,
                                LLM_CLIENT_CONFIG_KEY: MockLLMClient(),
                            }
                        }
                        result: dict[str, object] = await graph.ainvoke(
                            {
                                "messages": [HumanMessage(id=f"u:{cmid}", content=prompt)],
                                "conversation_id": conv_id,
                                "thread_id": thread_id,
                                "client_message_id": cmid,
                            },
                            config=cfg,
                        )
                        return result

                # 1. Customer A lists personal orders
                res_list = await _invoke(
                    principal=principal_a,
                    conv_id=conv_a.conversation_id,
                    thread_id=conv_a.thread_id,
                    lease=lease_a,
                    prompt="帮我查看我的订单列表",
                )
                assert res_list["outcome"] == "found"
                list_reply = str(res_list["final_response"])
                assert "ORD-1003" in list_reply
                assert "ORD-1001" in list_reply
                assert "ORD-2001" not in list_reply

                # 2. Customer B queries own ORD-2001 shipment tracking
                res_b_track = await _invoke(
                    principal=principal_b,
                    conv_id=conv_b.conversation_id,
                    thread_id=conv_b.thread_id,
                    lease=lease_b,
                    prompt="帮我查一下 ORD-2001 的物流轨迹",
                )
                assert res_b_track["outcome"] == "found"
                b_reply = str(res_b_track["final_response"])
                assert "XC-20261209-2001" in b_reply
                assert "星辰速运" in b_reply
                assert "北京顺义分拨站" in b_reply

                # 3. Customer A queries B's ORD-2001 vs non-existent ORD-9999 -> identical
                res_a_foreign = await _invoke(
                    principal=principal_a,
                    conv_id=conv_a.conversation_id,
                    thread_id=conv_a.thread_id,
                    lease=lease_a,
                    prompt="查一下 ORD-2001 的物流轨迹",
                )
                res_a_missing = await _invoke(
                    principal=principal_a,
                    conv_id=conv_a.conversation_id,
                    thread_id=conv_a.thread_id,
                    lease=lease_a,
                    prompt="查一下 ORD-9999 的物流轨迹",
                )
                assert res_a_foreign["outcome"] == "no_result"
                assert res_a_foreign["final_response"] == res_a_missing["final_response"]
                assert "XC-20261209-2001" not in str(res_a_foreign["final_response"])

                # 4. Customer A asks about logistics without order_id -> clarify
                res_clarify = await _invoke(
                    principal=principal_a,
                    conv_id=conv_a.conversation_id,
                    thread_id=conv_a.thread_id,
                    lease=lease_a,
                    prompt="我的快递到哪了？",
                )
                assert res_clarify["outcome"] == "clarify"
                assert "订单号" in str(res_clarify["final_response"])

                # 5. Disabled shipment tracking -> disabled_feature
                res_disabled = await _invoke(
                    principal=principal_a,
                    conv_id=conv_a.conversation_id,
                    thread_id=conv_a.thread_id,
                    lease=lease_a,
                    prompt="查一下 ORD-1003 的物流轨迹",
                    shipment_enabled=False,
                )
                assert res_disabled["outcome"] == "disabled_feature"
                assert "暂未启用" in str(res_disabled["final_response"])
        finally:
            await lease_mgr.release(lease_a)
            await lease_mgr.release(lease_b)
    finally:
        if created_threads:
            await migration_db_session.execute(
                text("DELETE FROM checkpoint_writes WHERE thread_id = ANY(:tids)"),
                {"tids": created_threads},
            )
            await migration_db_session.execute(
                text("DELETE FROM checkpoint_blobs WHERE thread_id = ANY(:tids)"),
                {"tids": created_threads},
            )
            await migration_db_session.execute(
                text("DELETE FROM checkpoints WHERE thread_id = ANY(:tids)"),
                {"tids": created_threads},
            )
            await migration_db_session.execute(
                text("DELETE FROM thread_execution_leases WHERE thread_id = ANY(:tids)"),
                {"tids": created_threads},
            )
        if created_convs:
            await migration_db_session.execute(
                text("DELETE FROM messages WHERE conversation_id = ANY(:cids)"),
                {"cids": created_convs},
            )
            await migration_db_session.execute(
                text("DELETE FROM conversations WHERE conversation_id = ANY(:cids)"),
                {"cids": created_convs},
            )
        await _cleanup_all_seeded_rows(migration_db_session)
