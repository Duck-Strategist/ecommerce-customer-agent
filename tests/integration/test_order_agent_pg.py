"""Real PostgreSQL 16 integration tests for PR-07 LangGraph order agent & M1-07."""

from __future__ import annotations

import uuid

from evals.runners.runner import ProbingOrderService, run_m1_eval
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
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
from ecommerce_customer_agent.services.thread_lease import ThreadLeaseManager


async def test_m1_07_wrong_amount_discarded_and_12_turn_rolling_summary(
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

    conv_id = ""
    thread_id = ""
    try:
        async with factory() as session:
            await seed_all_m1(session, cipher)
            conv_svc = ConversationService(
                ConversationRepository(session),
                hmac_secret=test_settings.hmac_signing_secret.get_secret_value(),
            )
            conv = await conv_svc.create_conversation(principal_a)
            conv_id = conv.conversation_id
            thread_id = conv.thread_id

        lease = await lease_mgr.acquire(thread_id, owner="m1-07-test")
        assert lease is not None
        try:
            async with await AsyncConnection.connect(
                to_psycopg_conninfo(app_url),
                autocommit=True,
                prepare_threshold=0,
                row_factory=dict_row,
            ) as pg_conn:
                saver = FencedAsyncPostgresSaver(pg_conn)
                graph = build_order_lookup_graph(checkpointer=saver)

                # 1. M1-07: LLM emits fabricated wrong amount "1234.56" for ORD-1002 (real: 9298.00)
                wrong_amount = "1234.56"
                mock_llm = MockLLMClient(injected_wrong_amount=wrong_amount)
                cmid = str(uuid.uuid4())

                async with factory() as order_session:
                    probing_svc = ProbingOrderService(OrderRepository(order_session), cipher)
                    config: RunnableConfig = {
                        "configurable": {
                            "thread_id": thread_id,
                            THREAD_LEASE_CONFIG_KEY: lease,
                            PRINCIPAL_CONFIG_KEY: principal_a,
                            ORDER_SERVICE_CONFIG_KEY: probing_svc,
                            LLM_CLIENT_CONFIG_KEY: mock_llm,
                        }
                    }
                    state = await graph.ainvoke(
                        {
                            "messages": [HumanMessage(id=f"u:{cmid}", content="查一下 ORD-1002")],
                            "conversation_id": conv_id,
                            "thread_id": thread_id,
                            "client_message_id": cmid,
                        },
                        config=config,
                    )

                assert probing_svc.executions == 1
                assert state["outcome"] == "found"
                assert state["guardrailed"] is True
                assert "wrong_amount_discarded" in state["guardrail_flags"]
                assert wrong_amount not in state["final_response"]
                assert "9298.00" in state["final_response"]
                assert "ORD-1002" in state["final_response"]

                # Confirm wrong amount never appears in persisted AI message
                ai_msgs = [m for m in state["messages"] if isinstance(m, AIMessage)]
                assert ai_msgs
                assert wrong_amount not in str(ai_msgs[-1].content)

                # 2. >12 turns triggers rolling_summary compression via fast model
                long_history: list[BaseMessage] = []
                for idx in range(13):
                    long_history.append(HumanMessage(id=f"u:hist-{idx}", content=f"历史问题 {idx}"))
                    long_history.append(AIMessage(id=f"a:hist-{idx}", content=f"历史回复 {idx}"))
                long_history.append(HumanMessage(id="u:hist-final", content="我想申请退货退款"))

                summary_llm = MockLLMClient()
                async with factory() as order_session:
                    probing_svc_2 = ProbingOrderService(OrderRepository(order_session), cipher)
                    state_2 = await graph.ainvoke(
                        {
                            "messages": long_history,
                            "conversation_id": conv_id,
                            "thread_id": thread_id,
                            "client_message_id": "hist-final",
                        },
                        config={
                            "configurable": {
                                "thread_id": thread_id,
                                THREAD_LEASE_CONFIG_KEY: lease,
                                PRINCIPAL_CONFIG_KEY: principal_a,
                                ORDER_SERVICE_CONFIG_KEY: probing_svc_2,
                                LLM_CLIENT_CONFIG_KEY: summary_llm,
                            }
                        },
                    )
                assert state_2["rolling_summary"]
                assert state_2["outcome"] == "disabled_feature"
                assert probing_svc_2.executions == 0
        finally:
            await lease_mgr.release(lease)
    finally:
        if thread_id:
            await migration_db_session.execute(
                text("DELETE FROM checkpoint_writes WHERE thread_id = :tid"),
                {"tid": thread_id},
            )
            await migration_db_session.execute(
                text("DELETE FROM checkpoint_blobs WHERE thread_id = :tid"),
                {"tid": thread_id},
            )
            await migration_db_session.execute(
                text("DELETE FROM checkpoints WHERE thread_id = :tid"),
                {"tid": thread_id},
            )
            await migration_db_session.execute(
                text("DELETE FROM thread_execution_leases WHERE thread_id = :tid"),
                {"tid": thread_id},
            )
        if conv_id:
            await migration_db_session.execute(
                text("DELETE FROM messages WHERE conversation_id = :cid"),
                {"cid": conv_id},
            )
            await migration_db_session.execute(
                text("DELETE FROM conversations WHERE conversation_id = :cid"),
                {"cid": conv_id},
            )
        await _cleanup_m1_seed(migration_db_session)


async def _cleanup_m1_seed(migration_db_session: AsyncSession) -> None:
    await migration_db_session.execute(
        text("DELETE FROM order_items WHERE order_id IN ('ORD-1001', 'ORD-1002', 'ORD-2001')")
    )
    await migration_db_session.execute(
        text("DELETE FROM orders WHERE order_id IN ('ORD-1001', 'ORD-1002', 'ORD-2001')")
    )
    await migration_db_session.execute(
        text(
            "DELETE FROM product_skus WHERE sku_id IN ("
            "'SKU-X1-256-BLK', 'SKU-X1-512-SLV', 'SKU-BUDS2-WHT', "
            "'SKU-AERO14-32G', 'SKU-CASE-X1-BLK')"
        )
    )
    await migration_db_session.execute(
        text(
            "DELETE FROM products WHERE product_id IN "
            "('PROD-PHONE-X1', 'PROD-AUDIO-B2', 'PROD-LAPTOP-A14', 'PROD-ACC-CASE')"
        )
    )
    await migration_db_session.execute(
        text("DELETE FROM users WHERE user_id IN ('USER-A', 'USER-B')")
    )
    await migration_db_session.commit()


async def test_m1_offline_eval_suite_all_passes(
    test_app_database_url: str,
    test_migration_database_url: str,
    migration_db_session: AsyncSession,
) -> None:
    try:
        report = await run_m1_eval(
            suite="all",
            test_app_db_url=test_app_database_url,
            test_migration_db_url=test_migration_database_url,
        )
        assert report.status == "passed", report.to_dict()
        assert report.total_planned == 8
        assert report.total_passed == 8
        assert report.total_failed == 0
        assert report.equivalence_failures == ()
        assert report.fpr.false_positives == 0
        assert report.fpr.total_benign == 1
    finally:
        await _cleanup_m1_seed(migration_db_session)
