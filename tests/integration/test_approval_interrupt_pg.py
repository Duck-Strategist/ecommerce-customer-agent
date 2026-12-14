"""Real PostgreSQL 16 integration tests for M3 PR-06 3-node HITL interrupt & chat gating.

Covers SPEC §3, §5.2, §6.2, §7.1 and M3_PLAN PR-06 acceptance criteria:
- Real FencedAsyncPostgresSaver persists & replays wait_approval_node with ZERO side effects.
- Longest path stays within MAX_TURN_HOPS = 6 and explicit recursion_limit.
- Production resume disabled without injected test stand-in.
- interrupt_ready_at written only after out-of-tx checkpoint probe confirms matching interrupt.
- Business-gate-only and graph-interrupt-only both block new customer turns from entering graph.
- Original key retry recovers committed after-sales submission without creating a 2nd ticket.
- Concurrent thread occupation yields 409 thread_busy while new conversations & order reads work.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.after_sales import AfterSalesTicket, RiskAssessment
from ecommerce_customer_agent.db.models.approval import ApprovalRequest
from ecommerce_customer_agent.db.models.audit_log import AuditLog
from ecommerce_customer_agent.db.models.conversation import Conversation, Message
from ecommerce_customer_agent.db.repositories.conversations import ConversationRepository
from ecommerce_customer_agent.db.repositories.orders import OrderRepository
from ecommerce_customer_agent.db.session import create_session_factory
from ecommerce_customer_agent.graph.after_sales_agent import (
    DEFAULT_GRAPH_RECURSION_LIMIT,
    build_after_sales_approval_graph,
    inspect_matching_approval_interrupt,
    mark_approval_interrupt_ready_and_persist_wait_reply,
    probe_thread_has_pending_interrupt,
)
from ecommerce_customer_agent.graph.approval_nodes import (
    AFTER_SALES_SUBMISSION_SERVICE_CONFIG_KEY,
    REVALIDATE_EXECUTOR_CONFIG_KEY,
    TRACE_ID_CONFIG_KEY,
)
from ecommerce_customer_agent.graph.checkpoint_schema import setup_checkpoint_tables
from ecommerce_customer_agent.graph.checkpointer import (
    APPROVAL_LEASE_CONFIG_KEY,
    THREAD_LEASE_CONFIG_KEY,
    FencedAsyncPostgresSaver,
)
from ecommerce_customer_agent.graph.focus import (
    FLOW_STEP_AWAITING_CONFIRMATION,
    FLOW_TYPE_AFTER_SALES,
)
from ecommerce_customer_agent.graph.state import MAX_TURN_HOPS
from ecommerce_customer_agent.services.after_sales import (
    AFTER_SALES_ACTION_TYPE,
    AfterSalesPreparationService,
    AfterSalesSubmissionService,
)
from ecommerce_customer_agent.services.approval_lease import ApprovalLeaseManager
from ecommerce_customer_agent.services.chat_turn_service import (
    ChatTurnService,
    TurnExecutionInput,
    TurnExecutionOutput,
)
from ecommerce_customer_agent.services.conversation_service import (
    ConversationService,
    compute_request_digest,
    derive_turn_idempotency_key,
)
from ecommerce_customer_agent.services.order_service import OrderService
from ecommerce_customer_agent.services.thread_lease import ThreadBusyError, ThreadLeaseManager
from tests.integration._db_cleanup import cleanup_m1_test_tables
from tests.integration._m3_scenarios import seed_m3_synthetic_scenarios


def _principal_a() -> Principal:
    return Principal(user_id="USER-A", role="customer", scope="customer")


def _psycopg_dsn(sqlalchemy_url: str) -> str:
    return sqlalchemy_url.replace("postgresql+psycopg://", "postgresql://", 1)


async def test_three_node_interrupt_zero_side_effect_replay_and_six_hop_budget(
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Verify real Saver interrupt, readiness, zero-side-effect replay, and <= 6 hops."""
    await setup_checkpoint_tables(
        test_settings.sqlalchemy_migration_database_url,
        app_role=test_settings.db_app_role,
    )
    await cleanup_m1_test_tables(migration_db_session)
    pg_now: datetime = (
        (await migration_db_session.execute(text("SELECT clock_timestamp()")))
        .scalar_one()
        .astimezone(UTC)
    )
    handles = await seed_m3_synthetic_scenarios(
        migration_db_session,
        settings=test_settings,
        reference_time=pg_now,
    )
    factory = create_session_factory(app_db_engine)
    prep_svc = AfterSalesPreparationService.from_settings(factory, test_settings)
    sub_svc = AfterSalesSubmissionService.from_settings(factory, test_settings)
    thr_mgr = ThreadLeaseManager(factory, ttl_seconds=60.0)
    apr_mgr = ApprovalLeaseManager(factory, worker_id="test-recovery", ttl_seconds=60.0)
    principal = _principal_a()
    dsn = _psycopg_dsn(test_settings.sqlalchemy_database_url)

    conv_id = f"conv_hitl_{uuid.uuid4().hex[:10]}"
    thread_id = f"thr_hitl_{uuid.uuid4().hex[:10]}"

    try:
        app_db_session.add(
            Conversation(
                conversation_id=conv_id,
                thread_id=thread_id,
                user_id="USER-A",
                status="active",
            )
        )
        await app_db_session.flush()
        # Insert originating user message so readiness helper marks it completed
        app_db_session.add(
            Message(
                message_id=f"msg_{uuid.uuid4().hex[:20]}",
                conversation_id=conv_id,
                role="user",
                content="确认退货",
                trace_id="tr_hitl_submit",
                idempotency_key=derive_turn_idempotency_key(
                    conversation_id=conv_id,
                    client_message_id="cmsg_hitl_confirm",
                    role="user",
                ),
                client_message_id="cmsg_hitl_confirm",
                turn_status="running",
            )
        )
        await app_db_session.commit()
        await app_db_session.close()

        lease = await thr_mgr.acquire(thread_id=thread_id, operation_type="chat")
        assert lease is not None

        prep = await prep_svc.prepare_confirmation(
            principal=principal,
            conversation_id=conv_id,
            source_client_message_id="cmsg_hitl_prep",
            lease=lease,
            order_id=handles.r1_boundary_order_id,
            order_item_id=handles.r1_above_item_id,  # 500.01 -> R1 -> require_review
            ticket_type="return_refund",
            reason_code="normal",
            reason="屏幕亮度不均匀",
            trace_id="tr_hitl_prep",
        )
        assert prep.ok and prep.confirmation_id is not None and prep.action_id is not None

        async with await AsyncConnection.connect(
            dsn, autocommit=True, row_factory=dict_row
        ) as conn:
            saver = FencedAsyncPostgresSaver(conn)
            graph = build_after_sales_approval_graph(checkpointer=saver)

            run_cfg: RunnableConfig = {
                "recursion_limit": DEFAULT_GRAPH_RECURSION_LIMIT,
                "configurable": {
                    "thread_id": thread_id,
                    "principal": principal,
                    THREAD_LEASE_CONFIG_KEY: lease,
                    AFTER_SALES_SUBMISSION_SERVICE_CONFIG_KEY: sub_svc,
                    TRACE_ID_CONFIG_KEY: "tr_hitl_submit",
                },
            }
            initial_state: dict[str, Any] = {
                "messages": [HumanMessage(content="确认退货")],
                "user_id": principal.user_id,
                "conversation_id": conv_id,
                "thread_id": thread_id,
                "client_message_id": "cmsg_hitl_confirm",
                "active_flow": {
                    "flow_type": FLOW_TYPE_AFTER_SALES,
                    "action_type": AFTER_SALES_ACTION_TYPE,
                    "confirmation_id": prep.confirmation_id,
                    "action_id": prep.action_id,
                    "order_id": handles.r1_boundary_order_id,
                    "order_item_id": handles.r1_above_item_id,
                    "step": FLOW_STEP_AWAITING_CONFIRMATION,
                    "turns_idle": 0,
                },
            }

            # 1. Invoke graph -> Tx-1 commits & pauses at wait_approval_node
            await graph.ainvoke(initial_state, config=run_cfg)

            # Check DB before readiness mark: approval exists with interrupt_ready_at IS NULL
            apr = (
                await app_db_session.execute(
                    select(ApprovalRequest).where(ApprovalRequest.action_id == prep.action_id)
                )
            ).scalar_one()
            assert apr.status == "pending"
            assert apr.interrupt_ready_at is None
            approval_id = apr.approval_id
            ticket_id = apr.ticket_id
            assessment_id = apr.assessment_id
            await app_db_session.close()

            # 2. Out-of-tx checkpoint probe finds matching reviewer interrupt
            matched = await inspect_matching_approval_interrupt(
                graph,
                thread_id=thread_id,
                expected_approval_id=approval_id,
                expected_action_id=prep.action_id,
            )
            assert matched is not None
            assert matched["approval_id"] == approval_id
            assert matched["action_id"] == prep.action_id
            assert matched["pending_actor"] == "reviewer"

            # 3. Mark interrupt_ready_at + persist waiting reply under active thread lease
            marked = await mark_approval_interrupt_ready_and_persist_wait_reply(
                factory,
                lease=lease,
                approval_id=approval_id,
                conversation_id=conv_id,
                client_message_id="cmsg_hitl_confirm",
                waiting_reply_text="您的售后申请已提交人工审核，请耐心等待审核结果。",
                trace_id="tr_hitl_submit",
            )
            assert marked is True
            await thr_mgr.release(lease)

            # Snapshot row counts before replay
            before_counts = (
                (
                    await app_db_session.execute(select(func.count(AfterSalesTicket.ticket_id)))
                ).scalar_one(),
                (
                    await app_db_session.execute(select(func.count(RiskAssessment.assessment_id)))
                ).scalar_one(),
                (
                    await app_db_session.execute(select(func.count(ApprovalRequest.approval_id)))
                ).scalar_one(),
                (await app_db_session.execute(select(func.count(AuditLog.audit_id)))).scalar_one(),
            )
            await app_db_session.close()

            # Simulate persisted reviewer decision so dual lease can be claimed for resume
            await migration_db_session.execute(
                text(
                    "UPDATE approval_requests "
                    "SET status = 'approved', decided_at = clock_timestamp() "
                    "WHERE approval_id = :aid"
                ),
                {"aid": approval_id},
            )
            await migration_db_session.commit()

            dual = await apr_mgr.acquire_dual_leases(
                approval_id=approval_id,
                thread_lease_manager=thr_mgr,
                mode="resume",
            )
            assert dual is not None

            # 4. Production resume without test revalidate_executor MUST be rejected
            no_exec_cfg: RunnableConfig = {
                "recursion_limit": DEFAULT_GRAPH_RECURSION_LIMIT,
                "configurable": {
                    "thread_id": thread_id,
                    "principal": principal,
                    THREAD_LEASE_CONFIG_KEY: dual.thread_lease,
                    APPROVAL_LEASE_CONFIG_KEY: dual.approval_lease,
                    AFTER_SALES_SUBMISSION_SERVICE_CONFIG_KEY: sub_svc,
                },
            }
            with pytest.raises(RuntimeError, match="Production approval resume is disabled"):
                await graph.ainvoke(
                    Command(resume={"approval_id": approval_id, "decision_ref": "approved"}),
                    config=no_exec_cfg,
                )

            # 5. Resume with stand-in executor -> wait_approval_node replays with 0 side effects
            async def _fake_tx3_executor(
                ctx: dict[str, Any],
                ref: dict[str, Any],
                _cfg: RunnableConfig,
            ) -> dict[str, Any]:
                assert ctx["approval_id"] == approval_id
                assert ref["decision_ref"] == "approved"
                return {
                    "approval_id": approval_id,
                    "ticket_id": ticket_id,
                    "summary": (
                        f"审核已通过，售后单 {ticket_id} 进入模拟处理队列（状态：processing）。"
                    ),
                }

            resume_cfg: RunnableConfig = {
                "recursion_limit": DEFAULT_GRAPH_RECURSION_LIMIT,
                "configurable": {
                    "thread_id": thread_id,
                    "principal": principal,
                    THREAD_LEASE_CONFIG_KEY: dual.thread_lease,
                    APPROVAL_LEASE_CONFIG_KEY: dual.approval_lease,
                    AFTER_SALES_SUBMISSION_SERVICE_CONFIG_KEY: sub_svc,
                    REVALIDATE_EXECUTOR_CONFIG_KEY: _fake_tx3_executor,
                },
            }
            final_state = await graph.ainvoke(
                Command(resume={"approval_id": approval_id, "decision_ref": "approved"}),
                config=resume_cfg,
            )

            # Assert 6-hop budget respected and pending_interrupt cleared
            assert int(final_state["turn_guard_counter"]) <= MAX_TURN_HOPS
            assert final_state["pending_interrupt"] is None
            assert final_state["approval_context"] is None
            assert ticket_id in str(final_state["final_response"])

            # Assert ZERO side-effect duplication on wait_approval_node replay
            after_counts = (
                (
                    await app_db_session.execute(select(func.count(AfterSalesTicket.ticket_id)))
                ).scalar_one(),
                (
                    await app_db_session.execute(select(func.count(RiskAssessment.assessment_id)))
                ).scalar_one(),
                (
                    await app_db_session.execute(select(func.count(ApprovalRequest.approval_id)))
                ).scalar_one(),
                (await app_db_session.execute(select(func.count(AuditLog.audit_id)))).scalar_one(),
            )
            assert after_counts == before_counts
            assert (
                await app_db_session.execute(
                    select(ApprovalRequest.assessment_id).where(
                        ApprovalRequest.approval_id == approval_id
                    )
                )
            ).scalar_one() == assessment_id

            await thr_mgr.release(dual.thread_lease)
    finally:
        await app_db_session.close()
        await cleanup_m1_test_tables(migration_db_session)


async def test_chat_gate_business_only_interrupt_only_retry_and_thread_busy(
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Verify business-only gate, interrupt-only gate, retry recovery, and 409 thread_busy."""
    await setup_checkpoint_tables(
        test_settings.sqlalchemy_migration_database_url,
        app_role=test_settings.db_app_role,
    )
    await cleanup_m1_test_tables(migration_db_session)
    pg_now: datetime = (
        (await migration_db_session.execute(text("SELECT clock_timestamp()")))
        .scalar_one()
        .astimezone(UTC)
    )
    handles = await seed_m3_synthetic_scenarios(
        migration_db_session,
        settings=test_settings,
        reference_time=pg_now,
    )
    factory = create_session_factory(app_db_engine)
    prep_svc = AfterSalesPreparationService.from_settings(factory, test_settings)
    sub_svc = AfterSalesSubmissionService.from_settings(factory, test_settings)
    thr_mgr = ThreadLeaseManager(factory, ttl_seconds=60.0)
    hmac_secret = test_settings.hmac_signing_secret.get_secret_value()
    chat_svc = ChatTurnService(factory, thr_mgr, hmac_secret=hmac_secret)
    principal = _principal_a()
    dsn = _psycopg_dsn(test_settings.sqlalchemy_database_url)

    try:
        async with factory() as s:
            conv_dto = await ConversationService(
                ConversationRepository(s), hmac_secret=hmac_secret
            ).create_conversation(principal)
            await s.commit()
        conv_id = conv_dto.conversation_id
        thread_id = conv_dto.thread_id

        lease = await thr_mgr.acquire(thread_id=thread_id, operation_type="chat")
        assert lease is not None

        prep = await prep_svc.prepare_confirmation(
            principal=principal,
            conversation_id=conv_id,
            source_client_message_id="cmsg_gate_prep",
            lease=lease,
            order_id=handles.r1_boundary_order_id,
            order_item_id=handles.r1_above_item_id,
            ticket_type="return_refund",
            reason_code="normal",
            reason="门禁测试",
            trace_id="tr_gate_prep",
        )
        assert prep.ok and prep.confirmation_id is not None and prep.action_id is not None

        # Simulate unfinished user turn where Tx-1 committed BEFORE assistant reply was written
        app_db_session.add(
            Message(
                message_id=f"msg_{uuid.uuid4().hex[:20]}",
                conversation_id=conv_id,
                role="user",
                content="确认退货",
                trace_id="tr_gate_submit",
                idempotency_key=derive_turn_idempotency_key(
                    conversation_id=conv_id,
                    client_message_id="cmsg_gate_confirm",
                    role="user",
                ),
                client_message_id="cmsg_gate_confirm",
                request_digest=compute_request_digest("确认退货", hmac_secret),
                turn_status="running",
            )
        )
        await app_db_session.commit()
        await app_db_session.close()

        async with await AsyncConnection.connect(
            dsn, autocommit=True, row_factory=dict_row
        ) as conn:
            saver = FencedAsyncPostgresSaver(conn)
            graph = build_after_sales_approval_graph(checkpointer=saver)

            run_cfg: RunnableConfig = {
                "recursion_limit": DEFAULT_GRAPH_RECURSION_LIMIT,
                "configurable": {
                    "thread_id": thread_id,
                    "principal": principal,
                    THREAD_LEASE_CONFIG_KEY: lease,
                    AFTER_SALES_SUBMISSION_SERVICE_CONFIG_KEY: sub_svc,
                    TRACE_ID_CONFIG_KEY: "tr_gate_submit",
                },
            }
            await graph.ainvoke(
                {
                    "messages": [HumanMessage(content="确认退货")],
                    "user_id": principal.user_id,
                    "conversation_id": conv_id,
                    "thread_id": thread_id,
                    "client_message_id": "cmsg_gate_confirm",
                    "active_flow": {
                        "flow_type": FLOW_TYPE_AFTER_SALES,
                        "action_type": AFTER_SALES_ACTION_TYPE,
                        "confirmation_id": prep.confirmation_id,
                        "action_id": prep.action_id,
                        "order_id": handles.r1_boundary_order_id,
                        "order_item_id": handles.r1_above_item_id,
                        "step": FLOW_STEP_AWAITING_CONFIRMATION,
                        "turns_idle": 0,
                    },
                },
                config=run_cfg,
            )
            await thr_mgr.release(lease)

            graph_calls = 0

            class _CountingExecutor:
                async def execute(self, turn_input: TurnExecutionInput) -> TurnExecutionOutput:
                    nonlocal graph_calls
                    graph_calls += 1
                    return TurnExecutionOutput(content="should not run")

            # 1. Retry original client_message_id recovers committed after-sales submit (0 runs)
            recovered = await chat_svc.execute_turn(
                principal=principal,
                conversation_id=conv_id,
                client_message_id="cmsg_gate_confirm",
                raw_content="确认退货",
                trace_id="tr_gate_retry",
                executor=_CountingExecutor(),
            )
            assert recovered.replayed is True
            assert recovered.result_code == "awaiting_approval_wait"
            assert graph_calls == 0

            # 2. Case A: Business gate ONLY (no interrupt checker) blocks new customer turn
            gated_biz = await chat_svc.execute_turn(
                principal=principal,
                conversation_id=conv_id,
                client_message_id="cmsg_new_biz_only",
                raw_content="审核好了吗？",
                trace_id="tr_new_biz",
                executor=_CountingExecutor(),
                has_pending_interrupt=None,
            )
            assert gated_biz.result_code == "awaiting_approval_wait"
            assert graph_calls == 0

            # 3. Case B: Graph interrupt ONLY (clear business gate) STILL blocks new customer turn
            await migration_db_session.execute(
                text(
                    "UPDATE conversations "
                    "SET status = 'active', active_pending_approval_id = NULL "
                    "WHERE conversation_id = :cid"
                ),
                {"cid": conv_id},
            )
            await migration_db_session.commit()

            gated_intr = await chat_svc.execute_turn(
                principal=principal,
                conversation_id=conv_id,
                client_message_id="cmsg_new_intr_only",
                raw_content="再问一下",
                trace_id="tr_new_intr",
                executor=_CountingExecutor(),
                has_pending_interrupt=lambda tid: probe_thread_has_pending_interrupt(graph, tid),
            )
            assert gated_intr.result_code == "awaiting_approval_wait"
            assert graph_calls == 0

            # 4. Concurrent thread occupation raises ThreadBusyError (409); other convs work
            held_lease = await thr_mgr.acquire(thread_id=thread_id, operation_type="chat")
            assert held_lease is not None
            with pytest.raises(ThreadBusyError):
                await chat_svc.execute_turn(
                    principal=principal,
                    conversation_id=conv_id,
                    client_message_id="cmsg_busy_1",
                    raw_content="并发消息",
                    trace_id="tr_busy_1",
                    executor=_CountingExecutor(),
                )

            # New conversation & own order read remain fully available!
            async with factory() as s2:
                other_conv = await ConversationService(
                    ConversationRepository(s2), hmac_secret=hmac_secret
                ).create_conversation(principal)
                await s2.commit()
                assert other_conv.conversation_id != conv_id
                orders = await OrderService(
                    OrderRepository(s2), AddressCipher.from_settings(test_settings)
                ).list_orders(principal)
                assert len(orders) >= 2

            await thr_mgr.release(held_lease)
    finally:
        await app_db_session.close()
        await cleanup_m1_test_tables(migration_db_session)
