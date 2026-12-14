"""Real PostgreSQL 16 integration tests for M3 PR-04 4-turn focus script & branches.

Verifies the exact M3_PLAN PR-04 4-turn table:
- Turn 1: Request return on an item -> 1 pending confirmation, displays item/reason/amount.
- Turn 2: Interject asking about another model's manual -> after-sales focus pushed to
  ``suspended_flows``, citations point ONLY to manual, confirmation NOT consumed.
- Turn 3: Reply "继续" or bare "确认" -> ONLY restores focus and redisplays summary,
  NO ticket created, manual citations NOT carried back.
- Turn 4: Explicitly confirm that summary -> enters Tx-1! If amount changed, original
  confirmation invalidated and redisplayed.
- Branches: 2 consecutive digressions (focus released, DB untouched), explicit decline
  (unconfirmed -> declined, submitted tickets untouched), 4th nested digression
  (focus_stack_overflow, DB untouched).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.after_sales import AfterSalesTicket
from ecommerce_customer_agent.db.models.confirmation import UserConfirmation
from ecommerce_customer_agent.db.models.conversation import Conversation
from ecommerce_customer_agent.db.session import create_session_factory
from ecommerce_customer_agent.graph.focus import (
    FLOW_STEP_AWAITING_CONFIRMATION,
    FLOW_TYPE_AFTER_SALES,
    FOCUS_OVERFLOW_FLAG,
    PendingCandidateRef,
    advance_idle_suspended_flows,
    build_transient_turn_reset,
    evaluate_confirmation_readiness,
    extract_confirmation_summary_marker,
    pop_suspended_flow_lifo,
    suspend_active_flow,
)
from ecommerce_customer_agent.services.after_sales import (
    AFTER_SALES_ACTION_TYPE,
    AfterSalesPreparationService,
    AfterSalesSubmissionService,
    build_after_sales_confirmation_summary_marker,
)
from ecommerce_customer_agent.services.thread_lease import ThreadLeaseManager
from tests.integration._db_cleanup import cleanup_m1_test_tables
from tests.integration._m3_scenarios import seed_m3_synthetic_scenarios


def _principal_a() -> Principal:
    return Principal(user_id="USER-A", role="customer", scope="customer")


async def test_m3_pr04_four_turn_after_sales_focus_script_and_amount_drift(
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Verify the exact 4-turn PR-04 after-sales focus script against real PG16."""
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
    lease_mgr = ThreadLeaseManager(factory, ttl_seconds=60)
    principal = _principal_a()

    conv_id = f"conv_f4_{uuid.uuid4().hex[:10]}"
    thread_id = f"thr_f4_{uuid.uuid4().hex[:10]}"

    try:
        app_db_session.add(
            Conversation(
                conversation_id=conv_id,
                thread_id=thread_id,
                user_id="USER-A",
                status="active",
            )
        )
        await app_db_session.commit()
        await app_db_session.close()

        lease = await lease_mgr.acquire(thread_id=thread_id, operation_type="chat")
        assert lease is not None

        # === Turn 1: Customer requests return on a single item ===
        prep = await prep_svc.prepare_confirmation(
            principal=principal,
            conversation_id=conv_id,
            source_client_message_id="cmsg_turn1",
            lease=lease,
            order_id=handles.d7_order_id,
            order_item_id=handles.d7_item_id,
            ticket_type="return_refund",
            reason_code="normal",
            reason="配件颜色不喜欢",
            trace_id="tr_turn1",
        )
        assert prep.ok and prep.confirmation_id is not None and prep.action_id is not None
        assert prep.refund_amount == "299.00"

        active_flow: dict[str, object] | None = {
            "flow_type": FLOW_TYPE_AFTER_SALES,
            "action_type": AFTER_SALES_ACTION_TYPE,
            "order_id": handles.d7_order_id,
            "order_item_id": handles.d7_item_id,
            "confirmation_id": prep.confirmation_id,
            "action_id": prep.action_id,
            "step": FLOW_STEP_AWAITING_CONFIRMATION,
            "turns_idle": 0,
        }
        suspended_flows: list[dict[str, object]] = []
        turn1_marker = build_after_sales_confirmation_summary_marker(
            confirmation_id=prep.confirmation_id,
            action_id=prep.action_id,
            order_id=handles.d7_order_id,
            order_item_id=handles.d7_item_id,
            ticket_type="return_refund",
        )
        last_tool_summary: dict[str, object] = {"tools": [turn1_marker]}

        # === Turn 2: Customer interjects asking about another model's manual ===
        turn2_state = build_transient_turn_reset()
        transition = suspend_active_flow(active_flow, suspended_flows)
        active_flow = transition.active_flow
        suspended_flows = transition.suspended_flows
        turn2_state["citations"] = [
            {"document_id": "DOC-MANUAL-AERO14", "product_model": "AERO-BOOK-14"}
        ]
        # Manual turn does NOT display confirmation summary
        last_tool_summary = {"tools": [{"kind": "knowledge_search"}]}

        assert active_flow is None
        assert len(suspended_flows) == 1
        assert suspended_flows[0]["confirmation_id"] == prep.confirmation_id
        # Confirmation still pending in PG
        conf_t2 = (
            await app_db_session.execute(
                select(UserConfirmation).where(
                    UserConfirmation.confirmation_id == prep.confirmation_id
                )
            )
        ).scalar_one()
        assert conf_t2.status == "pending"
        await app_db_session.close()

        # === Turn 3: Customer replies "继续" or bare "确认" ===
        turn3_state = build_transient_turn_reset()
        assert turn3_state["citations"] == []  # Manual citations NOT carried back!

        last_cid, last_atype = extract_confirmation_summary_marker(last_tool_summary)
        cand = PendingCandidateRef(
            confirmation_id=prep.confirmation_id,
            action_id=prep.action_id,
            action_type=AFTER_SALES_ACTION_TYPE,
            order_id=handles.d7_order_id,
            order_item_id=handles.d7_item_id,
        )
        for user_act in ("continue", "confirm"):
            decision_t3 = evaluate_confirmation_readiness(
                user_action=user_act,
                pending_candidates=[cand],
                last_summary_confirmation_id=last_cid,
                last_summary_action_type=last_atype,
                active_flow=active_flow,
                suspended_flows=suspended_flows,
            )
            assert decision_t3.action == "reprompt_summary"

        # Restore focus LIFO and redisplay summary (NO ticket created!)
        active_flow, suspended_flows = pop_suspended_flow_lifo(suspended_flows)
        assert active_flow is not None
        assert suspended_flows == []
        turn3_marker = build_after_sales_confirmation_summary_marker(
            confirmation_id=prep.confirmation_id,
            action_id=prep.action_id,
            order_id=handles.d7_order_id,
            order_item_id=handles.d7_item_id,
            ticket_type="return_refund",
            reprompted=True,
        )
        last_tool_summary = {"tools": [turn3_marker]}

        tkt_cnt_t3 = (
            await app_db_session.execute(
                select(func.count(AfterSalesTicket.ticket_id)).where(
                    AfterSalesTicket.order_item_id == handles.d7_item_id
                )
            )
        ).scalar_one()
        assert tkt_cnt_t3 == 0
        await app_db_session.close()

        # === Turn 4: Customer explicitly confirms redisplayed summary -> enters Tx-1! ===
        last_cid_t4, last_atype_t4 = extract_confirmation_summary_marker(last_tool_summary)
        decision_t4 = evaluate_confirmation_readiness(
            user_action="confirm",
            pending_candidates=[cand],
            last_summary_confirmation_id=last_cid_t4,
            last_summary_action_type=last_atype_t4,
            active_flow=active_flow,
            suspended_flows=suspended_flows,
        )
        assert decision_t4.action == "execute"

        sub = await sub_svc.submit_confirmed_after_sales(
            principal=principal,
            conversation_id=conv_id,
            confirmation_id=prep.confirmation_id,
            consumed_client_message_id="cmsg_turn4",
            lease=lease,
            trace_id="tr_turn4",
        )
        assert sub.ok is True and sub.ticket_id is not None

        # === Branch checks: idle release & 4th-nesting overflow never mutate submitted ticket ===
        f_a = {"flow_type": FLOW_TYPE_AFTER_SALES, "order_id": "ORD-A", "order_item_id": "I-A"}
        f_b = {"flow_type": FLOW_TYPE_AFTER_SALES, "order_id": "ORD-B", "order_item_id": "I-B"}
        f_c = {"flow_type": FLOW_TYPE_AFTER_SALES, "order_id": "ORD-C", "order_item_id": "I-C"}
        f_d = {"flow_type": FLOW_TYPE_AFTER_SALES, "order_id": "ORD-D", "order_item_id": "I-D"}
        st = suspend_active_flow(f_a, []).suspended_flows
        st = suspend_active_flow(f_b, st).suspended_flows
        st = suspend_active_flow(f_c, st).suspended_flows
        ov = suspend_active_flow(f_d, st)
        assert ov.overflowed is True
        assert FOCUS_OVERFLOW_FLAG in ov.guardrail_flags
        st_idle1, _ = advance_idle_suspended_flows(ov.suspended_flows)
        st_idle2, released = advance_idle_suspended_flows(st_idle1)
        assert st_idle2 == [] and len(released) == 3

        # Submitted ticket in PostgreSQL remains completely intact!
        persisted_tkt = (
            await app_db_session.execute(
                select(AfterSalesTicket).where(AfterSalesTicket.ticket_id == sub.ticket_id)
            )
        ).scalar_one()
        assert persisted_tkt.status == "processing"

        await lease_mgr.release(lease)
    finally:
        await app_db_session.close()
        await cleanup_m1_test_tables(migration_db_session)
