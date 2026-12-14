"""Real PostgreSQL 16 integration tests for M3 PR-03 Tx-1, concurrency, rollback, and settlement.

Covers SPEC §5.1-§5.3, §6.1, §10.2 (M3-01..M3-04) and M3_PLAN PR-03.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.after_sales import AfterSalesTicket, RiskAssessment
from ecommerce_customer_agent.db.models.approval import ApprovalRequest
from ecommerce_customer_agent.db.models.audit_log import AuditLog
from ecommerce_customer_agent.db.models.confirmation import UserConfirmation
from ecommerce_customer_agent.db.models.conversation import Conversation
from ecommerce_customer_agent.db.session import create_session_factory
from ecommerce_customer_agent.guardrails.risk_engine import (
    RULE_R1_HIGH_AMOUNT,
    RULE_R4_FREQUENT_REFUNDS,
)
from ecommerce_customer_agent.services.after_sales import (
    AfterSalesPreparationService,
    AfterSalesSettlementService,
    AfterSalesSubmissionResult,
    AfterSalesSubmissionService,
)
from ecommerce_customer_agent.services.thread_lease import ThreadLease, ThreadLeaseManager
from tests.integration._db_cleanup import cleanup_m1_test_tables
from tests.integration._m3_scenarios import seed_m3_synthetic_scenarios


def _principal_a() -> Principal:
    return Principal(user_id="USER-A", role="customer", scope="customer")


async def _create_conversation(
    session: AsyncSession,
    *,
    user_id: str = "USER-A",
) -> tuple[str, str]:
    conv_id = f"conv_tx1_{uuid.uuid4().hex[:10]}"
    thread_id = f"thr_tx1_{uuid.uuid4().hex[:10]}"
    session.add(
        Conversation(
            conversation_id=conv_id,
            thread_id=thread_id,
            user_id=user_id,
            status="active",
        )
    )
    await session.commit()
    return conv_id, thread_id


async def test_tx1_low_risk_auto_approve_replay_exchange_null_r4_and_settlement(
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Verify low-risk auto_approve -> processing, replay, non-refund NULL R4, and settlement."""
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
    settle_svc = AfterSalesSettlementService(factory)
    lease_mgr = ThreadLeaseManager(factory, ttl_seconds=60)
    principal = _principal_a()

    try:
        conv_id, thread_id = await _create_conversation(app_db_session)
        await app_db_session.close()
        lease = await lease_mgr.acquire(thread_id=thread_id, operation_type="chat")
        assert lease is not None

        # 1. Low-risk 500.00 return_refund (1 prior refund -> count=2 < 3 -> auto_approve)
        prep = await prep_svc.prepare_confirmation(
            principal=principal,
            conversation_id=conv_id,
            source_client_message_id="cmsg_p1",
            lease=lease,
            order_id=handles.r1_boundary_order_id,
            order_item_id=handles.r1_below_item_id,
            ticket_type="return_refund",
            reason_code="normal",
            reason="尺寸不合适",
            trace_id="tr_p1",
        )
        assert prep.ok and prep.confirmation_id is not None

        sub1 = await sub_svc.submit_confirmed_after_sales(
            principal=principal,
            conversation_id=conv_id,
            confirmation_id=prep.confirmation_id,
            consumed_client_message_id="cmsg_c1",
            lease=lease,
            trace_id="tr_c1",
        )
        assert sub1.ok is True
        assert sub1.decision == "auto_approve"
        assert sub1.risk_level == "low"
        assert sub1.ticket_status == "processing"
        assert sub1.refund_requests_30d == 2
        assert sub1.ticket_id is not None
        assert sub1.approval_id is None

        # Replay with same consumed_client_message_id returns identical result without duplicating
        sub_replay = await sub_svc.submit_confirmed_after_sales(
            principal=principal,
            conversation_id=conv_id,
            confirmation_id=prep.confirmation_id,
            consumed_client_message_id="cmsg_c1",
            lease=lease,
            trace_id="tr_c1_replay",
        )
        assert sub_replay.ok is True
        assert sub_replay.replayed is True
        assert sub_replay.ticket_id == sub1.ticket_id
        assert sub_replay.assessment_id == sub1.assessment_id
        assert sub_replay.refund_requests_30d == 2

        # Different turn cannot reuse consumed confirmation
        sub_other = await sub_svc.submit_confirmed_after_sales(
            principal=principal,
            conversation_id=conv_id,
            confirmation_id=prep.confirmation_id,
            consumed_client_message_id="cmsg_c2_other",
            lease=lease,
            trace_id="tr_c2_other",
        )
        assert sub_other.ok is False
        assert sub_other.error_code == "confirmation_already_consumed"

        # 2. Simulated settlement: processing -> completed (idempotent on replay)
        s1 = await settle_svc.settle_processing_ticket(
            ticket_id=sub1.ticket_id,
            target_status="completed",
            outcome_reason="simulated_refund_done",
        )
        assert s1.ok is True and s1.replayed is False and s1.status == "completed"

        s2 = await settle_svc.settle_processing_ticket(
            ticket_id=sub1.ticket_id,
            target_status="completed",
            outcome_reason="simulated_refund_done",
        )
        assert s2.ok is True and s2.replayed is True and s2.status == "completed"

        settle_audits = (
            await app_db_session.execute(
                select(func.count(AuditLog.audit_id)).where(
                    AuditLog.resource_id == sub1.ticket_id,
                    AuditLog.action == "after_sales_simulated_completed",
                )
            )
        ).scalar_one()
        assert settle_audits == 1

        # 3. Non-refund exchange persists refund_requests_30d IS NULL (SPEC §6.1)
        prep_ex = await prep_svc.prepare_confirmation(
            principal=principal,
            conversation_id=conv_id,
            source_client_message_id="cmsg_ex_p",
            lease=lease,
            order_id=handles.d15_order_id,
            order_item_id=handles.d15_item_id,
            ticket_type="exchange",
            reason_code="quality",
            reason="外壳有划痕",
            trace_id="tr_ex_p",
        )
        assert prep_ex.ok and prep_ex.confirmation_id is not None
        sub_ex = await sub_svc.submit_confirmed_after_sales(
            principal=principal,
            conversation_id=conv_id,
            confirmation_id=prep_ex.confirmation_id,
            consumed_client_message_id="cmsg_ex_c",
            lease=lease,
            trace_id="tr_ex_c",
        )
        assert sub_ex.ok is True
        assert sub_ex.decision == "auto_approve"
        assert sub_ex.refund_amount == "0.00"
        assert sub_ex.refund_requests_30d is None
        asm_ex = (
            await app_db_session.execute(
                select(RiskAssessment).where(RiskAssessment.assessment_id == sub_ex.assessment_id)
            )
        ).scalar_one()
        assert asm_ex.refund_requests_30d is None

        await lease_mgr.release(lease)
    finally:
        await app_db_session.close()
        await cleanup_m1_test_tables(migration_db_session)


async def test_tx1_high_risk_step_by_step_fault_injection_rollback(
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Inject faults at every Tx-1 write stage and verify full atomic rollback (M3-04)."""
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
    lease_mgr = ThreadLeaseManager(factory, ttl_seconds=60)
    principal = _principal_a()

    try:
        conv_id, thread_id = await _create_conversation(app_db_session)
        await app_db_session.close()
        lease = await lease_mgr.acquire(thread_id=thread_id, operation_type="chat")
        assert lease is not None

        prep = await prep_svc.prepare_confirmation(
            principal=principal,
            conversation_id=conv_id,
            source_client_message_id="cmsg_fault_p",
            lease=lease,
            order_id=handles.r1_boundary_order_id,
            order_item_id=handles.r1_above_item_id,  # 500.01 -> R1 -> require_review
            ticket_type="return_refund",
            reason_code="normal",
            reason="高额退货回滚验证",
            trace_id="tr_fault_p",
        )
        assert prep.ok and prep.confirmation_id is not None

        fault_stages = (
            "after_claim_confirmation",
            "after_insert_ticket",
            "after_insert_assessment",
            "after_insert_approval",
            "after_set_conversation_gate",
            "after_append_audit",
        )
        for target_stage in fault_stages:

            def _boom(stage: str, expected: str = target_stage) -> None:
                if stage == expected:
                    raise RuntimeError(f"injected_fault:{expected}")

            faulty_svc = AfterSalesSubmissionService.from_settings(
                factory,
                test_settings,
                fault_hook=_boom,
            )
            with pytest.raises(RuntimeError, match=f"injected_fault:{target_stage}"):
                await faulty_svc.submit_confirmed_after_sales(
                    principal=principal,
                    conversation_id=conv_id,
                    confirmation_id=prep.confirmation_id,
                    consumed_client_message_id="cmsg_fault_c",
                    lease=lease,
                    trace_id=f"tr_fault_{target_stage}",
                )

            # Assert complete rollback: confirmation still pending, zero new rows, gate untouched
            await app_db_session.close()
            conf = (
                await app_db_session.execute(
                    select(UserConfirmation).where(
                        UserConfirmation.confirmation_id == prep.confirmation_id
                    )
                )
            ).scalar_one()
            assert conf.status == "pending"
            assert conf.consumed_client_message_id is None

            conv = (
                await app_db_session.execute(
                    select(Conversation).where(Conversation.conversation_id == conv_id)
                )
            ).scalar_one()
            assert conv.status == "active"
            assert conv.active_pending_approval_id is None

            tkt_cnt = (
                await app_db_session.execute(select(func.count(AfterSalesTicket.ticket_id)))
            ).scalar_one()
            asm_cnt = (
                await app_db_session.execute(select(func.count(RiskAssessment.assessment_id)))
            ).scalar_one()
            apr_cnt = (
                await app_db_session.execute(select(func.count(ApprovalRequest.approval_id)))
            ).scalar_one()
            assert tkt_cnt == 1  # only seeded historical ticket
            assert asm_cnt == 1
            assert apr_cnt == 0
            await app_db_session.close()

        # Clean run after faults commits all 4 records + conversation gate atomically
        clean_svc = AfterSalesSubmissionService.from_settings(factory, test_settings)
        ok_res = await clean_svc.submit_confirmed_after_sales(
            principal=principal,
            conversation_id=conv_id,
            confirmation_id=prep.confirmation_id,
            consumed_client_message_id="cmsg_fault_c",
            lease=lease,
            trace_id="tr_fault_clean",
        )
        assert ok_res.ok is True
        assert ok_res.decision == "require_review"
        assert ok_res.risk_level == "high"
        assert ok_res.hit_rules == [RULE_R1_HIGH_AMOUNT]
        assert ok_res.ticket_status == "pending_review"
        assert ok_res.approval_id is not None

        conv_after = (
            await app_db_session.execute(
                select(Conversation).where(Conversation.conversation_id == conv_id)
            )
        ).scalar_one()
        assert conv_after.status == "awaiting_approval"
        assert conv_after.active_pending_approval_id == ok_res.approval_id

        await lease_mgr.release(lease)
    finally:
        await app_db_session.close()
        await cleanup_m1_test_tables(migration_db_session)


async def test_tx1_post_confirmation_reject_drift_and_expiry(
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Verify post-confirmation eligibility loss (reject), policy drift, and expiry."""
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

    try:
        conv_id, thread_id = await _create_conversation(app_db_session)
        await app_db_session.close()
        lease = await lease_mgr.acquire(thread_id=thread_id, operation_type="chat")
        assert lease is not None

        # 1. Policy version drift while still eligible -> confirmation invalidated, reconfirm needed
        prep_drift = await prep_svc.prepare_confirmation(
            principal=principal,
            conversation_id=conv_id,
            source_client_message_id="cmsg_drift_p",
            lease=lease,
            order_id=handles.d7_order_id,
            order_item_id=handles.d7_item_id,
            ticket_type="return_refund",
            reason_code="normal",
            reason="政策变更重确认测试",
            trace_id="tr_drift_p",
        )
        assert prep_drift.ok and prep_drift.confirmation_id is not None

        new_policy_sub = AfterSalesSubmissionService(
            factory,
            hmac_secret=test_settings.hmac_signing_secret.get_secret_value(),
            policy_version="2027.01.v2",
        )
        drift_res = await new_policy_sub.submit_confirmed_after_sales(
            principal=principal,
            conversation_id=conv_id,
            confirmation_id=prep_drift.confirmation_id,
            consumed_client_message_id="cmsg_drift_c",
            lease=lease,
            trace_id="tr_drift_c",
        )
        assert drift_res.ok is False
        assert drift_res.error_code == "reconfirmation_required"
        assert drift_res.reconfirmation_required is True

        # 2. Order becomes ineligible after confirmation (delivered_at pushed past D7) -> reject
        prep_rej = await prep_svc.prepare_confirmation(
            principal=principal,
            conversation_id=conv_id,
            source_client_message_id="cmsg_rej_p",
            lease=lease,
            order_id=handles.d7_order_id,
            order_item_id=handles.d7_item_id,
            ticket_type="return_refund",
            reason_code="normal",
            reason="确认后超期拒绝测试",
            trace_id="tr_rej_p",
        )
        assert prep_rej.ok and prep_rej.confirmation_id is not None

        await migration_db_session.execute(
            text("UPDATE orders SET delivered_at = :old WHERE order_id = :oid"),
            {"old": pg_now - timedelta(days=10), "oid": handles.d7_order_id},
        )
        await migration_db_session.commit()

        rej_res = await sub_svc.submit_confirmed_after_sales(
            principal=principal,
            conversation_id=conv_id,
            confirmation_id=prep_rej.confirmation_id,
            consumed_client_message_id="cmsg_rej_c",
            lease=lease,
            trace_id="tr_rej_c",
        )
        assert rej_res.ok is True
        assert rej_res.decision == "reject"
        assert rej_res.risk_level is None
        assert rej_res.ticket_id is None
        assert rej_res.assessment_id is not None
        assert rej_res.refund_requests_30d is None

        # 3. Genuine expired confirmation (1s TTL) -> marked expired, zero tickets
        short_ttl_prep = AfterSalesPreparationService(
            factory,
            hmac_secret=test_settings.hmac_signing_secret.get_secret_value(),
            confirmation_ttl_seconds=1,
            policy_version=test_settings.after_sales_policy_version,
        )
        prep_exp = await short_ttl_prep.prepare_confirmation(
            principal=principal,
            conversation_id=conv_id,
            source_client_message_id="cmsg_exp_p",
            lease=lease,
            order_id=handles.d15_order_id,
            order_item_id=handles.d15_item_id,
            ticket_type="exchange",
            reason_code="quality",
            reason="过期确认测试",
            trace_id="tr_exp_p",
        )
        assert prep_exp.ok and prep_exp.confirmation_id is not None
        await asyncio.sleep(1.15)

        exp_res = await sub_svc.submit_confirmed_after_sales(
            principal=principal,
            conversation_id=conv_id,
            confirmation_id=prep_exp.confirmation_id,
            consumed_client_message_id="cmsg_exp_c",
            lease=lease,
            trace_id="tr_exp_c",
        )
        assert exp_res.ok is False
        assert exp_res.error_code == "confirmation_expired"

        # 4. Tampered confirmation expires_at/payload -> rejected by HMAC integrity check
        prep_tamper = await prep_svc.prepare_confirmation(
            principal=principal,
            conversation_id=conv_id,
            source_client_message_id="cmsg_tamper_p",
            lease=lease,
            order_id=handles.d15_order_id,
            order_item_id=handles.d15_item_id,
            ticket_type="exchange",
            reason_code="quality",
            reason="防篡改测试",
            trace_id="tr_tamper_p",
        )
        assert prep_tamper.ok and prep_tamper.confirmation_id is not None
        await migration_db_session.execute(
            text(
                "UPDATE user_confirmations "
                "SET expires_at = expires_at + INTERVAL '1 hour' "
                "WHERE confirmation_id = :cid"
            ),
            {"cid": prep_tamper.confirmation_id},
        )
        await migration_db_session.commit()

        tamper_res = await sub_svc.submit_confirmed_after_sales(
            principal=principal,
            conversation_id=conv_id,
            confirmation_id=prep_tamper.confirmation_id,
            consumed_client_message_id="cmsg_tamper_c",
            lease=lease,
            trace_id="tr_tamper_c",
        )
        assert tamper_res.ok is False
        assert tamper_res.error_code == "confirmation_hmac_invalid"

        await lease_mgr.release(lease)
    finally:
        await app_db_session.close()
        await cleanup_m1_test_tables(migration_db_session)


async def test_tx1_concurrent_same_item_different_type_and_cross_order_r4(
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Two-connection barrier tests for same-item conflict (M3-02) and R4 race (M3-03)."""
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

    try:
        conv1, thr1 = await _create_conversation(app_db_session)
        conv2, thr2 = await _create_conversation(app_db_session)
        await app_db_session.close()

        lease1 = await lease_mgr.acquire(thread_id=thr1, operation_type="chat")
        lease2 = await lease_mgr.acquire(thread_id=thr2, operation_type="chat")
        assert lease1 is not None and lease2 is not None

        # --- Part A: Concurrent cross-order R4 competition (M3-03) ---
        # Seed has 1 historical refund -> 2 concurrent submissions MUST produce counts {2, 3}
        p_r4_1 = await prep_svc.prepare_confirmation(
            principal=principal,
            conversation_id=conv1,
            source_client_message_id="cmsg_r4_p1",
            lease=lease1,
            order_id=handles.r4_concurrent_order_1_id,
            order_item_id=handles.r4_concurrent_item_1_id,
            ticket_type="return_refund",
            reason_code="normal",
            reason="并发退款测试1",
            trace_id="tr_r4_p1",
        )
        p_r4_2 = await prep_svc.prepare_confirmation(
            principal=principal,
            conversation_id=conv2,
            source_client_message_id="cmsg_r4_p2",
            lease=lease2,
            order_id=handles.r4_concurrent_order_2_id,
            order_item_id=handles.r4_concurrent_item_2_id,
            ticket_type="return_refund",
            reason_code="normal",
            reason="并发退款测试2",
            trace_id="tr_r4_p2",
        )
        assert p_r4_1.ok and p_r4_1.confirmation_id is not None
        assert p_r4_2.ok and p_r4_2.confirmation_id is not None

        r4_barrier = asyncio.Barrier(2)

        async def _submit_r4(
            cid: str,
            conf_id: str,
            cmsg: str,
            lease_obj: ThreadLease,
        ) -> AfterSalesSubmissionResult:
            await r4_barrier.wait()
            return await sub_svc.submit_confirmed_after_sales(
                principal=principal,
                conversation_id=cid,
                confirmation_id=conf_id,
                consumed_client_message_id=cmsg,
                lease=lease_obj,
                trace_id=f"tr_{cmsg}",
            )

        res1, res2 = await asyncio.gather(
            _submit_r4(conv1, p_r4_1.confirmation_id, "cmsg_r4_c1", lease1),
            _submit_r4(conv2, p_r4_2.confirmation_id, "cmsg_r4_c2", lease2),
        )
        results = [res1, res2]
        counts = {r.refund_requests_30d for r in results}
        assert counts == {2, 3}
        by_count = {r.refund_requests_30d: r for r in results}
        assert by_count[2].decision == "auto_approve"
        assert by_count[2].hit_rules == []
        assert by_count[3].decision == "require_review"
        assert by_count[3].hit_rules == [RULE_R4_FREQUENT_REFUNDS]

        # --- Part B: Concurrent same-item different-type competition (M3-02) ---
        p_same_1 = await prep_svc.prepare_confirmation(
            principal=principal,
            conversation_id=conv1,
            source_client_message_id="cmsg_same_p1",
            lease=lease1,
            order_id=handles.low_price_activation_order_id,
            order_item_id=handles.low_price_opened_unactivated_item_id,
            ticket_type="return_refund",
            reason_code="quality",
            reason="同明细并发退货",
            trace_id="tr_same_p1",
        )
        p_same_2 = await prep_svc.prepare_confirmation(
            principal=principal,
            conversation_id=conv2,
            source_client_message_id="cmsg_same_p2",
            lease=lease2,
            order_id=handles.low_price_activation_order_id,
            order_item_id=handles.low_price_opened_unactivated_item_id,
            ticket_type="exchange",
            reason_code="quality",
            reason="同明细并发换货",
            trace_id="tr_same_p2",
        )
        assert p_same_1.ok and p_same_1.confirmation_id is not None
        assert p_same_2.ok and p_same_2.confirmation_id is not None

        same_barrier = asyncio.Barrier(2)

        async def _submit_same(
            cid: str,
            conf_id: str,
            cmsg: str,
            lease_obj: ThreadLease,
        ) -> AfterSalesSubmissionResult:
            await same_barrier.wait()
            return await sub_svc.submit_confirmed_after_sales(
                principal=principal,
                conversation_id=cid,
                confirmation_id=conf_id,
                consumed_client_message_id=cmsg,
                lease=lease_obj,
                trace_id=f"tr_{cmsg}",
            )

        s_res1, s_res2 = await asyncio.gather(
            _submit_same(conv1, p_same_1.confirmation_id, "cmsg_same_c1", lease1),
            _submit_same(conv2, p_same_2.confirmation_id, "cmsg_same_c2", lease2),
        )
        ok_list = [r for r in (s_res1, s_res2) if r.ok]
        conflict_list = [r for r in (s_res1, s_res2) if not r.ok]
        assert len(ok_list) == 1
        assert len(conflict_list) == 1
        assert conflict_list[0].error_code == "active_ticket_conflict"

        # Verify exactly 1 ticket and 1 assessment created for that item
        item_tickets = (
            await app_db_session.execute(
                select(func.count(AfterSalesTicket.ticket_id)).where(
                    AfterSalesTicket.order_item_id == handles.low_price_opened_unactivated_item_id
                )
            )
        ).scalar_one()
        item_asms = (
            await app_db_session.execute(
                select(func.count(RiskAssessment.assessment_id)).where(
                    RiskAssessment.order_item_id == handles.low_price_opened_unactivated_item_id
                )
            )
        ).scalar_one()
        assert item_tickets == 1
        assert item_asms == 1

        await lease_mgr.release(lease1)
        await lease_mgr.release(lease2)
    finally:
        await app_db_session.close()
        await cleanup_m1_test_tables(migration_db_session)
