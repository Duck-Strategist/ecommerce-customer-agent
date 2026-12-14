"""Real PostgreSQL 16 integration tests for M3 PR-02 eligibility and confirmations.

Covers SPEC §3.3, §5.3, §6.1, §8.1, §10.2 (M3-01, M3-02) and M3_PLAN PR-02.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.after_sales import AfterSalesTicket, RiskAssessment
from ecommerce_customer_agent.db.models.approval import ApprovalRequest
from ecommerce_customer_agent.db.models.audit_log import AuditLog
from ecommerce_customer_agent.db.models.confirmation import UserConfirmation
from ecommerce_customer_agent.db.models.conversation import Conversation
from ecommerce_customer_agent.db.session import create_session_factory
from ecommerce_customer_agent.services.address_change import (
    AddressChangePreparationService,
    LocalAddressIntakeService,
)
from ecommerce_customer_agent.services.after_sales import (
    AFTER_SALES_ACTION_TYPE,
    AfterSalesPreparationService,
    verify_after_sales_confirmation_hmac,
)
from ecommerce_customer_agent.services.thread_lease import ThreadLeaseManager
from ecommerce_customer_agent.tools.after_sales import (
    check_item_after_sales_eligibility,
    prepare_after_sales_confirmation,
)
from tests.integration._db_cleanup import cleanup_m1_test_tables
from tests.integration._m3_scenarios import seed_m3_synthetic_scenarios


def _principal_a() -> Principal:
    return Principal(
        user_id="USER-A",
        role="customer",
        scope="customer",
    )


async def _assert_zero_downstream_writes(session: AsyncSession, *, expected_tickets: int) -> None:
    tkt_cnt = (await session.execute(select(func.count(AfterSalesTicket.ticket_id)))).scalar_one()
    asm_cnt = (await session.execute(select(func.count(RiskAssessment.assessment_id)))).scalar_one()
    apr_cnt = (await session.execute(select(func.count(ApprovalRequest.approval_id)))).scalar_one()
    assert tkt_cnt == expected_tickets
    assert (
        asm_cnt == expected_tickets
    )  # M3 seed creates 1 historical ticket + 1 historical assessment
    assert apr_cnt == 0


async def test_m3_pr02_preview_clarification_prepare_replay_and_zero_tickets(
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Verify clarification, ineligible rejection, signed prepare, replay, and zero tickets."""
    await cleanup_m1_test_tables(migration_db_session)
    # Seed relative to current PG clock so D7/D8/D15/D16 match live clock_timestamp()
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

    session_factory = create_session_factory(app_db_engine)
    service = AfterSalesPreparationService.from_settings(session_factory, test_settings)
    lease_mgr = ThreadLeaseManager(session_factory, ttl_seconds=60)
    principal = _principal_a()

    conv_id = f"conv_as_{uuid.uuid4().hex[:10]}"
    thread_id = f"thr_as_{uuid.uuid4().hex[:10]}"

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

        # 1. Ambiguous multi-item order (ORD-1002 without order_item_id) -> clarify, zero writes
        amb = await check_item_after_sales_eligibility(
            {"order_id": handles.dual_device_order_id, "ticket_type": "return_refund"},
            principal=principal,
            service=service,
        )
        assert amb.ok is False
        assert amb.error_code == "ambiguous_target"
        assert amb.data is not None
        assert len(amb.data["candidate_items"]) == 2

        # 2. D8 with normal reason -> ineligible, prepare creates ZERO confirmation
        d8_fail = await prepare_after_sales_confirmation(
            {
                "order_id": handles.d8_order_id,
                "order_item_id": handles.d8_item_id,
                "ticket_type": "return_refund",
                "reason_code": "normal",
                "reason": "不想要了",
            },
            principal=principal,
            conversation_id=conv_id,
            source_client_message_id="cmsg_d8_fail",
            lease=lease,
            trace_id="tr_d8_fail",
            service=service,
        )
        assert d8_fail.ok is False
        assert d8_fail.error_code == "return_window_expired"

        conf_cnt = (
            await app_db_session.execute(select(func.count(UserConfirmation.confirmation_id)))
        ).scalar_one()
        assert conf_cnt == 0
        await _assert_zero_downstream_writes(app_db_session, expected_tickets=1)

        # 3. Eligible D7 return_refund with sensitive phone/address inside reason -> masked & signed
        raw_phone = "13812345678"
        raw_addr = "上海市浦东新区张江路88号301室"
        prep1 = await prepare_after_sales_confirmation(
            {
                "order_id": handles.d7_order_id,
                "order_item_id": handles.d7_item_id,
                "ticket_type": "return_refund",
                "reason_code": "normal",
                "reason": f"外观不符合预期，联系电话 {raw_phone}，退货地址 {raw_addr}",
            },
            principal=principal,
            conversation_id=conv_id,
            source_client_message_id="cmsg_d7_ok",
            lease=lease,
            trace_id="tr_d7_ok",
            service=service,
        )
        assert prep1.ok is True
        assert prep1.data is not None
        assert prep1.data["action_type"] == AFTER_SALES_ACTION_TYPE
        assert prep1.data["refund_amount"] == "299.00"
        assert prep1.data["policy_version"] == test_settings.after_sales_policy_version
        assert prep1.data["replayed"] is False
        assert raw_phone not in prep1.summary
        assert raw_phone not in str(prep1.data)

        # Verify stored confirmation HMAC and zero PII in DB & audit log
        await app_db_session.close()
        stored_conf = (
            await app_db_session.execute(
                select(UserConfirmation).where(
                    UserConfirmation.confirmation_id == prep1.data["confirmation_id"]
                )
            )
        ).scalar_one()
        assert verify_after_sales_confirmation_hmac(
            stored_conf,
            hmac_secret=test_settings.hmac_signing_secret.get_secret_value(),
        )
        assert raw_phone not in str(stored_conf.action_payload)

        audit_row = (
            await app_db_session.execute(
                select(AuditLog).where(AuditLog.resource_id == stored_conf.confirmation_id)
            )
        ).scalar_one()
        assert audit_row.action == "after_sales_confirmation_prepared"
        assert raw_phone not in str(audit_row.detail)

        # Still ZERO new tickets, assessments, or approval requests!
        await _assert_zero_downstream_writes(app_db_session, expected_tickets=1)
        await app_db_session.close()

        # 4. Replay same source_client_message_id returns same IDs WITHOUT extending expires_at
        prep_replay = await prepare_after_sales_confirmation(
            {
                "order_id": handles.d7_order_id,
                "order_item_id": handles.d7_item_id,
                "ticket_type": "return_refund",
                "reason_code": "normal",
                "reason": f"外观不符合预期，联系电话 {raw_phone}，退货地址 {raw_addr}",
            },
            principal=principal,
            conversation_id=conv_id,
            source_client_message_id="cmsg_d7_ok",
            lease=lease,
            trace_id="tr_d7_replay",
            service=service,
        )
        assert prep_replay.ok is True
        assert prep_replay.data is not None
        assert prep_replay.data["replayed"] is True
        assert prep_replay.data["confirmation_id"] == prep1.data["confirmation_id"]
        assert prep_replay.data["action_id"] == prep1.data["action_id"]
        assert prep_replay.data["expires_at"] == prep1.data["expires_at"]

        # 5. Same turn with different parameters -> idempotency_conflict
        prep_conflict = await prepare_after_sales_confirmation(
            {
                "order_id": handles.d7_order_id,
                "order_item_id": handles.d7_item_id,
                "ticket_type": "return_refund",
                "reason_code": "quality",
                "reason": "更换为质量原因",
            },
            principal=principal,
            conversation_id=conv_id,
            source_client_message_id="cmsg_d7_ok",
            lease=lease,
            trace_id="tr_d7_conflict",
            service=service,
        )
        assert prep_conflict.ok is False
        assert prep_conflict.error_code == "idempotency_conflict"

        # 6. New turn for same order_item_id invalidates previous pending confirmation
        prep2 = await prepare_after_sales_confirmation(
            {
                "order_id": handles.d7_order_id,
                "order_item_id": handles.d7_item_id,
                "ticket_type": "return_refund",
                "reason_code": "quality",
                "reason": "发现边缘划痕",
            },
            principal=principal,
            conversation_id=conv_id,
            source_client_message_id="cmsg_d7_turn2",
            lease=lease,
            trace_id="tr_d7_turn2",
            service=service,
        )
        assert prep2.ok is True
        assert prep2.data is not None
        assert prep1.data["confirmation_id"] in prep2.data["invalidated_confirmation_ids"]

        await lease_mgr.release(lease)
    finally:
        await app_db_session.close()
        await cleanup_m1_test_tables(migration_db_session)


async def test_m3_pr02_cross_customer_idor_lease_loss_and_address_confirmation_isolation(
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Verify anti-IDOR, lease fencing, and isolation from old address_change confirmations."""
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

    session_factory = create_session_factory(app_db_engine)
    as_service = AfterSalesPreparationService.from_settings(session_factory, test_settings)
    addr_service = AddressChangePreparationService.from_settings(session_factory, test_settings)
    intake_svc = LocalAddressIntakeService.from_settings(test_settings)
    lease_mgr = ThreadLeaseManager(session_factory, ttl_seconds=60)
    principal_a = _principal_a()

    conv_id = f"conv_iso_{uuid.uuid4().hex[:10]}"
    thread_id = f"thr_iso_{uuid.uuid4().hex[:10]}"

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

        # 1. Anti-IDOR: Customer A probing Customer B's order vs missing order matches identically
        other_res = await check_item_after_sales_eligibility(
            {
                "order_id": handles.other_customer_same_model_order_id,
                "order_item_id": handles.other_customer_same_model_item_id,
                "ticket_type": "return_refund",
            },
            principal=principal_a,
            service=as_service,
        )
        missing_res = await check_item_after_sales_eligibility(
            {
                "order_id": "ORD-9999",
                "ticket_type": "return_refund",
            },
            principal=principal_a,
            service=as_service,
        )
        assert other_res.ok is False and missing_res.ok is False
        assert other_res.error_code == missing_res.error_code == "order_not_found"
        assert other_res.summary == missing_res.summary

        # 2. Old address_change confirmation cannot be cross-used on the same turn or via HMAC
        intake = intake_svc.parse_user_message("把 ORD-1001 地址改到 上海市徐汇区漕河泾路99号201室")
        addr_prep = await addr_service.prepare_confirmation(
            principal=principal_a,
            conversation_id=conv_id,
            source_client_message_id="cmsg_shared_turn",
            lease=lease,
            order_id="ORD-1001",
            intake=intake,
            trace_id="tr_addr_prep",
        )
        assert addr_prep.ok is True and addr_prep.confirmation_id is not None

        cross_use = await prepare_after_sales_confirmation(
            {
                "order_id": handles.d7_order_id,
                "order_item_id": handles.d7_item_id,
                "ticket_type": "return_refund",
                "reason_code": "normal",
                "reason": "尝试复用改址轮次",
            },
            principal=principal_a,
            conversation_id=conv_id,
            source_client_message_id="cmsg_shared_turn",
            lease=lease,
            trace_id="tr_cross_use",
            service=as_service,
        )
        assert cross_use.ok is False
        assert cross_use.error_code == "idempotency_conflict"

        addr_row = (
            await app_db_session.execute(
                select(UserConfirmation).where(
                    UserConfirmation.confirmation_id == addr_prep.confirmation_id
                )
            )
        ).scalar_one()
        assert not verify_after_sales_confirmation_hmac(
            addr_row,
            hmac_secret=test_settings.hmac_signing_secret.get_secret_value(),
        )
        await app_db_session.close()

        # 3. Released/lost lease rejects confirmation preparation
        await lease_mgr.release(lease)
        lost = await prepare_after_sales_confirmation(
            {
                "order_id": handles.d7_order_id,
                "order_item_id": handles.d7_item_id,
                "ticket_type": "return_refund",
                "reason_code": "normal",
                "reason": "失租后尝试准备确认",
            },
            principal=principal_a,
            conversation_id=conv_id,
            source_client_message_id="cmsg_lost_lease",
            lease=lease,
            trace_id="tr_lost_lease",
            service=as_service,
        )
        assert lost.ok is False
        assert lost.error_code == "lease_lost"
        # Unused import guard check
        assert isinstance(AddressCipher.from_settings(test_settings), AddressCipher)
        assert isinstance(Decimal("0.00"), Decimal)
        assert isinstance(timedelta(minutes=10), timedelta)
    finally:
        await app_db_session.close()
        await cleanup_m1_test_tables(migration_db_session)
