"""Unit tests for M3 PR-02 item eligibility, entitlement, HMAC, and tool isolation.

Covers SPEC §3.3, §4, §5.3, §6.1, §10.2 (M3-01, M3-02).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.db.models.confirmation import UserConfirmation
from ecommerce_customer_agent.rag.retriever import (
    NO_EVIDENCE_MESSAGE,
    RetrievalResult,
    RetrievedEvidence,
)
from ecommerce_customer_agent.services.address_change import (
    compute_confirmation_snapshot_hmac,
)
from ecommerce_customer_agent.services.after_sales import (
    AFTER_SALES_ACTION_TYPE,
    SHANGHAI_TZ,
    ExistingItemTicket,
    build_after_sales_confirmation_snapshot,
    evaluate_item_after_sales_eligibility,
    verify_after_sales_confirmation_hmac,
)
from ecommerce_customer_agent.services.thread_lease import ThreadLease
from ecommerce_customer_agent.tools.after_sales import (
    check_item_after_sales_eligibility,
    prepare_after_sales_confirmation,
    search_policy_docs,
)


def _sh(year: int, month: int, day: int, hour: int = 12, minute: int = 0, sec: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, sec, tzinfo=SHANGHAI_TZ).astimezone(UTC)


def _customer() -> Principal:
    return Principal(
        user_id="USER-A",
        role="customer",
        scope="customer",
    )


def _reviewer() -> Principal:
    return Principal(
        user_id="REV-01",
        role="reviewer",
        scope="demo-store",
    )


def _dummy_lease() -> ThreadLease:
    now = datetime.now(UTC)
    return ThreadLease(
        thread_id="thr_unit_1",
        lease_owner="worker_1",
        lease_token="tok_unit_1",
        operation_type="chat",
        lease_expires_at=now + timedelta(seconds=60),
    )


def test_refund_only_requires_paid_status() -> None:
    now = _sh(2026, 12, 12, 10, 0)
    ok = evaluate_item_after_sales_eligibility(
        order_id="ORD-1",
        order_status="paid",
        delivered_at=None,
        order_item_id="ITEM-1",
        quantity=2,
        unit_price=Decimal("149.00"),
        is_activated=False,
        is_opened=False,
        ticket_type="refund",
        reason_code="normal",
        existing_tickets=[],
        policy_version="2026.12.v1",
        now=now,
    )
    assert ok.eligible is True
    assert ok.eligible_refund_amount == Decimal("298.00")
    assert ok.line_paid_amount == Decimal("298.00")

    for bad_status in ("pending", "shipped", "delivered", "completed", "cancelled"):
        res = evaluate_item_after_sales_eligibility(
            order_id="ORD-1",
            order_status=bad_status,
            delivered_at=now - timedelta(days=1)
            if bad_status in ("delivered", "completed")
            else None,
            order_item_id="ITEM-1",
            quantity=1,
            unit_price=Decimal("149.00"),
            is_activated=False,
            is_opened=False,
            ticket_type="refund",
            reason_code="normal",
            existing_tickets=[],
            policy_version="2026.12.v1",
            now=now,
        )
        assert res.eligible is False
        assert res.rejection_code == "order_status_ineligible_for_refund"


def test_shanghai_midnight_d7_d8_d15_d16_and_anniversary_boundaries() -> None:
    delivered = _sh(2026, 12, 5, 23, 30, 0)  # D0 = 2026-12-05 Asia/Shanghai

    # D7 at 23:59:59 Asia/Shanghai -> normal return_refund eligible
    d7_end = _sh(2026, 12, 12, 23, 59, 59)
    res_d7 = evaluate_item_after_sales_eligibility(
        order_id="ORD-D7",
        order_status="delivered",
        delivered_at=delivered,
        order_item_id="ITEM-D7",
        quantity=1,
        unit_price=Decimal("500.00"),
        is_activated=False,
        is_opened=False,
        ticket_type="return_refund",
        reason_code="normal",
        existing_tickets=[],
        policy_version="2026.12.v1",
        now=d7_end,
    )
    assert res_d7.eligible is True
    assert res_d7.days_since_delivery == 7
    assert res_d7.is_exception_appeal is False

    # D8 at 00:00:00 Asia/Shanghai -> normal return rejected, exception/quality eligible
    d8_start = _sh(2026, 12, 13, 0, 0, 0)
    res_d8_normal = evaluate_item_after_sales_eligibility(
        order_id="ORD-D8",
        order_status="delivered",
        delivered_at=delivered,
        order_item_id="ITEM-D8",
        quantity=1,
        unit_price=Decimal("500.00"),
        is_activated=False,
        is_opened=False,
        ticket_type="return_refund",
        reason_code="normal",
        existing_tickets=[],
        policy_version="2026.12.v1",
        now=d8_start,
    )
    assert res_d8_normal.eligible is False
    assert res_d8_normal.rejection_code == "return_window_expired"

    res_d8_exc = evaluate_item_after_sales_eligibility(
        order_id="ORD-D8",
        order_status="delivered",
        delivered_at=delivered,
        order_item_id="ITEM-D8",
        quantity=1,
        unit_price=Decimal("500.00"),
        is_activated=False,
        is_opened=False,
        ticket_type="return_refund",
        reason_code="exception",
        existing_tickets=[],
        policy_version="2026.12.v1",
        now=d8_start,
    )
    assert res_d8_exc.eligible is True
    assert res_d8_exc.days_since_delivery == 8
    assert res_d8_exc.is_exception_appeal is True

    # D15 vs D16 exchange boundary (quality required, refund=0)
    d15_end = _sh(2026, 12, 20, 23, 59, 59)
    d16_start = _sh(2026, 12, 21, 0, 0, 0)
    res_d15 = evaluate_item_after_sales_eligibility(
        order_id="ORD-D15",
        order_status="delivered",
        delivered_at=delivered,
        order_item_id="ITEM-D15",
        quantity=1,
        unit_price=Decimal("4299.00"),
        is_activated=True,
        is_opened=True,
        ticket_type="exchange",
        reason_code="quality",
        existing_tickets=[],
        policy_version="2026.12.v1",
        now=d15_end,
    )
    assert res_d15.eligible is True
    assert res_d15.eligible_refund_amount == Decimal("0.00")

    res_d16 = evaluate_item_after_sales_eligibility(
        order_id="ORD-D16",
        order_status="delivered",
        delivered_at=delivered,
        order_item_id="ITEM-D16",
        quantity=1,
        unit_price=Decimal("4299.00"),
        is_activated=True,
        is_opened=True,
        ticket_type="exchange",
        reason_code="quality",
        existing_tickets=[],
        policy_version="2026.12.v1",
        now=d16_start,
    )
    assert res_d16.eligible is False
    assert res_d16.rejection_code == "exchange_window_expired"

    # Anniversary day vs day after anniversary
    anniv_end = _sh(2027, 12, 5, 23, 59, 59)
    anniv_next = _sh(2027, 12, 6, 0, 0, 0)
    res_w_ok = evaluate_item_after_sales_eligibility(
        order_id="ORD-W",
        order_status="completed",
        delivered_at=delivered,
        order_item_id="ITEM-W",
        quantity=1,
        unit_price=Decimal("4299.00"),
        is_activated=True,
        is_opened=True,
        ticket_type="warranty",
        reason_code="quality",
        existing_tickets=[],
        policy_version="2026.12.v1",
        now=anniv_end,
    )
    assert res_w_ok.eligible is True
    assert res_w_ok.eligible_refund_amount == Decimal("0.00")

    res_w_exp = evaluate_item_after_sales_eligibility(
        order_id="ORD-W",
        order_status="completed",
        delivered_at=delivered,
        order_item_id="ITEM-W",
        quantity=1,
        unit_price=Decimal("4299.00"),
        is_activated=True,
        is_opened=True,
        ticket_type="warranty",
        reason_code="quality",
        existing_tickets=[],
        policy_version="2026.12.v1",
        now=anniv_next,
    )
    assert res_w_exp.eligible is False
    assert res_w_exp.rejection_code == "warranty_window_expired"


def test_leap_day_anniversary_and_missing_or_future_delivered_at() -> None:
    leap_delivered = _sh(2024, 2, 29, 10, 0, 0)
    # Next non-leap year anniversary is 2025-02-28 inclusive
    ok = evaluate_item_after_sales_eligibility(
        order_id="ORD-LEAP",
        order_status="delivered",
        delivered_at=leap_delivered,
        order_item_id="ITEM-LEAP",
        quantity=1,
        unit_price=Decimal("799.00"),
        is_activated=True,
        is_opened=True,
        ticket_type="warranty",
        reason_code="quality",
        existing_tickets=[],
        policy_version="2026.12.v1",
        now=_sh(2025, 2, 28, 23, 59, 59),
    )
    assert ok.eligible is True
    assert ok.anniversary_date is not None and ok.anniversary_date.isoformat() == "2025-02-28"

    expired = evaluate_item_after_sales_eligibility(
        order_id="ORD-LEAP",
        order_status="delivered",
        delivered_at=leap_delivered,
        order_item_id="ITEM-LEAP",
        quantity=1,
        unit_price=Decimal("799.00"),
        is_activated=True,
        is_opened=True,
        ticket_type="warranty",
        reason_code="quality",
        existing_tickets=[],
        policy_version="2026.12.v1",
        now=_sh(2025, 3, 1, 0, 0, 0),
    )
    assert expired.eligible is False
    assert expired.rejection_code == "warranty_window_expired"

    # Missing delivered_at
    missing = evaluate_item_after_sales_eligibility(
        order_id="ORD-MISS",
        order_status="delivered",
        delivered_at=None,
        order_item_id="ITEM-MISS",
        quantity=1,
        unit_price=Decimal("299.00"),
        is_activated=False,
        is_opened=False,
        ticket_type="return_refund",
        reason_code="normal",
        existing_tickets=[],
        policy_version="2026.12.v1",
        now=_sh(2026, 12, 10, 10, 0, 0),
    )
    assert missing.eligible is False
    assert missing.rejection_code == "delivery_time_missing"

    # Future delivered_at
    future = evaluate_item_after_sales_eligibility(
        order_id="ORD-FUT",
        order_status="delivered",
        delivered_at=_sh(2026, 12, 11, 10, 0, 0),
        order_item_id="ITEM-FUT",
        quantity=1,
        unit_price=Decimal("299.00"),
        is_activated=False,
        is_opened=False,
        ticket_type="return_refund",
        reason_code="normal",
        existing_tickets=[],
        policy_version="2026.12.v1",
        now=_sh(2026, 12, 10, 10, 0, 0),
    )
    assert future.eligible is False
    assert future.rejection_code == "delivery_time_invalid_future"


def test_entitlement_balance_exclude_self_exchange_warranty_and_failed_release() -> None:
    delivered = _sh(2026, 12, 5, 10, 0)
    now = _sh(2026, 12, 8, 10, 0)

    # 1. Completed full refund blocks all types
    full_refund_ticket = ExistingItemTicket(
        ticket_id="tkt_done_refund",
        action_id="act_1",
        ticket_type="return_refund",
        status="completed",
        refund_amount=Decimal("447.00"),
    )
    for ttype, rcode in (
        ("return_refund", "normal"),
        ("exchange", "quality"),
        ("warranty", "quality"),
    ):
        res = evaluate_item_after_sales_eligibility(
            order_id="ORD-BATCH",
            order_status="delivered",
            delivered_at=delivered,
            order_item_id="ITEM-BATCH",
            quantity=3,
            unit_price=Decimal("149.00"),
            is_activated=False,
            is_opened=False,
            ticket_type=ttype,  # type: ignore[arg-type]
            reason_code=rcode,  # type: ignore[arg-type]
            existing_tickets=[full_refund_ticket],
            policy_version="2026.12.v1",
            now=now,
        )
        assert res.eligible is False
        assert res.rejection_code == "item_already_fully_refunded"

    # 2. Active ticket blocks new ticket, EXCEPT when excluded by exclude_ticket_id (Tx-3)
    pending_ticket = ExistingItemTicket(
        ticket_id="tkt_self",
        action_id="act_self",
        ticket_type="return_refund",
        status="pending_review",
        refund_amount=Decimal("447.00"),
    )
    blocked = evaluate_item_after_sales_eligibility(
        order_id="ORD-BATCH",
        order_status="delivered",
        delivered_at=delivered,
        order_item_id="ITEM-BATCH",
        quantity=3,
        unit_price=Decimal("149.00"),
        is_activated=False,
        is_opened=False,
        ticket_type="return_refund",
        reason_code="normal",
        existing_tickets=[pending_ticket],
        policy_version="2026.12.v1",
        now=now,
    )
    assert blocked.eligible is False
    assert blocked.rejection_code == "active_ticket_exists"

    revalidated = evaluate_item_after_sales_eligibility(
        order_id="ORD-BATCH",
        order_status="delivered",
        delivered_at=delivered,
        order_item_id="ITEM-BATCH",
        quantity=3,
        unit_price=Decimal("149.00"),
        is_activated=False,
        is_opened=False,
        ticket_type="return_refund",
        reason_code="normal",
        existing_tickets=[pending_ticket],
        policy_version="2026.12.v1",
        now=now,
        exclude_ticket_id="tkt_self",
    )
    assert revalidated.eligible is True
    assert revalidated.eligible_refund_amount == Decimal("447.00")

    # 3. Completed exchange allows ONLY warranty
    done_exchange = ExistingItemTicket(
        ticket_id="tkt_exch",
        action_id="act_exch",
        ticket_type="exchange",
        status="completed",
        refund_amount=Decimal("0.00"),
    )
    assert (
        evaluate_item_after_sales_eligibility(
            order_id="ORD-EX",
            order_status="delivered",
            delivered_at=delivered,
            order_item_id="ITEM-EX",
            quantity=1,
            unit_price=Decimal("799.00"),
            is_activated=True,
            is_opened=True,
            ticket_type="return_refund",
            reason_code="quality",
            existing_tickets=[done_exchange],
            policy_version="2026.12.v1",
            now=now,
        ).rejection_code
        == "exchanged_item_warranty_only"
    )
    assert (
        evaluate_item_after_sales_eligibility(
            order_id="ORD-EX",
            order_status="delivered",
            delivered_at=delivered,
            order_item_id="ITEM-EX",
            quantity=1,
            unit_price=Decimal("799.00"),
            is_activated=True,
            is_opened=True,
            ticket_type="warranty",
            reason_code="quality",
            existing_tickets=[done_exchange],
            policy_version="2026.12.v1",
            now=now,
        ).eligible
        is True
    )

    # 4. Completed warranty allows subsequent warranty for new defect
    done_warranty = ExistingItemTicket(
        ticket_id="tkt_war",
        action_id="act_war",
        ticket_type="warranty",
        status="completed",
        refund_amount=Decimal("0.00"),
    )
    assert (
        evaluate_item_after_sales_eligibility(
            order_id="ORD-WAR",
            order_status="delivered",
            delivered_at=delivered,
            order_item_id="ITEM-WAR",
            quantity=1,
            unit_price=Decimal("799.00"),
            is_activated=True,
            is_opened=True,
            ticket_type="warranty",
            reason_code="quality",
            existing_tickets=[done_warranty],
            policy_version="2026.12.v1",
            now=now,
        ).eligible
        is True
    )

    # 5. Rejected / cancelled / failed release occupation and refund balance
    released_tickets = [
        ExistingItemTicket("t1", "a1", "return_refund", "rejected", Decimal("799.00")),
        ExistingItemTicket("t2", "a2", "return_refund", "cancelled", Decimal("799.00")),
        ExistingItemTicket("t3", "a3", "return_refund", "failed", Decimal("799.00")),
    ]
    res_released = evaluate_item_after_sales_eligibility(
        order_id="ORD-REL",
        order_status="delivered",
        delivered_at=delivered,
        order_item_id="ITEM-REL",
        quantity=1,
        unit_price=Decimal("799.00"),
        is_activated=False,
        is_opened=False,
        ticket_type="return_refund",
        reason_code="normal",
        existing_tickets=released_tickets,
        policy_version="2026.12.v1",
        now=now,
    )
    assert res_released.eligible is True
    assert res_released.remaining_refundable_amount == Decimal("799.00")


def test_confirmation_hmac_tamper_and_cross_action_type_rejection() -> None:
    secret = "unit_test_hmac_secret_32bytes_hex"
    expires_at = datetime(2026, 12, 13, 12, 10, 0, tzinfo=UTC)
    snapshot = build_after_sales_confirmation_snapshot(
        user_id="USER-A",
        conversation_id="conv_1",
        action_id="act_as_1",
        action_type=AFTER_SALES_ACTION_TYPE,
        order_id="ORD-1002",
        order_item_id="ITEM-1002-1",
        ticket_type="return_refund",
        reason_code="quality",
        reason="屏幕有亮点",
        refund_amount=Decimal("4299.00"),
        policy_version="2026.12.v1",
        expires_at=expires_at,
    )
    sig = compute_confirmation_snapshot_hmac(snapshot, hmac_secret=secret)
    conf = UserConfirmation(
        confirmation_id="conf_as_1",
        conversation_id="conv_1",
        user_id="USER-A",
        action_id="act_as_1",
        action_type=AFTER_SALES_ACTION_TYPE,
        source_client_message_id="cmsg_1",
        action_payload={
            "order_id": "ORD-1002",
            "order_item_id": "ITEM-1002-1",
            "ticket_type": "return_refund",
            "reason_code": "quality",
            "reason": "屏幕有亮点",
            "refund_amount": "4299.00",
            "policy_version": "2026.12.v1",
        },
        payload_hash=sig,
        status="pending",
        expires_at=expires_at,
    )
    assert verify_after_sales_confirmation_hmac(conf, hmac_secret=secret) is True

    # Tampering refund_amount fails HMAC verification
    conf.action_payload = {**conf.action_payload, "refund_amount": "9999.00"}
    assert verify_after_sales_confirmation_hmac(conf, hmac_secret=secret) is False

    # Old address_change confirmation can never verify as after_sales_submit
    addr_conf = UserConfirmation(
        confirmation_id="conf_addr_1",
        conversation_id="conv_1",
        user_id="USER-A",
        action_id="act_addr_1",
        action_type="address_change",
        source_client_message_id="cmsg_addr",
        action_payload={"order_id": "ORD-1001"},
        payload_hash=sig,
        status="pending",
        expires_at=expires_at,
    )
    assert verify_after_sales_confirmation_hmac(addr_conf, hmac_secret=secret) is False


@pytest.mark.asyncio
async def test_after_sales_tools_reject_forged_identity_restricted_args_and_reviewer() -> None:
    service = AsyncMock()

    # Reviewer role rejected with zero service calls
    res_rev = await check_item_after_sales_eligibility(
        {"order_id": "ORD-1002", "ticket_type": "return_refund"},
        principal=_reviewer(),
        service=service,
    )
    assert res_rev.ok is False
    assert res_rev.error_code == "forbidden_role"

    # Forged user_id rejected
    res_forged_id = await check_item_after_sales_eligibility(
        {"order_id": "ORD-1002", "ticket_type": "return_refund", "user_id": "USER-B"},
        principal=_customer(),
        service=service,
    )
    assert res_forged_id.ok is False
    assert res_forged_id.error_code == "forged_identity_argument"

    # Forged refund_amount / decision rejected on prepare_after_sales_confirmation
    res_forged_amt = await prepare_after_sales_confirmation(
        {
            "order_id": "ORD-1002",
            "order_item_id": "ITEM-1002-1",
            "ticket_type": "return_refund",
            "reason_code": "quality",
            "reason": "屏幕异常",
            "refund_amount": "1.00",
        },
        principal=_customer(),
        conversation_id="conv_1",
        source_client_message_id="cmsg_1",
        lease=_dummy_lease(),
        trace_id="tr_1",
        service=service,
    )
    assert res_forged_amt.ok is False
    assert res_forged_amt.error_code == "forbidden_restricted_argument"

    service.check_item_eligibility.assert_not_called()
    service.prepare_confirmation.assert_not_called()


@pytest.mark.asyncio
async def test_search_policy_docs_enforces_policy_only_expiry_and_model_filters() -> None:
    retriever = AsyncMock()
    as_of = 1765584000

    # 1. Valid policy hit passes policy_only=True and doc_type='policy'
    retriever.retrieve.return_value = RetrievalResult(
        status="ok",
        as_of=as_of,
        doc_type="policy",
        evidence=[
            RetrievedEvidence(
                chunk_id="pol_after_sales_01",
                point_id="pt_after_sales_01",
                document_id="DOC-POL-AFTER-SALES",
                version="2026.12.v1",
                doc_type="policy",
                product_model="ALL",
                section_title="7天无理由退货规则",
                section_path="退货政策 > 7天无理由退货规则",
                content="签收次日起7天内支持无理由退货。",
                rerank_score=0.92,
                as_of=as_of,
            )
        ],
        rerank_threshold=0.35,
    )
    res_hit = await search_policy_docs(
        {"query": "7天退货规则"},
        principal=_customer(),
        retriever=retriever,
        as_of=as_of,
    )
    assert res_hit.ok is True
    assert res_hit.data is not None
    assert res_hit.data["policy_only"] is True
    assert "不决定" in res_hit.data["authority_note"]
    retriever.retrieve.assert_awaited_once_with(
        "7天退货规则",
        as_of=as_of,
        target_model=None,
        doc_type="policy",
        policy_only=True,
    )

    # 2. Forged policy_only=False or as_of override is rejected before retrieval
    retriever.retrieve.reset_mock()
    for forged_payload in (
        {"query": "退货", "policy_only": False},
        {"query": "退货", "as_of": as_of + 86400},
        {"query": "退货", "doc_type": "manual"},
        {"query": "退货", "user_id": "USER-B"},
    ):
        bad = await search_policy_docs(
            forged_payload,
            principal=_customer(),
            retriever=retriever,
            as_of=as_of,
        )
        assert bad.ok is False
        assert bad.error_code in ("forged_filter_argument", "forged_identity_argument")
    retriever.retrieve.assert_not_called()

    # 3. Expired policy or wrong model yields no_evidence
    retriever.retrieve.return_value = RetrievalResult(
        status="no_evidence",
        as_of=as_of,
        doc_type="policy",
        evidence=[],
        message=NO_EVIDENCE_MESSAGE,
        rerank_threshold=0.35,
    )
    no_ev = await search_policy_docs(
        {"query": "旧版政策", "product_model": "UNKNOWN-MODEL-999"},
        principal=_customer(),
        retriever=retriever,
        as_of=as_of,
    )
    assert no_ev.ok is True
    assert no_ev.error_code == "no_evidence"
    assert no_ev.summary == NO_EVIDENCE_MESSAGE
    assert no_ev.data is not None
    assert no_ev.data["policy_only"] is True
