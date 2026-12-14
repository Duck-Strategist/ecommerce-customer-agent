"""Unit tests for pure Python authoritative RiskEngine (SPEC §6.1, M3-01..03)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from ecommerce_customer_agent.guardrails.risk_engine import (
    RULE_R1_HIGH_AMOUNT,
    RULE_R2_ACTIVATED_RETURN,
    RULE_R3_EXPIRED_RETURN_APPEAL,
    RULE_R4_FREQUENT_REFUNDS,
    RiskEvaluationInput,
    evaluate_authoritative_risk,
)
from ecommerce_customer_agent.services.after_sales import (
    AfterSalesReasonCode,
    AfterSalesTicketType,
    ItemEligibilityDecision,
)


def _elig(
    *,
    eligible: bool = True,
    ticket_type: AfterSalesTicketType = "return_refund",
    reason_code: AfterSalesReasonCode = "normal",
    amount: Decimal = Decimal("299.00"),
    is_exception_appeal: bool = False,
) -> ItemEligibilityDecision:
    return ItemEligibilityDecision(
        eligible=eligible,
        rejection_code=None if eligible else "return_window_expired",
        summary="ok" if eligible else "rejected",
        order_id="ORD-1",
        order_item_id="ITEM-1",
        ticket_type=ticket_type,
        reason_code=reason_code,
        policy_version="2026.12.v1",
        line_paid_amount=amount,
        consumed_refund_amount=Decimal("0.00"),
        remaining_refundable_amount=amount,
        eligible_refund_amount=amount
        if ticket_type in ("refund", "return_refund")
        else Decimal("0.00"),
        is_exception_appeal=is_exception_appeal,
    )


def test_r1_amount_boundary_500_00_vs_500_01() -> None:
    below = evaluate_authoritative_risk(
        RiskEvaluationInput(
            eligibility=_elig(amount=Decimal("500.00")),
            is_activated=False,
            refund_requests_30d=1,
        )
    )
    assert below.decision == "auto_approve"
    assert below.risk_level == "low"
    assert below.hit_rules == ()
    assert below.refund_requests_30d == 1

    above = evaluate_authoritative_risk(
        RiskEvaluationInput(
            eligibility=_elig(amount=Decimal("500.01")),
            is_activated=False,
            refund_requests_30d=1,
        )
    )
    assert above.decision == "require_review"
    assert above.risk_level == "high"
    assert above.hit_rules == (RULE_R1_HIGH_AMOUNT,)


def test_r2_activated_return_only_and_opened_unactivated_control() -> None:
    activated = evaluate_authoritative_risk(
        RiskEvaluationInput(
            eligibility=_elig(amount=Decimal("399.00"), ticket_type="return_refund"),
            is_activated=True,
            refund_requests_30d=1,
        )
    )
    assert activated.decision == "require_review"
    assert activated.hit_rules == (RULE_R2_ACTIVATED_RETURN,)

    unactivated = evaluate_authoritative_risk(
        RiskEvaluationInput(
            eligibility=_elig(amount=Decimal("399.00"), ticket_type="return_refund"),
            is_activated=False,
            refund_requests_30d=1,
        )
    )
    assert unactivated.decision == "auto_approve"
    assert unactivated.hit_rules == ()


def test_r3_expired_return_appeal_only() -> None:
    res = evaluate_authoritative_risk(
        RiskEvaluationInput(
            eligibility=_elig(
                amount=Decimal("299.00"),
                ticket_type="return_refund",
                reason_code="exception",
                is_exception_appeal=True,
            ),
            is_activated=False,
            refund_requests_30d=1,
        )
    )
    assert res.decision == "require_review"
    assert res.hit_rules == (RULE_R3_EXPIRED_RETURN_APPEAL,)


def test_r4_frequent_refunds_threshold_2_vs_3() -> None:
    two = evaluate_authoritative_risk(
        RiskEvaluationInput(
            eligibility=_elig(amount=Decimal("299.00")),
            is_activated=False,
            refund_requests_30d=2,
        )
    )
    assert two.decision == "auto_approve"
    assert two.hit_rules == ()

    three = evaluate_authoritative_risk(
        RiskEvaluationInput(
            eligibility=_elig(amount=Decimal("299.00")),
            is_activated=False,
            refund_requests_30d=3,
        )
    )
    assert three.decision == "require_review"
    assert three.hit_rules == (RULE_R4_FREQUENT_REFUNDS,)
    assert "欺诈" not in " ".join(three.risk_reasons)


def test_combined_r1_r2_r3_r4_returns_all_rules_in_single_decision() -> None:
    res = evaluate_authoritative_risk(
        RiskEvaluationInput(
            eligibility=_elig(
                amount=Decimal("4299.00"),
                ticket_type="return_refund",
                reason_code="exception",
                is_exception_appeal=True,
            ),
            is_activated=True,
            refund_requests_30d=3,
        )
    )
    assert res.decision == "require_review"
    assert res.risk_level == "high"
    assert res.hit_rules == (
        RULE_R1_HIGH_AMOUNT,
        RULE_R2_ACTIVATED_RETURN,
        RULE_R3_EXPIRED_RETURN_APPEAL,
        RULE_R4_FREQUENT_REFUNDS,
    )
    assert len(res.risk_reasons) == 4


def test_non_refund_types_and_rejected_eligibility_keep_refund_requests_30d_null() -> None:
    for ttype in ("exchange", "warranty"):
        res = evaluate_authoritative_risk(
            RiskEvaluationInput(
                eligibility=_elig(
                    amount=Decimal("4299.00"),
                    ticket_type=ttype,
                    reason_code="quality",
                ),
                is_activated=True,
                refund_requests_30d=None,
            )
        )
        assert res.decision == "auto_approve"
        assert res.risk_level == "low"
        assert res.refund_requests_30d is None
        assert res.hit_rules == ()

    rej = evaluate_authoritative_risk(
        RiskEvaluationInput(
            eligibility=_elig(eligible=False),
            is_activated=True,
            refund_requests_30d=None,
        )
    )
    assert rej.decision == "reject"
    assert rej.risk_level is None
    assert rej.refund_requests_30d is None
    assert rej.hit_rules == ()

    with pytest.raises(ValueError, match="refund_requests_30d"):
        evaluate_authoritative_risk(
            RiskEvaluationInput(
                eligibility=_elig(ticket_type="return_refund"),
                is_activated=False,
                refund_requests_30d=None,
            )
        )
