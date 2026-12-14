"""Pure Python authoritative RiskEngine for after-sales submissions (SPEC §6.1).

Evaluates composable rules R1-R4 on freshly verified eligibility and database
facts, returning ALL triggered rules in a single authoritative decision:
- Eligibility rejected -> ``decision='reject'``, ``risk_level=None``
- Eligible + no hit rules -> ``decision='auto_approve'``, ``risk_level='low'``
- Eligible + >= 1 hit rule -> ``decision='require_review'``, ``risk_level='high'``
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from ecommerce_customer_agent.services.after_sales import (
    ItemEligibilityDecision,
    format_decimal_2dp,
)

RULE_R1_HIGH_AMOUNT = "R1_HIGH_AMOUNT"
RULE_R2_ACTIVATED_RETURN = "R2_ACTIVATED_RETURN"
RULE_R3_EXPIRED_RETURN_APPEAL = "R3_EXPIRED_RETURN_APPEAL"
RULE_R4_FREQUENT_REFUNDS = "R4_FREQUENT_REFUNDS"

RiskDecision = Literal["auto_approve", "require_review", "reject"]
RiskLevel = Literal["low", "high"]

_REFUND_TYPES = frozenset({"refund", "return_refund"})


@dataclass(frozen=True, slots=True)
class RiskEvaluationInput:
    """Authoritative inputs supplied by Tx-1 / Tx-3 after locking fresh DB rows."""

    eligibility: ItemEligibilityDecision
    is_activated: bool
    refund_requests_30d: int | None = None
    auto_approve_max_amount: Decimal = Decimal("500.00")
    refund_30d_threshold: int = 3


@dataclass(frozen=True, slots=True)
class RiskEvaluationResult:
    """Single authoritative risk decision carrying all triggered rules."""

    stage: Literal["authoritative"]
    decision: RiskDecision
    risk_level: RiskLevel | None
    hit_rules: tuple[str, ...]
    risk_reasons: tuple[str, ...]
    refund_requests_30d: int | None
    policy_version: str


def evaluate_authoritative_risk(ctx: RiskEvaluationInput) -> RiskEvaluationResult:
    """Run deterministic composable risk rules R1-R4 (SPEC §6.1).

    Non-refund types (``exchange``, ``warranty``) and ineligible submissions
    always record ``refund_requests_30d=None`` (never defaulted to 0).
    """
    elig = ctx.eligibility
    if not elig.eligible:
        return RiskEvaluationResult(
            stage="authoritative",
            decision="reject",
            risk_level=None,
            hit_rules=(),
            risk_reasons=(),
            refund_requests_30d=None,
            policy_version=elig.policy_version,
        )

    if elig.ticket_type not in _REFUND_TYPES:
        return RiskEvaluationResult(
            stage="authoritative",
            decision="auto_approve",
            risk_level="low",
            hit_rules=(),
            risk_reasons=(),
            refund_requests_30d=None,
            policy_version=elig.policy_version,
        )

    if ctx.refund_requests_30d is None or ctx.refund_requests_30d < 1:
        raise ValueError(
            "refund_requests_30d must be a positive integer (>= 1) for eligible refund submissions"
        )

    hit_rules: list[str] = []
    risk_reasons: list[str] = []

    # R1: High refund amount (strictly greater than threshold; 500.00 does NOT trigger)
    if elig.eligible_refund_amount > ctx.auto_approve_max_amount:
        hit_rules.append(RULE_R1_HIGH_AMOUNT)
        risk_reasons.append(
            f"退款金额 ¥{format_decimal_2dp(elig.eligible_refund_amount)} "
            f"超过自动受理阈值 ¥{format_decimal_2dp(ctx.auto_approve_max_amount)}"
        )

    # R2: Activated 3C device return (only return_refund; opened-unactivated does NOT trigger)
    if elig.ticket_type == "return_refund" and ctx.is_activated:
        hit_rules.append(RULE_R2_ACTIVATED_RETURN)
        risk_reasons.append("已激活 3C 单品申请退货退款，需人工复核设备状态")

    # R3: Over-D7 return appeal within exception/warranty window
    if elig.ticket_type == "return_refund" and elig.is_exception_appeal:
        hit_rules.append(RULE_R3_EXPIRED_RETURN_APPEAL)
        risk_reasons.append("超过 7 天常规退货期的质量/例外退货申诉，需人工审核")

    # R4: Frequent refunds in rolling 720h window (neutral risk escalation, never fraud claim)
    if ctx.refund_requests_30d >= ctx.refund_30d_threshold:
        hit_rules.append(RULE_R4_FREQUENT_REFUNDS)
        risk_reasons.append(
            f"近 30 天（720 小时）累计退款申请达 {ctx.refund_requests_30d} 笔，"
            f"达到复核阈值（{ctx.refund_30d_threshold} 笔）"
        )

    if hit_rules:
        return RiskEvaluationResult(
            stage="authoritative",
            decision="require_review",
            risk_level="high",
            hit_rules=tuple(hit_rules),
            risk_reasons=tuple(risk_reasons),
            refund_requests_30d=ctx.refund_requests_30d,
            policy_version=elig.policy_version,
        )

    return RiskEvaluationResult(
        stage="authoritative",
        decision="auto_approve",
        risk_level="low",
        hit_rules=(),
        risk_reasons=(),
        refund_requests_30d=ctx.refund_requests_30d,
        policy_version=elig.policy_version,
    )
