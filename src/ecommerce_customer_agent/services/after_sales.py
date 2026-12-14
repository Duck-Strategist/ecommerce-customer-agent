"""Shared item-level after-sales eligibility, entitlement, and confirmation service.

Covers SPEC §5.3 and §6.1:
- Pure deterministic item eligibility & entitlement function shared by pre-check
  (PR-02), Tx-1 (PR-03), and Tx-3 revalidation (PR-08).
- Server-generated stable ``action_id`` and HMAC-SHA256 signed confirmation
  snapshot persisted in ``user_confirmations`` (default 10 minutes TTL).
- Zero writes to ``after_sales_tickets``, ``risk_assessments``, or
  ``approval_requests`` prior to explicit customer confirmation.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal, cast
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field
from sqlalchemy import CursorResult, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.after_sales import (
    ACTIVE_AFTER_SALES_STATUSES,
    AfterSalesTicket,
    RiskAssessment,
)
from ecommerce_customer_agent.db.models.approval import ApprovalRequest
from ecommerce_customer_agent.db.models.audit_log import AuditLog
from ecommerce_customer_agent.db.models.confirmation import UserConfirmation
from ecommerce_customer_agent.db.models.order import Order, OrderItem
from ecommerce_customer_agent.db.repositories.after_sales import AfterSalesRepository
from ecommerce_customer_agent.db.repositories.confirmations import UserConfirmationRepository
from ecommerce_customer_agent.db.repositories.conversations import ConversationRepository
from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.observability.masking import mask_text
from ecommerce_customer_agent.services.address_change import (
    ConfirmationIdempotencyConflictError,
    ConversationNotFoundError,
    compute_confirmation_snapshot_hmac,
    format_utc_timestamp,
    verify_confirmation_snapshot_hmac,
)
from ecommerce_customer_agent.services.thread_lease import (
    ThreadLease,
    append_fenced_audit_log,
    assert_lease_held_in_tx,
)

logger = get_logger(__name__)

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

AfterSalesTicketType = Literal["refund", "return_refund", "exchange", "warranty"]
AfterSalesReasonCode = Literal["normal", "quality", "exception"]

AFTER_SALES_ACTION_TYPE = "after_sales_submit"
AFTER_SALES_CONFIRMATION_SUMMARY_MARKER_KIND = "after_sales_confirmation_summary"

_ACTIVE_TICKET_STATUS_SET: frozenset[str] = frozenset(ACTIVE_AFTER_SALES_STATUSES)
_REFUND_TICKET_TYPES: frozenset[str] = frozenset({"refund", "return_refund"})
_BALANCE_CONSUMING_STATUSES: frozenset[str] = frozenset((*ACTIVE_AFTER_SALES_STATUSES, "completed"))
_DELIVERED_ORDER_STATUSES: frozenset[str] = frozenset({"delivered", "completed"})
_TWO_DP = Decimal("0.01")


def format_decimal_2dp(amount: Decimal) -> str:
    """Format a Decimal monetary amount as a canonical 2-decimal string."""
    return f"{amount.quantize(_TWO_DP):.2f}"


def build_after_sales_confirmation_summary_marker(
    *,
    confirmation_id: str,
    action_id: str,
    order_id: str,
    order_item_id: str,
    ticket_type: str,
    reprompted: bool = False,
) -> dict[str, Any]:
    """Build sanitized tool_summary marker recording an assistant after-sales summary."""
    return {
        "kind": AFTER_SALES_CONFIRMATION_SUMMARY_MARKER_KIND,
        "action_type": AFTER_SALES_ACTION_TYPE,
        "confirmation_id": confirmation_id,
        "action_id": action_id,
        "order_id": order_id,
        "order_item_id": order_item_id,
        "ticket_type": ticket_type,
        "reprompted": reprompted,
    }


def compute_warranty_anniversary_date(delivered_shanghai_date: date) -> date:
    """Compute the 1-year anniversary date in Asia/Shanghai (Feb 29 -> Feb 28 in non-leap year)."""
    next_year = delivered_shanghai_date.year + 1
    try:
        return delivered_shanghai_date.replace(year=next_year)
    except ValueError:
        return date(next_year, 2, 28)


@dataclass(frozen=True, slots=True)
class ExistingItemTicket:
    """Minimal immutable snapshot of an existing ticket on an ``order_item_id``."""

    ticket_id: str
    action_id: str
    ticket_type: str
    status: str
    refund_amount: Decimal

    @classmethod
    def from_orm(cls, row: AfterSalesTicket) -> ExistingItemTicket:
        return cls(
            ticket_id=row.ticket_id,
            action_id=row.action_id,
            ticket_type=row.ticket_type,
            status=row.status,
            refund_amount=Decimal(row.refund_amount).quantize(_TWO_DP),
        )


@dataclass(frozen=True, slots=True)
class ItemEligibilityDecision:
    """Deterministic item-level eligibility and entitlement decision (SPEC §5.3, §6.1).

    Shared across pre-check (PR-02), Tx-1 (PR-03), and Tx-3 revalidation (PR-08).
    """

    eligible: bool
    rejection_code: str | None
    summary: str
    order_id: str
    order_item_id: str
    ticket_type: AfterSalesTicketType
    reason_code: AfterSalesReasonCode
    policy_version: str
    line_paid_amount: Decimal
    consumed_refund_amount: Decimal
    remaining_refundable_amount: Decimal
    eligible_refund_amount: Decimal
    days_since_delivery: int | None = None
    anniversary_date: date | None = None
    is_exception_appeal: bool = False
    existing_active_ticket_id: str | None = None
    existing_active_ticket_type: str | None = None
    existing_active_ticket_status: str | None = None


def evaluate_item_after_sales_eligibility(
    *,
    order_id: str,
    order_status: str,
    delivered_at: datetime | None,
    order_item_id: str,
    quantity: int,
    unit_price: Decimal,
    is_activated: bool,
    is_opened: bool,
    ticket_type: AfterSalesTicketType,
    reason_code: AfterSalesReasonCode,
    existing_tickets: Sequence[ExistingItemTicket],
    policy_version: str,
    now: datetime,
    exclude_ticket_id: str | None = None,
) -> ItemEligibilityDecision:
    """Evaluate item-level after-sales eligibility and remaining refund entitlement.

    Pure deterministic function: callers must pass freshly read PostgreSQL rows
    and authoritative database UTC time (``clock_timestamp()``).
    """
    _ = (is_activated, is_opened)  # Preserved in signature for uniform Tx-1/Tx-3 callers.

    line_paid = (Decimal(unit_price) * Decimal(quantity)).quantize(_TWO_DP)
    relevant = [t for t in existing_tickets if t.ticket_id != exclude_ticket_id]

    consumed_refund = sum(
        (
            Decimal(t.refund_amount).quantize(_TWO_DP)
            for t in relevant
            if t.ticket_type in _REFUND_TICKET_TYPES and t.status in _BALANCE_CONSUMING_STATUSES
        ),
        Decimal("0.00"),
    ).quantize(_TWO_DP)
    remaining_refundable = max(Decimal("0.00"), (line_paid - consumed_refund).quantize(_TWO_DP))

    def _reject(
        code: str,
        summary: str,
        *,
        days: int | None = None,
        anniv: date | None = None,
        active_ticket: ExistingItemTicket | None = None,
    ) -> ItemEligibilityDecision:
        return ItemEligibilityDecision(
            eligible=False,
            rejection_code=code,
            summary=summary,
            order_id=order_id,
            order_item_id=order_item_id,
            ticket_type=ticket_type,
            reason_code=reason_code,
            policy_version=policy_version,
            line_paid_amount=line_paid,
            consumed_refund_amount=consumed_refund,
            remaining_refundable_amount=remaining_refundable,
            eligible_refund_amount=Decimal("0.00"),
            days_since_delivery=days,
            anniversary_date=anniv,
            is_exception_appeal=False,
            existing_active_ticket_id=active_ticket.ticket_id if active_ticket else None,
            existing_active_ticket_type=active_ticket.ticket_type if active_ticket else None,
            existing_active_ticket_status=active_ticket.status if active_ticket else None,
        )

    # 1. Active ticket occupation (at most one active ticket per order_item_id)
    for t in relevant:
        if t.status in _ACTIVE_TICKET_STATUS_SET:
            return _reject(
                "active_ticket_exists",
                f"该商品明细已有处理中的售后单（{t.ticket_id}，类型：{t.ticket_type}，状态：{t.status}），暂不可重复发起申请。",
                active_ticket=t,
            )

    # 2. Completed full refund blocks all subsequent after-sales on this item
    has_completed_refund = any(
        t.ticket_type in _REFUND_TICKET_TYPES and t.status == "completed" for t in relevant
    )
    if has_completed_refund and remaining_refundable <= Decimal("0.00"):
        return _reject(
            "item_already_fully_refunded",
            "该商品明细已完成全额退款，不可再次发起售后申请。",
        )

    # 3. Completed exchange restricts subsequent after-sales to warranty only
    has_completed_exchange = any(
        t.ticket_type == "exchange" and t.status == "completed" for t in relevant
    )
    if has_completed_exchange and ticket_type != "warranty":
        return _reject(
            "exchanged_item_warranty_only",
            "该商品明细已完成换货，后续仅支持在质保期内申请保修服务。",
        )

    # 4. Refund-only (paid & unshipped)
    if ticket_type == "refund":
        if order_status != "paid":
            return _reject(
                "order_status_ineligible_for_refund",
                f"订单当前状态为 {order_status}，仅已支付且未发货订单支持申请仅退款。",
            )
        if remaining_refundable <= Decimal("0.00"):
            return _reject(
                "no_remaining_refundable_balance",
                "该商品明细剩余可退金额为 0.00 元，无法申请退款。",
            )
        return ItemEligibilityDecision(
            eligible=True,
            rejection_code=None,
            summary=(
                f"明细 {order_item_id} 符合仅退款预检条件，"
                f"预估可退金额 ¥{format_decimal_2dp(remaining_refundable)}。"
            ),
            order_id=order_id,
            order_item_id=order_item_id,
            ticket_type=ticket_type,
            reason_code=reason_code,
            policy_version=policy_version,
            line_paid_amount=line_paid,
            consumed_refund_amount=consumed_refund,
            remaining_refundable_amount=remaining_refundable,
            eligible_refund_amount=remaining_refundable,
            days_since_delivery=None,
            anniversary_date=None,
            is_exception_appeal=False,
        )

    # 5. Delivered/completed types: return_refund, exchange, warranty
    if order_status not in _DELIVERED_ORDER_STATUSES:
        return _reject(
            "order_not_delivered",
            f"订单当前状态为 {order_status}，需签收后方可申请该类型售后。",
        )

    if delivered_at is None:
        return _reject(
            "delivery_time_missing",
            "订单缺少有效签收时间，已暂停受理，请核实物流签收记录后再试。",
        )

    now_utc = now.astimezone(UTC)
    delivered_utc = delivered_at.astimezone(UTC)
    if delivered_utc > now_utc:
        return _reject(
            "delivery_time_invalid_future",
            "订单签收时间晚于当前时间，已暂停受理，请核实签收记录后再试。",
        )

    delivered_sh_date = delivered_utc.astimezone(SHANGHAI_TZ).date()
    now_sh_date = now_utc.astimezone(SHANGHAI_TZ).date()
    days_since_delivery = (now_sh_date - delivered_sh_date).days
    if days_since_delivery < 0:
        return _reject(
            "delivery_time_invalid_future",
            "订单签收日期晚于当前日期，已暂停受理，请核实签收记录后再试。",
        )
    anniv_date = compute_warranty_anniversary_date(delivered_sh_date)
    within_warranty = now_sh_date <= anniv_date

    if ticket_type == "return_refund":
        if remaining_refundable <= Decimal("0.00"):
            return _reject(
                "no_remaining_refundable_balance",
                "该商品明细剩余可退金额为 0.00 元，无法申请退货退款。",
                days=days_since_delivery,
                anniv=anniv_date,
            )
        if days_since_delivery <= 7:
            return ItemEligibilityDecision(
                eligible=True,
                rejection_code=None,
                summary=(
                    f"明细 {order_item_id} 处于签收后 7 天退货期内（D{days_since_delivery}），"
                    f"预估可退金额 ¥{format_decimal_2dp(remaining_refundable)}。"
                ),
                order_id=order_id,
                order_item_id=order_item_id,
                ticket_type=ticket_type,
                reason_code=reason_code,
                policy_version=policy_version,
                line_paid_amount=line_paid,
                consumed_refund_amount=consumed_refund,
                remaining_refundable_amount=remaining_refundable,
                eligible_refund_amount=remaining_refundable,
                days_since_delivery=days_since_delivery,
                anniversary_date=anniv_date,
                is_exception_appeal=False,
            )
        if within_warranty:
            if reason_code not in ("quality", "exception"):
                return _reject(
                    "return_window_expired",
                    f"已超过签收后 7 天无理由退货期（当前 D{days_since_delivery}），"
                    "超期退货需明确存在质量问题或例外申诉原因。",
                    days=days_since_delivery,
                    anniv=anniv_date,
                )
            return ItemEligibilityDecision(
                eligible=True,
                rejection_code=None,
                summary=(
                    f"明细 {order_item_id} 已超过 7 天常规退货期（D{days_since_delivery}），"
                    "按质量/例外申诉受理，"
                    f"预估可退金额 ¥{format_decimal_2dp(remaining_refundable)}"
                    "（最终以确认后风控复核为准）。"
                ),
                order_id=order_id,
                order_item_id=order_item_id,
                ticket_type=ticket_type,
                reason_code=reason_code,
                policy_version=policy_version,
                line_paid_amount=line_paid,
                consumed_refund_amount=consumed_refund,
                remaining_refundable_amount=remaining_refundable,
                eligible_refund_amount=remaining_refundable,
                days_since_delivery=days_since_delivery,
                anniversary_date=anniv_date,
                is_exception_appeal=True,
            )
        return _reject(
            "return_window_expired",
            f"已超过签收满一周年期限（截止 {anniv_date.isoformat()}），不可再申请退货退款。",
            days=days_since_delivery,
            anniv=anniv_date,
        )

    if ticket_type == "exchange":
        if reason_code != "quality":
            return _reject(
                "quality_reason_required",
                "换货服务仅适用于商品存在明确质量问题的情形。",
                days=days_since_delivery,
                anniv=anniv_date,
            )
        if days_since_delivery > 15:
            return _reject(
                "exchange_window_expired",
                f"已超过签收后 15 天质量换货期限（当前 D{days_since_delivery}），"
                "如需维修可申请质保保修。",
                days=days_since_delivery,
                anniv=anniv_date,
            )
        return ItemEligibilityDecision(
            eligible=True,
            rejection_code=None,
            summary=(
                f"明细 {order_item_id} 处于签收后 15 天质量换货期内（D{days_since_delivery}），"
                "换货申请不涉及退款（退款金额 ¥0.00）。"
            ),
            order_id=order_id,
            order_item_id=order_item_id,
            ticket_type=ticket_type,
            reason_code=reason_code,
            policy_version=policy_version,
            line_paid_amount=line_paid,
            consumed_refund_amount=consumed_refund,
            remaining_refundable_amount=remaining_refundable,
            eligible_refund_amount=Decimal("0.00"),
            days_since_delivery=days_since_delivery,
            anniversary_date=anniv_date,
            is_exception_appeal=False,
        )

    # warranty
    if reason_code != "quality":
        return _reject(
            "quality_reason_required",
            "保修服务仅适用于商品存在明确质量或故障问题的情形。",
            days=days_since_delivery,
            anniv=anniv_date,
        )
    if not within_warranty:
        return _reject(
            "warranty_window_expired",
            f"已超过签收满一周年质保期（截止 {anniv_date.isoformat()}），无法申请免费保修。",
            days=days_since_delivery,
            anniv=anniv_date,
        )
    return ItemEligibilityDecision(
        eligible=True,
        rejection_code=None,
        summary=(
            f"明细 {order_item_id} 处于一年质保期内（截止 {anniv_date.isoformat()}），"
            "保修申请不涉及退款（退款金额 ¥0.00）。"
        ),
        order_id=order_id,
        order_item_id=order_item_id,
        ticket_type=ticket_type,
        reason_code=reason_code,
        policy_version=policy_version,
        line_paid_amount=line_paid,
        consumed_refund_amount=consumed_refund,
        remaining_refundable_amount=remaining_refundable,
        eligible_refund_amount=Decimal("0.00"),
        days_since_delivery=days_since_delivery,
        anniversary_date=anniv_date,
        is_exception_appeal=False,
    )


def build_after_sales_confirmation_snapshot(
    *,
    user_id: str,
    conversation_id: str,
    action_id: str,
    action_type: str,
    order_id: str,
    order_item_id: str,
    ticket_type: str,
    reason_code: str,
    reason: str,
    refund_amount: Decimal | str,
    policy_version: str,
    expires_at: datetime,
) -> dict[str, Any]:
    """Build canonical sorted-key confirmation snapshot bound by HMAC-SHA256 (SPEC §5.3)."""
    amount_str = (
        format_decimal_2dp(refund_amount)
        if isinstance(refund_amount, Decimal)
        else format_decimal_2dp(Decimal(refund_amount))
    )
    return {
        "action_id": action_id,
        "action_type": action_type,
        "conversation_id": conversation_id,
        "expires_at": format_utc_timestamp(expires_at),
        "order_id": order_id,
        "order_item_id": order_item_id,
        "policy_version": policy_version,
        "reason": mask_text(reason.strip()),
        "reason_code": reason_code,
        "refund_amount": amount_str,
        "ticket_type": ticket_type,
        "user_id": user_id,
    }


def verify_after_sales_confirmation_hmac(
    confirmation: UserConfirmation,
    *,
    hmac_secret: str | bytes,
) -> bool:
    """Verify stored ``after_sales_submit`` confirmation integrity in constant time.

    Explicitly rejects non-after-sales confirmations (such as ``address_change``)
    so confirmations can never be cross-used across action types.
    """
    if confirmation.action_type != AFTER_SALES_ACTION_TYPE:
        return False

    payload = confirmation.action_payload
    if not isinstance(payload, dict):
        return False

    required_str_keys = (
        "order_id",
        "order_item_id",
        "ticket_type",
        "reason_code",
        "reason",
        "refund_amount",
        "policy_version",
    )
    for key in required_str_keys:
        val = payload.get(key)
        if not isinstance(val, str) or not val:
            return False

    try:
        snapshot = build_after_sales_confirmation_snapshot(
            user_id=confirmation.user_id,
            conversation_id=confirmation.conversation_id,
            action_id=confirmation.action_id,
            action_type=confirmation.action_type,
            order_id=payload["order_id"],
            order_item_id=payload["order_item_id"],
            ticket_type=payload["ticket_type"],
            reason_code=payload["reason_code"],
            reason=payload["reason"],
            refund_amount=payload["refund_amount"],
            policy_version=payload["policy_version"],
            expires_at=confirmation.expires_at,
        )
    except Exception:
        return False

    return verify_confirmation_snapshot_hmac(
        snapshot,
        confirmation.payload_hash,
        hmac_secret=hmac_secret,
    )


class CandidateOrderItemDTO(BaseModel):
    """Sanitized order item summary returned when target disambiguation is required."""

    order_item_id: str
    product_model: str
    product_name: str
    variant: str
    quantity: int
    unit_price: str
    is_activated: bool
    is_opened: bool


class EligibilityPreviewResult(BaseModel):
    """Structured result of ``AfterSalesPreparationService.check_item_eligibility``."""

    ok: bool
    eligible: bool = False
    error_code: str | None = None
    summary: str
    order_id: str | None = None
    order_item_id: str | None = None
    order_status: str | None = None
    ticket_type: str | None = None
    reason_code: str | None = None
    policy_version: str | None = None
    line_paid_amount: str | None = None
    remaining_refundable_amount: str | None = None
    estimated_refund_amount: str | None = None
    days_since_delivery: int | None = None
    anniversary_date: str | None = None
    is_exception_appeal: bool = False
    existing_active_ticket_id: str | None = None
    existing_active_ticket_type: str | None = None
    existing_active_ticket_status: str | None = None
    candidate_items: list[CandidateOrderItemDTO] = Field(default_factory=list)


class AfterSalesConfirmationPreparationResult(BaseModel):
    """Structured result of ``AfterSalesPreparationService.prepare_confirmation``."""

    ok: bool
    error_code: str | None = None
    summary: str
    confirmation_id: str | None = None
    action_id: str | None = None
    action_type: str = AFTER_SALES_ACTION_TYPE
    order_id: str | None = None
    order_item_id: str | None = None
    ticket_type: str | None = None
    reason_code: str | None = None
    reason_masked: str | None = None
    refund_amount: str | None = None
    policy_version: str | None = None
    status: str | None = None
    expires_at: datetime | None = None
    replayed: bool = False
    invalidated_confirmation_ids: list[str] = Field(default_factory=list)
    candidate_items: list[CandidateOrderItemDTO] = Field(default_factory=list)


def _to_candidate_dto(item: OrderItem) -> CandidateOrderItemDTO:
    return CandidateOrderItemDTO(
        order_item_id=item.order_item_id,
        product_model=item.product_model_snapshot,
        product_name=item.product_name_snapshot,
        variant=item.variant_snapshot,
        quantity=item.quantity,
        unit_price=format_decimal_2dp(Decimal(item.unit_price)),
        is_activated=item.is_activated,
        is_opened=item.is_opened,
    )


class AfterSalesPreparationService:
    """Owner-scoped item eligibility preview and confirmation preparation service."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        hmac_secret: str | bytes,
        confirmation_ttl_seconds: int = 600,
        policy_version: str = "2026.12.v1",
    ) -> None:
        self._session_factory = session_factory
        self._hmac_secret = hmac_secret
        self._confirmation_ttl_seconds = confirmation_ttl_seconds
        self._policy_version = policy_version

    @classmethod
    def from_settings(
        cls,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
    ) -> AfterSalesPreparationService:
        return cls(
            session_factory,
            hmac_secret=settings.hmac_signing_secret.get_secret_value(),
            confirmation_ttl_seconds=settings.confirmation_ttl_seconds,
            policy_version=settings.after_sales_policy_version,
        )

    def verify_confirmation_hmac(self, confirmation: UserConfirmation) -> bool:
        """Verify stored confirmation HMAC using this service's server secret."""
        return verify_after_sales_confirmation_hmac(
            confirmation,
            hmac_secret=self._hmac_secret,
        )

    async def _load_owner_order_and_items(
        self,
        session: AsyncSession,
        *,
        user_id: str,
        order_id: str,
    ) -> tuple[Order | None, list[OrderItem]]:
        order = (
            await session.execute(
                select(Order).where(Order.order_id == order_id, Order.user_id == user_id)
            )
        ).scalar_one_or_none()
        if order is None:
            return None, []
        items = list(
            (
                await session.execute(
                    select(OrderItem)
                    .where(OrderItem.order_id == order.order_id)
                    .order_by(OrderItem.order_item_id.asc())
                )
            )
            .scalars()
            .all()
        )
        return order, items

    async def _load_item_tickets(
        self,
        session: AsyncSession,
        *,
        user_id: str,
        order_item_id: str,
    ) -> list[ExistingItemTicket]:
        rows = (
            (
                await session.execute(
                    select(AfterSalesTicket).where(
                        AfterSalesTicket.order_item_id == order_item_id,
                        AfterSalesTicket.user_id == user_id,
                    )
                )
            )
            .scalars()
            .all()
        )
        return [ExistingItemTicket.from_orm(r) for r in rows]

    async def check_item_eligibility(
        self,
        *,
        principal: Principal,
        order_id: str,
        order_item_id: str | None,
        ticket_type: AfterSalesTicketType,
        reason_code: AfterSalesReasonCode = "normal",
    ) -> EligibilityPreviewResult:
        """Read-only preliminary eligibility check against fresh PostgreSQL data.

        Creates ZERO rows in any table.
        """
        async with self._session_factory() as session:
            now_utc: datetime = (
                (await session.execute(text("SELECT clock_timestamp()")))
                .scalar_one()
                .astimezone(UTC)
            )
            order, items = await self._load_owner_order_and_items(
                session,
                user_id=principal.user_id,
                order_id=order_id,
            )
            if order is None:
                return EligibilityPreviewResult(
                    ok=False,
                    eligible=False,
                    error_code="order_not_found",
                    summary="未查询到对应的本人订单，请核对订单号后重试。",
                )

            target_item: OrderItem | None = None
            if order_item_id is None:
                if len(items) == 1:
                    target_item = items[0]
                else:
                    return EligibilityPreviewResult(
                        ok=False,
                        eligible=False,
                        error_code="ambiguous_target",
                        summary="该订单包含多个商品明细，请先明确需要办理售后的具体商品明细。",
                        order_id=order.order_id,
                        order_status=order.status,
                        candidate_items=[_to_candidate_dto(it) for it in items],
                    )
            else:
                for it in items:
                    if it.order_item_id == order_item_id:
                        target_item = it
                        break
                if target_item is None:
                    return EligibilityPreviewResult(
                        ok=False,
                        eligible=False,
                        error_code="order_item_not_found",
                        summary="未在该订单中找到指定的商品明细，请核对明细编号。",
                        order_id=order.order_id,
                        order_status=order.status,
                        candidate_items=[_to_candidate_dto(it) for it in items],
                    )

            existing = await self._load_item_tickets(
                session,
                user_id=principal.user_id,
                order_item_id=target_item.order_item_id,
            )
            decision = evaluate_item_after_sales_eligibility(
                order_id=order.order_id,
                order_status=order.status,
                delivered_at=order.delivered_at,
                order_item_id=target_item.order_item_id,
                quantity=target_item.quantity,
                unit_price=Decimal(target_item.unit_price),
                is_activated=target_item.is_activated,
                is_opened=target_item.is_opened,
                ticket_type=ticket_type,
                reason_code=reason_code,
                existing_tickets=existing,
                policy_version=self._policy_version,
                now=now_utc,
            )

        return EligibilityPreviewResult(
            ok=True,
            eligible=decision.eligible,
            error_code=decision.rejection_code,
            summary=decision.summary,
            order_id=decision.order_id,
            order_item_id=decision.order_item_id,
            order_status=order.status,
            ticket_type=decision.ticket_type,
            reason_code=decision.reason_code,
            policy_version=decision.policy_version,
            line_paid_amount=format_decimal_2dp(decision.line_paid_amount),
            remaining_refundable_amount=format_decimal_2dp(decision.remaining_refundable_amount),
            estimated_refund_amount=format_decimal_2dp(decision.eligible_refund_amount),
            days_since_delivery=decision.days_since_delivery,
            anniversary_date=(
                decision.anniversary_date.isoformat() if decision.anniversary_date else None
            ),
            is_exception_appeal=decision.is_exception_appeal,
            existing_active_ticket_id=decision.existing_active_ticket_id,
            existing_active_ticket_type=decision.existing_active_ticket_type,
            existing_active_ticket_status=decision.existing_active_ticket_status,
        )

    async def prepare_confirmation(
        self,
        *,
        principal: Principal,
        conversation_id: str,
        source_client_message_id: str,
        lease: ThreadLease,
        order_id: str,
        order_item_id: str | None,
        ticket_type: AfterSalesTicketType,
        reason_code: AfterSalesReasonCode,
        reason: str,
        trace_id: str,
    ) -> AfterSalesConfirmationPreparationResult:
        """Validate eligibility and persist a signed ``user_confirmations`` snapshot.

        Enforces:
        - Lease fencing in the write transaction.
        - Anti-IDOR ownership check on conversation, order, and item.
        - Clarification required when target item is ambiguous.
        - No confirmation created when item is ineligible.
        - Exact idempotent replay on ``(conversation_id, source_client_message_id)``
          without extending ``expires_at``, rejecting cross-action-type or parameter conflicts.
        - Zero writes to ``after_sales_tickets``, ``risk_assessments``, or ``approval_requests``.
        """
        masked_reason = mask_text(reason.strip())
        if not masked_reason:
            return AfterSalesConfirmationPreparationResult(
                ok=False,
                error_code="reason_required",
                summary="请先明确说明售后申请原因后再准备确认。",
                order_id=order_id,
                order_item_id=order_item_id,
            )

        async with self._session_factory() as session, session.begin():
            await assert_lease_held_in_tx(session, lease)

            conv_repo = ConversationRepository(session)
            conv = await conv_repo.get_by_id_for_user(
                user_id=principal.user_id,
                conversation_id=conversation_id,
            )
            if conv is None or conv.thread_id != lease.thread_id:
                raise ConversationNotFoundError(conversation_id)

            order, items = await self._load_owner_order_and_items(
                session,
                user_id=principal.user_id,
                order_id=order_id,
            )
            if order is None:
                return AfterSalesConfirmationPreparationResult(
                    ok=False,
                    error_code="order_not_found",
                    summary="未查询到对应的本人订单，无法准备售后确认。",
                )

            target_item: OrderItem | None = None
            if order_item_id is None:
                if len(items) == 1:
                    target_item = items[0]
                else:
                    return AfterSalesConfirmationPreparationResult(
                        ok=False,
                        error_code="ambiguous_target",
                        summary="该订单包含多个商品明细，请先明确要办理售后的具体商品明细后再确认。",
                        order_id=order.order_id,
                        candidate_items=[_to_candidate_dto(it) for it in items],
                    )
            else:
                for it in items:
                    if it.order_item_id == order_item_id:
                        target_item = it
                        break
                if target_item is None:
                    return AfterSalesConfirmationPreparationResult(
                        ok=False,
                        error_code="order_item_not_found",
                        summary="未在该订单中找到指定的商品明细，请核对后重试。",
                        order_id=order.order_id,
                        candidate_items=[_to_candidate_dto(it) for it in items],
                    )

            conf_repo = UserConfirmationRepository(session)
            existing_turn_conf = await conf_repo.get_by_source_turn(
                conversation_id=conversation_id,
                source_client_message_id=source_client_message_id,
                for_update=True,
            )

            now_utc, expires_at = await conf_repo.compute_db_window(
                ttl_seconds=self._confirmation_ttl_seconds
            )
            existing_tickets = await self._load_item_tickets(
                session,
                user_id=principal.user_id,
                order_item_id=target_item.order_item_id,
            )
            decision = evaluate_item_after_sales_eligibility(
                order_id=order.order_id,
                order_status=order.status,
                delivered_at=order.delivered_at,
                order_item_id=target_item.order_item_id,
                quantity=target_item.quantity,
                unit_price=Decimal(target_item.unit_price),
                is_activated=target_item.is_activated,
                is_opened=target_item.is_opened,
                ticket_type=ticket_type,
                reason_code=reason_code,
                existing_tickets=existing_tickets,
                policy_version=self._policy_version,
                now=now_utc,
            )

            if existing_turn_conf is not None:
                if existing_turn_conf.action_type != AFTER_SALES_ACTION_TYPE:
                    raise ConfirmationIdempotencyConflictError(
                        conversation_id,
                        source_client_message_id,
                    )
                ep = existing_turn_conf.action_payload
                expected_refund = format_decimal_2dp(decision.eligible_refund_amount)
                same_params = (
                    ep.get("order_id") == order.order_id
                    and ep.get("order_item_id") == target_item.order_item_id
                    and ep.get("ticket_type") == ticket_type
                    and ep.get("reason_code") == reason_code
                    and ep.get("reason") == masked_reason
                    and ep.get("refund_amount") == expected_refund
                    and ep.get("policy_version") == self._policy_version
                )
                if not same_params:
                    raise ConfirmationIdempotencyConflictError(
                        conversation_id,
                        source_client_message_id,
                    )
                # Replay returns original confirmation WITHOUT extending expires_at
                return AfterSalesConfirmationPreparationResult(
                    ok=True,
                    error_code=None,
                    summary=str(ep.get("display_summary") or decision.summary),
                    confirmation_id=existing_turn_conf.confirmation_id,
                    action_id=existing_turn_conf.action_id,
                    action_type=existing_turn_conf.action_type,
                    order_id=order.order_id,
                    order_item_id=target_item.order_item_id,
                    ticket_type=ticket_type,
                    reason_code=reason_code,
                    reason_masked=masked_reason,
                    refund_amount=str(ep.get("refund_amount")),
                    policy_version=str(ep.get("policy_version")),
                    status=existing_turn_conf.status,
                    expires_at=existing_turn_conf.expires_at,
                    replayed=True,
                )

            if not decision.eligible:
                return AfterSalesConfirmationPreparationResult(
                    ok=False,
                    error_code=decision.rejection_code,
                    summary=decision.summary,
                    order_id=decision.order_id,
                    order_item_id=decision.order_item_id,
                    ticket_type=decision.ticket_type,
                    reason_code=decision.reason_code,
                    reason_masked=masked_reason,
                    refund_amount=format_decimal_2dp(decision.eligible_refund_amount),
                    policy_version=decision.policy_version,
                )

            invalidated_ids = await conf_repo.invalidate_pending_for_order_item(
                user_id=principal.user_id,
                conversation_id=conversation_id,
                order_item_id=target_item.order_item_id,
                action_type=AFTER_SALES_ACTION_TYPE,
            )

            confirmation_id = f"conf_as_{uuid.uuid4().hex[:16]}"
            action_id = f"act_as_{uuid.uuid4().hex[:16]}"
            refund_amount_str = format_decimal_2dp(decision.eligible_refund_amount)
            display_summary = (
                f"请确认售后申请：订单 {order.order_id} 明细 {target_item.order_item_id}"
                f"（{target_item.product_name_snapshot} {target_item.variant_snapshot}），"
                f"类型 {ticket_type}，原因分类 {reason_code}，原因「{masked_reason}」，"
                f"预估退款金额 ¥{refund_amount_str}（政策版本 {self._policy_version}）。"
            )
            snapshot = build_after_sales_confirmation_snapshot(
                user_id=principal.user_id,
                conversation_id=conversation_id,
                action_id=action_id,
                action_type=AFTER_SALES_ACTION_TYPE,
                order_id=order.order_id,
                order_item_id=target_item.order_item_id,
                ticket_type=ticket_type,
                reason_code=reason_code,
                reason=masked_reason,
                refund_amount=refund_amount_str,
                policy_version=self._policy_version,
                expires_at=expires_at,
            )
            payload_hash = compute_confirmation_snapshot_hmac(
                snapshot,
                hmac_secret=self._hmac_secret,
            )
            action_payload: dict[str, Any] = {
                "order_id": order.order_id,
                "order_item_id": target_item.order_item_id,
                "product_model": target_item.product_model_snapshot,
                "product_name": target_item.product_name_snapshot,
                "variant": target_item.variant_snapshot,
                "ticket_type": ticket_type,
                "reason_code": reason_code,
                "reason": masked_reason,
                "refund_amount": refund_amount_str,
                "policy_version": self._policy_version,
                "display_summary": mask_text(display_summary),
            }
            created = await conf_repo.create_pending(
                confirmation_id=confirmation_id,
                conversation_id=conversation_id,
                user_id=principal.user_id,
                action_id=action_id,
                action_type=AFTER_SALES_ACTION_TYPE,
                source_client_message_id=source_client_message_id,
                action_payload=action_payload,
                payload_hash=payload_hash,
                expires_at=expires_at,
                created_at=now_utc,
            )
            await append_fenced_audit_log(
                session,
                lease=lease,
                actor_type="user",
                actor_id=principal.user_id,
                action="after_sales_confirmation_prepared",
                resource_type="user_confirmation",
                resource_id=created.confirmation_id,
                trace_id=trace_id,
                detail={
                    "action_id": created.action_id,
                    "action_type": AFTER_SALES_ACTION_TYPE,
                    "order_id": order.order_id,
                    "order_item_id": target_item.order_item_id,
                    "ticket_type": ticket_type,
                    "reason_code": reason_code,
                    "refund_amount": refund_amount_str,
                    "policy_version": self._policy_version,
                    "invalidated_confirmation_ids": invalidated_ids,
                },
            )

        return AfterSalesConfirmationPreparationResult(
            ok=True,
            error_code=None,
            summary=mask_text(display_summary),
            confirmation_id=created.confirmation_id,
            action_id=created.action_id,
            action_type=created.action_type,
            order_id=order.order_id,
            order_item_id=target_item.order_item_id,
            ticket_type=ticket_type,
            reason_code=reason_code,
            reason_masked=masked_reason,
            refund_amount=refund_amount_str,
            policy_version=self._policy_version,
            status=created.status,
            expires_at=created.expires_at,
            replayed=False,
            invalidated_confirmation_ids=invalidated_ids,
        )


class AfterSalesSubmissionResult(BaseModel):
    """Structured result of Tx-1 confirmed after-sales submission (SPEC §5.2, §6.1)."""

    ok: bool
    error_code: str | None = None
    summary: str
    decision: Literal["auto_approve", "require_review", "reject"] | None = None
    risk_level: Literal["low", "high"] | None = None
    hit_rules: list[str] = Field(default_factory=list)
    risk_reasons: list[str] = Field(default_factory=list)
    refund_requests_30d: int | None = None
    confirmation_id: str | None = None
    action_id: str | None = None
    ticket_id: str | None = None
    ticket_type: str | None = None
    ticket_status: str | None = None
    assessment_id: str | None = None
    approval_id: str | None = None
    approval_status: str | None = None
    approval_expires_at: datetime | None = None
    review_scope: str | None = None
    order_id: str | None = None
    order_item_id: str | None = None
    refund_amount: str | None = None
    policy_version: str | None = None
    replayed: bool = False
    reused_existing_ticket: bool = False
    reconfirmation_required: bool = False
    existing_active_ticket_id: str | None = None
    existing_active_ticket_type: str | None = None
    existing_active_ticket_status: str | None = None


class SimulatedSettlementResult(BaseModel):
    """Structured result of simulated processing settlement (SPEC §5.2)."""

    ok: bool
    error_code: str | None = None
    summary: str
    ticket_id: str
    status: str | None = None
    outcome_reason: str | None = None
    replayed: bool = False


class AfterSalesSubmissionService:
    """Tx-1 atomic after-sales submission service with authoritative RiskEngine.

    Executes in ``READ COMMITTED`` with strict lock ordering:
    ``thread_execution_leases -> conversations -> users -> orders -> order_items -> confirmations``.
    """

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        hmac_secret: str | bytes,
        policy_version: str = "2026.12.v1",
        auto_approve_max_amount: Decimal = Decimal("500.00"),
        refund_30d_threshold: int = 3,
        approval_ttl_seconds: int = 86400,
        default_review_scope: str = "demo-store",
        fault_hook: Callable[[str], None] | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._hmac_secret = hmac_secret
        self._policy_version = policy_version
        self._auto_approve_max_amount = auto_approve_max_amount
        self._refund_30d_threshold = refund_30d_threshold
        self._approval_ttl_seconds = approval_ttl_seconds
        self._default_review_scope = default_review_scope
        self._fault_hook = fault_hook

    @classmethod
    def from_settings(
        cls,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        *,
        fault_hook: Callable[[str], None] | None = None,
    ) -> AfterSalesSubmissionService:
        return cls(
            session_factory,
            hmac_secret=settings.hmac_signing_secret.get_secret_value(),
            policy_version=settings.after_sales_policy_version,
            auto_approve_max_amount=settings.risk_auto_approve_max_amount,
            refund_30d_threshold=settings.risk_refund_30d_threshold,
            approval_ttl_seconds=settings.approval_ttl_seconds,
            default_review_scope=settings.default_review_scope,
            fault_hook=fault_hook,
        )

    def _emit_fault(self, stage: str) -> None:
        if self._fault_hook is not None:
            self._fault_hook(stage)

    async def _build_committed_replay_result(
        self,
        repo: AfterSalesRepository,
        *,
        user_id: str,
        confirmation: UserConfirmation,
    ) -> AfterSalesSubmissionResult | None:
        action_id = confirmation.action_id
        assessment = await repo.get_assessment_by_action_id(user_id=user_id, action_id=action_id)
        ticket = await repo.get_ticket_by_action_id(user_id=user_id, action_id=action_id)
        approval = await repo.get_approval_by_action_id(action_id=action_id)
        if assessment is None and ticket is None:
            return None

        payload = confirmation.action_payload
        order_id = str(payload.get("order_id", ""))
        order_item_id = str(payload.get("order_item_id", ""))
        ticket_type = (
            ticket.ticket_type if ticket is not None else str(payload.get("ticket_type", ""))
        )
        refund_amount = (
            format_decimal_2dp(Decimal(ticket.refund_amount))
            if ticket is not None
            else str(payload.get("refund_amount", "0.00"))
        )
        decision = assessment.decision if assessment is not None else None
        risk_level = assessment.risk_level if assessment is not None else None
        hit_rules = list(assessment.hit_rules) if assessment is not None else []
        risk_reasons = list(approval.risk_reasons) if approval is not None else []

        if decision == "reject":
            summary = "该售后确认经确认后复核不符合受理条件，未创建售后单（已复用原结果）。"
        elif decision == "require_review" and ticket is not None and approval is not None:
            summary = (
                f"售后单 {ticket.ticket_id} 已提交人工审核（审批单 {approval.approval_id}），"
                "请等待审核员处理。"
            )
        elif ticket is not None:
            summary = (
                f"售后单 {ticket.ticket_id} 已获批准并进入模拟处理队列（状态：{ticket.status}）。"
            )
        else:
            summary = "已复用该售后动作的既有处理结果。"

        return AfterSalesSubmissionResult(
            ok=True,
            error_code=None,
            summary=summary,
            decision=decision,  # type: ignore[arg-type]
            risk_level=risk_level,  # type: ignore[arg-type]
            hit_rules=hit_rules,
            risk_reasons=risk_reasons,
            refund_requests_30d=assessment.refund_requests_30d if assessment is not None else None,
            confirmation_id=confirmation.confirmation_id,
            action_id=action_id,
            ticket_id=ticket.ticket_id if ticket is not None else None,
            ticket_type=ticket_type,
            ticket_status=ticket.status if ticket is not None else None,
            assessment_id=assessment.assessment_id if assessment is not None else None,
            approval_id=approval.approval_id if approval is not None else None,
            approval_status=approval.status if approval is not None else None,
            approval_expires_at=approval.expires_at if approval is not None else None,
            review_scope=approval.review_scope if approval is not None else None,
            order_id=order_id,
            order_item_id=order_item_id,
            refund_amount=refund_amount,
            policy_version=(
                assessment.policy_version
                if assessment is not None
                else str(payload.get("policy_version", self._policy_version))
            ),
            replayed=True,
        )

    def _build_existing_active_result(
        self,
        *,
        active: AfterSalesTicket,
        requested_ticket_type: str,
        confirmation: UserConfirmation,
    ) -> AfterSalesSubmissionResult:
        if active.ticket_type == requested_ticket_type:
            return AfterSalesSubmissionResult(
                ok=True,
                error_code=None,
                summary=(
                    f"该明细已有同类型有效售后单 {active.ticket_id}（状态：{active.status}），"
                    "已直接复用原工单，未重复创建。"
                ),
                confirmation_id=confirmation.confirmation_id,
                action_id=active.action_id,
                ticket_id=active.ticket_id,
                ticket_type=active.ticket_type,
                ticket_status=active.status,
                order_id=active.order_id,
                order_item_id=active.order_item_id,
                refund_amount=format_decimal_2dp(Decimal(active.refund_amount)),
                reused_existing_ticket=True,
                existing_active_ticket_id=active.ticket_id,
                existing_active_ticket_type=active.ticket_type,
                existing_active_ticket_status=active.status,
            )
        return AfterSalesSubmissionResult(
            ok=False,
            error_code="active_ticket_conflict",
            summary=(
                f"该商品明细已有其他类型的有效售后单 {active.ticket_id}"
                f"（类型：{active.ticket_type}，状态：{active.status}），"
                f"不可同时提交 {requested_ticket_type}。"
            ),
            confirmation_id=confirmation.confirmation_id,
            action_id=confirmation.action_id,
            order_id=active.order_id,
            order_item_id=active.order_item_id,
            existing_active_ticket_id=active.ticket_id,
            existing_active_ticket_type=active.ticket_type,
            existing_active_ticket_status=active.status,
        )

    async def submit_confirmed_after_sales(
        self,
        *,
        principal: Principal,
        conversation_id: str,
        confirmation_id: str,
        consumed_client_message_id: str,
        lease: ThreadLease,
        trace_id: str,
        review_scope: str | None = None,
    ) -> AfterSalesSubmissionResult:
        """Execute Tx-1 atomically in ``READ COMMITTED`` after explicit customer confirmation."""
        from ecommerce_customer_agent.guardrails.risk_engine import (
            RiskEvaluationInput,
            evaluate_authoritative_risk,
        )

        resolved_scope = review_scope or self._default_review_scope
        # Unlocked pre-lookup to identify order_id/order_item_id for strict lock ordering
        async with self._session_factory() as pre_session:
            pre_conf = await UserConfirmationRepository(pre_session).get_by_id_for_user(
                user_id=principal.user_id,
                conversation_id=conversation_id,
                confirmation_id=confirmation_id,
            )
            if pre_conf is None:
                return AfterSalesSubmissionResult(
                    ok=False,
                    error_code="confirmation_not_found",
                    summary="未找到对应的本人确认记录，无法提交售后申请。",
                )
            if pre_conf.action_type != AFTER_SALES_ACTION_TYPE:
                return AfterSalesSubmissionResult(
                    ok=False,
                    error_code="unsupported_action_type",
                    summary="该确认记录不属于售后提交操作，已拒绝执行。",
                    confirmation_id=pre_conf.confirmation_id,
                    action_id=pre_conf.action_id,
                )
            pre_order_id = str(pre_conf.action_payload.get("order_id", ""))
            pre_item_id = str(pre_conf.action_payload.get("order_item_id", ""))
            pre_ticket_type = str(pre_conf.action_payload.get("ticket_type", ""))

        try:
            async with self._session_factory() as session, session.begin():
                await session.execute(text("SET TRANSACTION ISOLATION LEVEL READ COMMITTED"))
                # Strict lock order: Lease -> Conv -> User -> Order -> Item -> Confirmation
                await assert_lease_held_in_tx(session, lease)

                repo = AfterSalesRepository(session)
                conf_repo = UserConfirmationRepository(session)

                conv = await repo.lock_conversation_for_user(
                    user_id=principal.user_id,
                    conversation_id=conversation_id,
                )
                if conv is None or conv.thread_id != lease.thread_id:
                    raise ConversationNotFoundError(conversation_id)

                user = await repo.lock_user(user_id=principal.user_id)
                if user is None:
                    return AfterSalesSubmissionResult(
                        ok=False,
                        error_code="user_not_found",
                        summary="未找到对应的顾客账号，无法提交售后申请。",
                    )

                order = await repo.lock_order_for_user(
                    user_id=principal.user_id,
                    order_id=pre_order_id,
                )
                item = (
                    await repo.lock_order_item(
                        order_id=pre_order_id,
                        order_item_id=pre_item_id,
                    )
                    if order is not None
                    else None
                )
                conf = await conf_repo.get_by_id_for_user(
                    user_id=principal.user_id,
                    conversation_id=conversation_id,
                    confirmation_id=confirmation_id,
                    for_update=True,
                )
                if conf is None:
                    return AfterSalesSubmissionResult(
                        ok=False,
                        error_code="confirmation_not_found",
                        summary="未找到对应的本人确认记录，无法提交售后申请。",
                    )

                # 1. Idempotent replay check by (user, conversation, action_id, consumed_turn)
                if conf.status == "confirmed":
                    if conf.consumed_client_message_id == consumed_client_message_id:
                        replayed = await self._build_committed_replay_result(
                            repo,
                            user_id=principal.user_id,
                            confirmation=conf,
                        )
                        if replayed is not None:
                            return replayed
                    return AfterSalesSubmissionResult(
                        ok=False,
                        error_code="confirmation_already_consumed",
                        summary="该确认记录已在其他轮次消费，不可重复使用。",
                        confirmation_id=conf.confirmation_id,
                        action_id=conf.action_id,
                    )

                # Also check if action_id already committed via another recovery path
                existing_replay = await self._build_committed_replay_result(
                    repo,
                    user_id=principal.user_id,
                    confirmation=conf,
                )
                if existing_replay is not None:
                    return existing_replay

                # 2. Verify confirmation action_type and HMAC integrity
                if not verify_after_sales_confirmation_hmac(
                    conf,
                    hmac_secret=self._hmac_secret,
                ):
                    conf.status = "invalidated"
                    await append_fenced_audit_log(
                        session,
                        lease=lease,
                        actor_type="user",
                        actor_id=principal.user_id,
                        action="after_sales_confirmation_hmac_invalid",
                        resource_type="user_confirmation",
                        resource_id=conf.confirmation_id,
                        trace_id=trace_id,
                        detail={"action_id": conf.action_id},
                    )
                    return AfterSalesSubmissionResult(
                        ok=False,
                        error_code="confirmation_hmac_invalid",
                        summary="确认快照完整性校验失败，原确认已失效，请重新发起申请。",
                        confirmation_id=conf.confirmation_id,
                        action_id=conf.action_id,
                    )

                now_utc = await repo.get_db_now()

                # 3. Check confirmation status and DB-clock expiration
                if conf.status != "pending":
                    return AfterSalesSubmissionResult(
                        ok=False,
                        error_code=f"confirmation_{conf.status}",
                        summary=f"确认记录当前状态为 {conf.status}，请重新准备确认后再提交。",
                        confirmation_id=conf.confirmation_id,
                        action_id=conf.action_id,
                    )

                if conf.expires_at <= now_utc:
                    conf.status = "expired"
                    await append_fenced_audit_log(
                        session,
                        lease=lease,
                        actor_type="user",
                        actor_id=principal.user_id,
                        action="after_sales_confirmation_expired",
                        resource_type="user_confirmation",
                        resource_id=conf.confirmation_id,
                        trace_id=trace_id,
                        detail={"action_id": conf.action_id},
                    )
                    return AfterSalesSubmissionResult(
                        ok=False,
                        error_code="confirmation_expired",
                        summary="确认已超过 10 分钟有效期，请重新核对并确认后再提交。",
                        confirmation_id=conf.confirmation_id,
                        action_id=conf.action_id,
                    )

                if order is None or item is None:
                    return AfterSalesSubmissionResult(
                        ok=False,
                        error_code="order_not_found",
                        summary="未找到对应的本人订单或商品明细，无法提交售后申请。",
                        confirmation_id=conf.confirmation_id,
                        action_id=conf.action_id,
                    )

                payload = conf.action_payload
                ticket_type: AfterSalesTicketType = payload["ticket_type"]
                reason_code: AfterSalesReasonCode = payload["reason_code"]
                masked_reason = mask_text(str(payload["reason"]))
                stored_refund_str = str(payload["refund_amount"])
                stored_policy_ver = str(payload["policy_version"])

                # 4. Cross-action active ticket reuse/conflict (never create 2nd ticket)
                existing_tickets_orm = await repo.list_tickets_for_item(
                    user_id=principal.user_id,
                    order_item_id=item.order_item_id,
                )
                for t_row in existing_tickets_orm:
                    if (
                        t_row.status in _ACTIVE_TICKET_STATUS_SET
                        and t_row.action_id != conf.action_id
                    ):
                        return self._build_existing_active_result(
                            active=t_row,
                            requested_ticket_type=ticket_type,
                            confirmation=conf,
                        )

                # 5. Re-evaluate fresh eligibility & check amount/policy drift (SPEC §5.3)
                existing_snapshots = [ExistingItemTicket.from_orm(r) for r in existing_tickets_orm]
                eligibility = evaluate_item_after_sales_eligibility(
                    order_id=order.order_id,
                    order_status=order.status,
                    delivered_at=order.delivered_at,
                    order_item_id=item.order_item_id,
                    quantity=item.quantity,
                    unit_price=Decimal(item.unit_price),
                    is_activated=item.is_activated,
                    is_opened=item.is_opened,
                    ticket_type=ticket_type,
                    reason_code=reason_code,
                    existing_tickets=existing_snapshots,
                    policy_version=self._policy_version,
                    now=now_utc,
                )

                fresh_refund_str = format_decimal_2dp(eligibility.eligible_refund_amount)
                if eligibility.eligible and (
                    stored_policy_ver != self._policy_version
                    or stored_refund_str != fresh_refund_str
                ):
                    conf.status = "invalidated"
                    await append_fenced_audit_log(
                        session,
                        lease=lease,
                        actor_type="user",
                        actor_id=principal.user_id,
                        action="after_sales_confirmation_invalidated_drift",
                        resource_type="user_confirmation",
                        resource_id=conf.confirmation_id,
                        trace_id=trace_id,
                        detail={
                            "action_id": conf.action_id,
                            "old_refund_amount": stored_refund_str,
                            "new_refund_amount": fresh_refund_str,
                            "old_policy_version": stored_policy_ver,
                            "new_policy_version": self._policy_version,
                        },
                    )
                    return AfterSalesSubmissionResult(
                        ok=False,
                        error_code="reconfirmation_required",
                        summary=(
                            "确认后检测到可退金额或政策版本已变更，原确认已失效，"
                            f"最新预估金额为 ¥{fresh_refund_str}"
                            f"（版本 {self._policy_version}），请重新确认。"
                        ),
                        confirmation_id=conf.confirmation_id,
                        action_id=conf.action_id,
                        order_id=order.order_id,
                        order_item_id=item.order_item_id,
                        refund_amount=fresh_refund_str,
                        policy_version=self._policy_version,
                        reconfirmation_required=True,
                    )

                # 6. Conditional claim of pending confirmation (must affect exactly 1 row)
                claim_res = await session.execute(
                    text(
                        """
                        UPDATE user_confirmations
                        SET status = 'confirmed',
                            confirmed_at = clock_timestamp(),
                            consumed_client_message_id = :consumed_cmsg
                        WHERE confirmation_id = :cid
                          AND user_id = :uid
                          AND conversation_id = :conv_id
                          AND action_type = :action_type
                          AND status = 'pending'
                          AND expires_at > clock_timestamp()
                        """
                    ),
                    {
                        "consumed_cmsg": consumed_client_message_id,
                        "cid": conf.confirmation_id,
                        "uid": principal.user_id,
                        "conv_id": conversation_id,
                        "action_type": AFTER_SALES_ACTION_TYPE,
                    },
                )
                if int(cast(CursorResult[Any], claim_res).rowcount or 0) != 1:
                    return AfterSalesSubmissionResult(
                        ok=False,
                        error_code="confirmation_claim_failed",
                        summary="确认记录已过期或已被处理，请重新发起确认。",
                        confirmation_id=conf.confirmation_id,
                        action_id=conf.action_id,
                    )
                self._emit_fault("after_claim_confirmation")

                # 7. Fresh DB clock + 720h R4 count (only for eligible refund types)
                refund_requests_30d: int | None = None
                if eligibility.eligible and ticket_type in _REFUND_TICKET_TYPES:
                    r4_now = await repo.get_db_now()
                    prior_count = await repo.count_prior_refund_requests_720h(
                        user_id=principal.user_id,
                        now_utc=r4_now,
                        exclude_action_id=conf.action_id,
                    )
                    refund_requests_30d = prior_count + 1

                # 8. Pure Python authoritative RiskEngine evaluation
                risk = evaluate_authoritative_risk(
                    RiskEvaluationInput(
                        eligibility=eligibility,
                        is_activated=item.is_activated,
                        refund_requests_30d=refund_requests_30d,
                        auto_approve_max_amount=self._auto_approve_max_amount,
                        refund_30d_threshold=self._refund_30d_threshold,
                    )
                )

                # 9. Persist outcome atomically in FK order
                assessment_id = f"asm_{uuid.uuid4().hex[:16]}"

                if risk.decision == "reject":
                    session.add(
                        RiskAssessment(
                            assessment_id=assessment_id,
                            ticket_id=None,
                            user_id=principal.user_id,
                            order_item_id=item.order_item_id,
                            action_id=conf.action_id,
                            stage="authoritative",
                            policy_version=risk.policy_version,
                            hit_rules=[],
                            refund_requests_30d=None,
                            risk_level=None,
                            decision="reject",
                        )
                    )
                    await session.flush()
                    self._emit_fault("after_insert_assessment")
                    await append_fenced_audit_log(
                        session,
                        lease=lease,
                        actor_type="user",
                        actor_id=principal.user_id,
                        action="after_sales_rejected_post_confirmation",
                        resource_type="risk_assessment",
                        resource_id=assessment_id,
                        trace_id=trace_id,
                        detail={
                            "action_id": conf.action_id,
                            "order_id": order.order_id,
                            "order_item_id": item.order_item_id,
                            "rejection_code": eligibility.rejection_code,
                        },
                    )
                    self._emit_fault("after_append_audit")
                    return AfterSalesSubmissionResult(
                        ok=True,
                        error_code=eligibility.rejection_code,
                        summary=eligibility.summary,
                        decision="reject",
                        risk_level=None,
                        hit_rules=[],
                        risk_reasons=[],
                        refund_requests_30d=None,
                        confirmation_id=conf.confirmation_id,
                        action_id=conf.action_id,
                        assessment_id=assessment_id,
                        order_id=order.order_id,
                        order_item_id=item.order_item_id,
                        ticket_type=ticket_type,
                        refund_amount="0.00",
                        policy_version=risk.policy_version,
                    )

                # Accepted: insert ticket FIRST, then assessment
                ticket_id = f"tkt_{uuid.uuid4().hex[:16]}"
                target_ticket_status = (
                    "processing" if risk.decision == "auto_approve" else "pending_review"
                )
                session.add(
                    AfterSalesTicket(
                        ticket_id=ticket_id,
                        order_id=order.order_id,
                        order_item_id=item.order_item_id,
                        user_id=principal.user_id,
                        action_id=conf.action_id,
                        ticket_type=ticket_type,
                        status=target_ticket_status,
                        refund_amount=eligibility.eligible_refund_amount,
                        reason=masked_reason,
                        reason_code=reason_code,
                        outcome_reason=None,
                        idempotency_key=f"as:{conf.action_id}",
                    )
                )
                await session.flush()
                self._emit_fault("after_insert_ticket")

                session.add(
                    RiskAssessment(
                        assessment_id=assessment_id,
                        ticket_id=ticket_id,
                        user_id=principal.user_id,
                        order_item_id=item.order_item_id,
                        action_id=conf.action_id,
                        stage="authoritative",
                        policy_version=risk.policy_version,
                        hit_rules=list(risk.hit_rules),
                        refund_requests_30d=risk.refund_requests_30d,
                        risk_level=risk.risk_level,
                        decision=risk.decision,
                    )
                )
                await session.flush()
                self._emit_fault("after_insert_assessment")

                if risk.decision == "auto_approve":
                    await append_fenced_audit_log(
                        session,
                        lease=lease,
                        actor_type="user",
                        actor_id=principal.user_id,
                        action="after_sales_auto_approved_processing",
                        resource_type="after_sales_ticket",
                        resource_id=ticket_id,
                        trace_id=trace_id,
                        detail={
                            "action_id": conf.action_id,
                            "assessment_id": assessment_id,
                            "ticket_type": ticket_type,
                            "refund_amount": fresh_refund_str,
                            "refund_requests_30d": risk.refund_requests_30d,
                            "status": "processing",
                        },
                    )
                    self._emit_fault("after_append_audit")
                    return AfterSalesSubmissionResult(
                        ok=True,
                        error_code=None,
                        summary=(
                            f"售后单 {ticket_id} 已自动受理并进入模拟处理队列"
                            f"（状态：processing），受理金额 ¥{fresh_refund_str}"
                            "（注：模拟处理状态不代表真实资金已到账）。"
                        ),
                        decision="auto_approve",
                        risk_level="low",
                        hit_rules=[],
                        risk_reasons=[],
                        refund_requests_30d=risk.refund_requests_30d,
                        confirmation_id=conf.confirmation_id,
                        action_id=conf.action_id,
                        ticket_id=ticket_id,
                        ticket_type=ticket_type,
                        ticket_status="processing",
                        assessment_id=assessment_id,
                        order_id=order.order_id,
                        order_item_id=item.order_item_id,
                        refund_amount=fresh_refund_str,
                        policy_version=risk.policy_version,
                    )

                # High risk: create approval_requests + set conversation gate + audit
                approval_id = f"apr_{uuid.uuid4().hex[:16]}"
                approval_expires_at = now_utc + timedelta(seconds=self._approval_ttl_seconds)
                approval_snapshot = {
                    "order_id": order.order_id,
                    "order_item_id": item.order_item_id,
                    "product_model": item.product_model_snapshot,
                    "product_name": item.product_name_snapshot,
                    "ticket_type": ticket_type,
                    "reason_code": reason_code,
                    "reason": masked_reason,
                    "refund_amount": fresh_refund_str,
                    "policy_version": risk.policy_version,
                }
                session.add(
                    ApprovalRequest(
                        approval_id=approval_id,
                        ticket_id=ticket_id,
                        assessment_id=assessment_id,
                        conversation_id=conversation_id,
                        thread_id=conv.thread_id,
                        action_id=conf.action_id,
                        pending_actor="reviewer",
                        review_scope=resolved_scope,
                        origin_client_message_id=consumed_client_message_id,
                        action_payload=approval_snapshot,
                        payload_hash=conf.payload_hash,
                        policy_version=risk.policy_version,
                        risk_reasons=list(risk.hit_rules),
                        status="pending",
                        resume_status="not_started",
                        resume_attempts=0,
                        expires_at=approval_expires_at,
                    )
                )
                await session.flush()
                self._emit_fault("after_insert_approval")

                conv.status = "awaiting_approval"
                conv.active_pending_approval_id = approval_id
                conv.updated_at = now_utc
                await session.flush()
                self._emit_fault("after_set_conversation_gate")

                await append_fenced_audit_log(
                    session,
                    lease=lease,
                    actor_type="user",
                    actor_id=principal.user_id,
                    action="after_sales_submitted_pending_review",
                    resource_type="approval_request",
                    resource_id=approval_id,
                    trace_id=trace_id,
                    detail={
                        "action_id": conf.action_id,
                        "ticket_id": ticket_id,
                        "assessment_id": assessment_id,
                        "review_scope": resolved_scope,
                        "hit_rules": list(risk.hit_rules),
                        "refund_amount": fresh_refund_str,
                        "refund_requests_30d": risk.refund_requests_30d,
                    },
                )
                self._emit_fault("after_append_audit")
                return AfterSalesSubmissionResult(
                    ok=True,
                    error_code=None,
                    summary=(
                        f"售后单 {ticket_id} 已提交人工审核（审批单 {approval_id}），"
                        "审核完成后系统将自动推进处理。"
                    ),
                    decision="require_review",
                    risk_level="high",
                    hit_rules=list(risk.hit_rules),
                    risk_reasons=list(risk.risk_reasons),
                    refund_requests_30d=risk.refund_requests_30d,
                    confirmation_id=conf.confirmation_id,
                    action_id=conf.action_id,
                    ticket_id=ticket_id,
                    ticket_type=ticket_type,
                    ticket_status="pending_review",
                    assessment_id=assessment_id,
                    approval_id=approval_id,
                    approval_status="pending",
                    approval_expires_at=approval_expires_at,
                    review_scope=resolved_scope,
                    order_id=order.order_id,
                    order_item_id=item.order_item_id,
                    refund_amount=fresh_refund_str,
                    policy_version=risk.policy_version,
                )
        except IntegrityError:
            # Unique conflict already rolled back; re-read owner-scoped state cleanly
            async with self._session_factory() as read_session:
                repo = AfterSalesRepository(read_session)
                conf_repo = UserConfirmationRepository(read_session)
                conf_row = await conf_repo.get_by_id_for_user(
                    user_id=principal.user_id,
                    conversation_id=conversation_id,
                    confirmation_id=confirmation_id,
                )
                if conf_row is not None:
                    replayed = await self._build_committed_replay_result(
                        repo,
                        user_id=principal.user_id,
                        confirmation=conf_row,
                    )
                    if replayed is not None:
                        return replayed
                    active = await repo.get_active_ticket_for_item(
                        user_id=principal.user_id,
                        order_item_id=pre_item_id,
                    )
                    if active is not None:
                        return self._build_existing_active_result(
                            active=active,
                            requested_ticket_type=pre_ticket_type,
                            confirmation=conf_row,
                        )
            raise


class AfterSalesSettlementService:
    """Explicit test/demo-only simulated settlement service (SPEC §5.2).

    Chat/LLM tools MUST NEVER have access to this service.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def settle_processing_ticket(
        self,
        *,
        ticket_id: str,
        target_status: Literal["completed", "failed"],
        outcome_reason: str,
        actor_id: str = "demo-settlement-cli",
        trace_id: str | None = None,
    ) -> SimulatedSettlementResult:
        """Conditionally transition a ``processing`` ticket to ``completed`` or ``failed``."""
        masked_reason = mask_text(outcome_reason.strip()) or f"simulated_{target_status}"
        resolved_trace = trace_id or f"tr_settle_{uuid.uuid4().hex[:12]}"

        async with self._session_factory() as session, session.begin():
            repo = AfterSalesRepository(session)
            updated = await repo.conditional_settle_processing_ticket(
                ticket_id=ticket_id,
                target_status=target_status,
                outcome_reason=masked_reason,
            )
            if updated == 1:
                session.add(
                    AuditLog(
                        audit_id=f"aud_{uuid.uuid4().hex[:16]}",
                        actor_type="system",
                        actor_id=actor_id,
                        action=f"after_sales_simulated_{target_status}",
                        resource_type="after_sales_ticket",
                        resource_id=ticket_id,
                        trace_id=resolved_trace,
                        detail={
                            "ticket_id": ticket_id,
                            "target_status": target_status,
                            "outcome_reason": masked_reason,
                        },
                    )
                )
                return SimulatedSettlementResult(
                    ok=True,
                    error_code=None,
                    summary=f"售后单 {ticket_id} 模拟处理已更新为 {target_status}。",
                    ticket_id=ticket_id,
                    status=target_status,
                    outcome_reason=masked_reason,
                    replayed=False,
                )

            existing = await repo.get_ticket_by_id(ticket_id=ticket_id)
            if existing is None:
                return SimulatedSettlementResult(
                    ok=False,
                    error_code="ticket_not_found",
                    summary=f"未找到售后单 {ticket_id}。",
                    ticket_id=ticket_id,
                )
            if existing.status == target_status:
                return SimulatedSettlementResult(
                    ok=True,
                    error_code=None,
                    summary=f"售后单 {ticket_id} 已处于 {target_status} 状态（幂等重放）。",
                    ticket_id=ticket_id,
                    status=existing.status,
                    outcome_reason=existing.outcome_reason,
                    replayed=True,
                )
            return SimulatedSettlementResult(
                ok=False,
                error_code="invalid_ticket_status",
                summary=(
                    f"售后单 {ticket_id} 当前状态为 {existing.status}，"
                    "仅 processing 状态支持模拟结算更新。"
                ),
                ticket_id=ticket_id,
                status=existing.status,
                outcome_reason=existing.outcome_reason,
            )
