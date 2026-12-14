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
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.after_sales import (
    ACTIVE_AFTER_SALES_STATUSES,
    AfterSalesTicket,
)
from ecommerce_customer_agent.db.models.confirmation import UserConfirmation
from ecommerce_customer_agent.db.models.order import Order, OrderItem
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
