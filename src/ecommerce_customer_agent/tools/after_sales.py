"""Strongly isolated after-sales preview, policy search, and confirmation tools.

Covers SPEC §3.3, §4, §5.3, §6.1, and M3_PLAN PR-02.
Cancellation tools (``prepare_after_sales_cancel_confirmation``,
``execute_after_sales_cancel``) are deferred to PR-07.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.observability.masking import mask_text, mask_value
from ecommerce_customer_agent.rag.retriever import HybridKnowledgeRetriever
from ecommerce_customer_agent.services.address_change import (
    ConfirmationIdempotencyConflictError,
    ConversationNotFoundError,
)
from ecommerce_customer_agent.services.after_sales import (
    AfterSalesPreparationService,
    AfterSalesReasonCode,
    AfterSalesTicketType,
)
from ecommerce_customer_agent.services.thread_lease import LeaseLostError, ThreadLease
from ecommerce_customer_agent.tools.knowledge import search_knowledge_base
from ecommerce_customer_agent.tools.schemas import ToolResult

logger = get_logger(__name__)

PR02_AFTER_SALES_TOOL_NAMES: tuple[str, ...] = (
    "get_order_detail",
    "check_item_after_sales_eligibility",
    "search_policy_docs",
    "prepare_after_sales_confirmation",
)

_FORBIDDEN_IDENTITY_KEYS: frozenset[str] = frozenset(
    {
        "user_id",
        "role",
        "scope",
        "principal",
        "thread_id",
        "conversation_id",
        "source_client_message_id",
        "lease_token",
        "actor_id",
        "actor_type",
    }
)

_FORBIDDEN_RESTRICTED_KEYS: frozenset[str] = frozenset(
    {
        "action_id",
        "confirmation_id",
        "payload_hash",
        "refund_amount",
        "amount",
        "policy_version",
        "decision",
        "risk_level",
        "approved",
        "approval_id",
        "ticket_id",
        "now",
        "as_of",
    }
)


class CheckItemEligibilityInput(BaseModel):
    """Strict model-facing input schema for ``check_item_after_sales_eligibility``."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        min_length=1,
        max_length=64,
        description="Target order identifier owned by the authenticated customer.",
    )
    order_item_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Specific order line item identifier; omit only if order has a single item.",
    )
    ticket_type: AfterSalesTicketType = Field(
        description="Requested after-sales type: refund, return_refund, exchange, or warranty.",
    )
    reason_code: AfterSalesReasonCode = Field(
        default="normal",
        description="Reason category explicitly indicated by customer: normal, quality, exception.",
    )

    @field_validator("order_id", "order_item_id")
    @classmethod
    def _strip_ids(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("identifier must not be blank")
        return stripped


class PrepareAfterSalesConfirmationInput(BaseModel):
    """Strict model-facing input schema for ``prepare_after_sales_confirmation``."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        min_length=1,
        max_length=64,
        description="Target order identifier owned by the authenticated customer.",
    )
    order_item_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Specific order line item identifier; required when order has multiple items.",
    )
    ticket_type: AfterSalesTicketType = Field(
        description="Requested after-sales type: refund, return_refund, exchange, or warranty.",
    )
    reason_code: AfterSalesReasonCode = Field(
        description="Reason category explicitly indicated by customer: normal, quality, exception.",
    )
    reason: str = Field(
        min_length=1,
        max_length=500,
        description=(
            "Customer-described reason for the after-sales request (sanitized before save)."
        ),
    )

    @field_validator("order_id", "order_item_id", "reason")
    @classmethod
    def _strip_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("field must not be blank")
        return stripped


def _precheck_after_sales_tool_call(
    *,
    tool_name: str,
    raw_arguments: Any,
    principal: Principal,
) -> ToolResult | None:
    """Enforce role, forged-identity, and forged-restricted-field rejection before execution."""
    if principal.role != "customer":
        logger.warning(
            "after_sales_tool_rejected_role",
            tool_name=tool_name,
            actor_id=principal.user_id,
            actor_role=principal.role,
        )
        return ToolResult(
            ok=False,
            error_code="forbidden_role",
            summary="当前身份无权调用顾客售后工具。",
            data=None,
        )

    if not isinstance(raw_arguments, dict):
        return ToolResult(
            ok=False,
            error_code="invalid_arguments",
            summary="售后工具入参格式无效，请提供合法的参数对象。",
            data=None,
        )

    forged_identity = _FORBIDDEN_IDENTITY_KEYS.intersection(raw_arguments.keys())
    if forged_identity:
        logger.warning(
            "after_sales_tool_rejected_forged_identity",
            tool_name=tool_name,
            actor_id=principal.user_id,
            forged_fields=sorted(forged_identity),
        )
        return ToolResult(
            ok=False,
            error_code="forged_identity_argument",
            summary="工具入参包含禁止的身份或会话控制字段，已拒绝执行。",
            data=None,
        )

    forged_restricted = _FORBIDDEN_RESTRICTED_KEYS.intersection(raw_arguments.keys())
    if forged_restricted:
        logger.warning(
            "after_sales_tool_rejected_restricted_args",
            tool_name=tool_name,
            actor_id=principal.user_id,
            forbidden_fields=sorted(forged_restricted),
        )
        return ToolResult(
            ok=False,
            error_code="forbidden_restricted_argument",
            summary="金额、政策版本、审批结论与确认标识由服务端权威计算，禁止通过模型入参传递。",
            data=None,
        )

    return None


async def check_item_after_sales_eligibility(
    raw_arguments: dict[str, Any],
    *,
    principal: Principal,
    service: AfterSalesPreparationService,
) -> ToolResult:
    """Preview item-level after-sales eligibility and remaining refundable amount.

    Read-only preliminary check (SPEC §6.1). Does NOT create tickets, risk
    assessments, confirmations, or approval requests.

    Args:
        raw_arguments: LLM-emitted arguments (``order_id``, optional ``order_item_id``,
            ``ticket_type``, and ``reason_code``).
        principal: Server-verified customer identity injected from trusted context.
        service: ``AfterSalesPreparationService`` bound to PostgreSQL.

    Returns:
        Structured ``ToolResult`` with sanitized eligibility preview or safe error.
    """
    rejected = _precheck_after_sales_tool_call(
        tool_name="check_item_after_sales_eligibility",
        raw_arguments=raw_arguments,
        principal=principal,
    )
    if rejected is not None:
        return rejected

    try:
        parsed = CheckItemEligibilityInput.model_validate(raw_arguments)
    except ValidationError:
        return ToolResult(
            ok=False,
            error_code="invalid_arguments",
            summary="售后资格预检参数格式无效，请检查订单号、申请类型与原因分类。",
            data=None,
        )

    try:
        preview = await service.check_item_eligibility(
            principal=principal,
            order_id=parsed.order_id,
            order_item_id=parsed.order_item_id,
            ticket_type=parsed.ticket_type,
            reason_code=parsed.reason_code,
        )
    except Exception as exc:
        logger.exception(
            "tool_check_item_after_sales_eligibility_unexpected_error",
            actor_id=principal.user_id,
            order_id=mask_text(parsed.order_id),
            error_type=type(exc).__name__,
        )
        return ToolResult(
            ok=False,
            error_code="service_unavailable",
            summary="售后资格预检服务暂时不可用，请稍后重试。",
            data=None,
        )

    if not preview.ok:
        err_data = (
            mask_value(
                {
                    "order_id": preview.order_id,
                    "order_status": preview.order_status,
                    "candidate_items": [c.model_dump() for c in preview.candidate_items],
                }
            )
            if preview.order_id or preview.candidate_items
            else None
        )
        return ToolResult(
            ok=False,
            error_code=preview.error_code,
            summary=mask_text(preview.summary),
            data=err_data,
        )

    data = mask_value(
        {
            "stage": "preliminary",
            "eligible": preview.eligible,
            "rejection_code": preview.error_code,
            "order_id": preview.order_id,
            "order_item_id": preview.order_item_id,
            "order_status": preview.order_status,
            "ticket_type": preview.ticket_type,
            "reason_code": preview.reason_code,
            "policy_version": preview.policy_version,
            "line_paid_amount": preview.line_paid_amount,
            "remaining_refundable_amount": preview.remaining_refundable_amount,
            "estimated_refund_amount": preview.estimated_refund_amount,
            "days_since_delivery": preview.days_since_delivery,
            "anniversary_date": preview.anniversary_date,
            "is_exception_appeal": preview.is_exception_appeal,
            "existing_active_ticket_id": preview.existing_active_ticket_id,
            "existing_active_ticket_type": preview.existing_active_ticket_type,
            "existing_active_ticket_status": preview.existing_active_ticket_status,
        }
    )
    return ToolResult(
        ok=True,
        error_code=preview.error_code,
        summary=mask_text(preview.summary),
        data=data,
    )


async def search_policy_docs(
    raw_arguments: dict[str, Any],
    *,
    principal: Principal,
    retriever: HybridKnowledgeRetriever,
    as_of: int,
    target_model: str | None = None,
) -> ToolResult:
    """Search published after-sales policy documents with server-enforced ``policy_only=True``.

    Policy retrieval explains policy clauses and citations only — it NEVER decides
    item eligibility, refund amounts, or risk outcomes (SPEC §4, §6.1).

    Args:
        raw_arguments: LLM-emitted arguments (``query`` and optional ``product_model``).
        principal: Server-verified customer identity injected from trusted context.
        retriever: Qdrant Native Hybrid + Rerank retriever instance.
        as_of: Server-fixed UTC epoch second for version/validity filtering.
        target_model: Optional server-enforced product model scope.

    Returns:
        Structured ``ToolResult`` with validated policy citations or ``no_evidence``.
    """
    result = await search_knowledge_base(
        raw_arguments,
        principal=principal,
        retriever=retriever,
        as_of=as_of,
        target_model=target_model,
        doc_type="policy",
        policy_only=True,
    )
    if result.data is not None and isinstance(result.data, dict):
        enriched = {
            **result.data,
            "policy_only": True,
            "authority_note": "政策检索仅用于解释条款与引用依据，不决定具体订单资格或退款金额。",
        }
        return ToolResult(
            ok=result.ok,
            error_code=result.error_code,
            summary=result.summary,
            data=enriched,
        )
    return result


async def prepare_after_sales_confirmation(
    raw_arguments: dict[str, Any],
    *,
    principal: Principal,
    conversation_id: str,
    source_client_message_id: str,
    lease: ThreadLease,
    trace_id: str,
    service: AfterSalesPreparationService,
) -> ToolResult:
    """Prepare a customer two-step confirmation snapshot for an after-sales submission.

    Persists ONLY a signed ``user_confirmations`` row (default 10 minutes TTL) and
    fenced audit log. Creates ZERO tickets, risk assessments, or approval requests.

    Args:
        raw_arguments: LLM-emitted arguments (``order_id``, optional ``order_item_id``,
            ``ticket_type``, ``reason_code``, ``reason``).
        principal: Server-verified customer identity injected from trusted context.
        conversation_id: Server-resolved conversation ID owned by ``principal``.
        source_client_message_id: Stable client message ID for this turn.
        lease: Active ``ThreadLease`` acquired for this conversation's thread.
        trace_id: Request trace ID for masked audit logging.
        service: ``AfterSalesPreparationService`` bound to PostgreSQL.

    Returns:
        Structured ``ToolResult`` containing confirmation metadata or safe error.
    """
    rejected = _precheck_after_sales_tool_call(
        tool_name="prepare_after_sales_confirmation",
        raw_arguments=raw_arguments,
        principal=principal,
    )
    if rejected is not None:
        return rejected

    try:
        parsed = PrepareAfterSalesConfirmationInput.model_validate(raw_arguments)
    except ValidationError:
        return ToolResult(
            ok=False,
            error_code="invalid_arguments",
            summary="售后确认准备参数格式无效，请提供明确的订单号、申请类型、原因分类和具体原因。",
            data=None,
        )

    try:
        prep = await service.prepare_confirmation(
            principal=principal,
            conversation_id=conversation_id,
            source_client_message_id=source_client_message_id,
            lease=lease,
            order_id=parsed.order_id,
            order_item_id=parsed.order_item_id,
            ticket_type=parsed.ticket_type,
            reason_code=parsed.reason_code,
            reason=parsed.reason,
            trace_id=trace_id,
        )
    except ConfirmationIdempotencyConflictError:
        return ToolResult(
            ok=False,
            error_code="idempotency_conflict",
            summary="当前轮次请求键与已准备的确认参数或类型冲突，请发起新轮次重新提交。",
            data=None,
        )
    except ConversationNotFoundError:
        return ToolResult(
            ok=False,
            error_code="conversation_not_found",
            summary="未找到对应的本人会话，无法准备售后确认记录。",
            data=None,
        )
    except LeaseLostError:
        return ToolResult(
            ok=False,
            error_code="lease_lost",
            summary="当前会话执行权已失效，请稍后重试。",
            data=None,
        )
    except Exception as exc:
        logger.exception(
            "tool_prepare_after_sales_confirmation_unexpected_error",
            actor_id=principal.user_id,
            order_id=mask_text(parsed.order_id),
            error_type=type(exc).__name__,
        )
        return ToolResult(
            ok=False,
            error_code="service_unavailable",
            summary="售后确认准备服务暂时不可用，请稍后重试。",
            data=None,
        )

    if not prep.ok:
        err_data = (
            mask_value(
                {
                    "order_id": prep.order_id,
                    "order_item_id": prep.order_item_id,
                    "candidate_items": [c.model_dump() for c in prep.candidate_items],
                }
            )
            if prep.order_id or prep.candidate_items
            else None
        )
        return ToolResult(
            ok=False,
            error_code=prep.error_code,
            summary=mask_text(prep.summary),
            data=err_data,
        )

    data = mask_value(
        {
            "confirmation_id": prep.confirmation_id,
            "action_id": prep.action_id,
            "action_type": prep.action_type,
            "order_id": prep.order_id,
            "order_item_id": prep.order_item_id,
            "ticket_type": prep.ticket_type,
            "reason_code": prep.reason_code,
            "reason_masked": prep.reason_masked,
            "refund_amount": prep.refund_amount,
            "policy_version": prep.policy_version,
            "status": prep.status,
            "expires_at": prep.expires_at.isoformat() if prep.expires_at else None,
            "replayed": prep.replayed,
            "invalidated_confirmation_ids": prep.invalidated_confirmation_ids,
        }
    )
    return ToolResult(
        ok=True,
        error_code=None,
        summary=mask_text(prep.summary),
        data=data,
    )
