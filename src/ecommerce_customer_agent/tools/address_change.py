"""Owner-scoped address-change preparation and execution tools (SPEC §3.3, §5.3, §8.1)."""

from __future__ import annotations

import sys
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ecommerce_customer_agent.auth.crypto import AddressCipherError
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.observability.masking import (
    format_masked_exception,
    mask_text,
    mask_value,
)
from ecommerce_customer_agent.services.address_change import (
    AddressChangeExecutionService,
    AddressChangePreparationService,
    AddressIntakeResult,
    ConfirmationIdempotencyConflictError,
    ConversationNotFoundError,
    UnsupportedConfirmationActionError,
)
from ecommerce_customer_agent.services.thread_lease import LeaseLostError, ThreadLease
from ecommerce_customer_agent.tools.schemas import ToolResult

logger = get_logger(__name__)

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
    }
)

_FORBIDDEN_RESTRICTED_KEYS: frozenset[str] = frozenset(
    {
        "address",
        "new_address",
        "shipping_address",
        "full_address",
        "detail",
        "phone",
        "mobile",
        "recipient_phone",
        "recipient_name",
        "action_id",
        "confirmation_id",
        "payload_hash",
        "ciphertext",
        "new_address_ciphertext",
    }
)


class PrepareAddressChangeConfirmationInput(BaseModel):
    """Strict model-facing input schema for ``prepare_address_change_confirmation``.

    Only ``order_id`` is accepted from the LLM. Identity, session, lease, and
    restricted address fields are injected exclusively by trusted server-side
    request context and are strictly forbidden in LLM arguments.
    """

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        min_length=1,
        max_length=64,
        description="Explicit target order identifier owned by the authenticated customer.",
    )


async def prepare_address_change_confirmation(
    raw_arguments: dict[str, Any],
    *,
    principal: Principal,
    conversation_id: str,
    source_client_message_id: str,
    lease: ThreadLease,
    intake: AddressIntakeResult,
    trace_id: str,
    service: AddressChangePreparationService,
    action_type: str = "address_change",
) -> ToolResult:
    """Prepare a customer confirmation record for modifying an unshipped order's address.

    Validates customer role and rejects any forged identity/session or restricted
    address parameters before invoking the business service (zero execution on
    rejection). Returns ONLY confirmation/action IDs, expiration, and masked
    summaries — never raw address plaintext or ciphertext.

    Args:
        raw_arguments: Tool arguments emitted by the LLM (must contain only ``order_id``).
        principal: Server-verified customer identity injected from trusted context.
        conversation_id: Server-resolved conversation ID owned by ``principal``.
        source_client_message_id: Stable client message ID for this turn.
        lease: Active ``ThreadLease`` acquired for this conversation's thread.
        intake: In-request ``AddressIntakeResult`` produced by local address parsing.
        trace_id: Request trace ID for masked audit logging.
        service: ``AddressChangePreparationService`` bound to PostgreSQL & cipher.
        action_type: Confirmation action type (only ``"address_change"`` is enabled in M2).

    Returns:
        Structured ``ToolResult`` containing sanitized confirmation metadata or safe error.
    """
    if principal.role != "customer":
        logger.warning(
            "tool_prepare_address_change_confirmation_rejected_role",
            actor_id=principal.user_id,
            actor_role=principal.role,
        )
        return ToolResult(
            ok=False,
            error_code="forbidden_role",
            summary="当前身份无权准备顾客收货地址修改确认。",
            data=None,
        )

    forged_identity = _FORBIDDEN_IDENTITY_KEYS.intersection(raw_arguments.keys())
    if forged_identity:
        logger.warning(
            "tool_prepare_address_change_confirmation_rejected_forged_identity",
            actor_id=principal.user_id,
            forged_fields=sorted(forged_identity),
        )
        return ToolResult(
            ok=False,
            error_code="forged_identity_argument",
            summary="工具入参包含禁止的身份或会话字段，已拒绝执行。",
            data=None,
        )

    forbidden_restricted = _FORBIDDEN_RESTRICTED_KEYS.intersection(raw_arguments.keys())
    if forbidden_restricted:
        logger.warning(
            "tool_prepare_address_change_confirmation_rejected_restricted_args",
            actor_id=principal.user_id,
            forbidden_fields=sorted(forbidden_restricted),
        )
        return ToolResult(
            ok=False,
            error_code="forbidden_restricted_argument",
            summary="受限地址与确认参数禁止通过模型入参传递，已拒绝执行。",
            data=None,
        )

    try:
        parsed = PrepareAddressChangeConfirmationInput.model_validate(raw_arguments)
    except ValidationError:
        return ToolResult(
            ok=False,
            error_code="invalid_arguments",
            summary="改址确认准备参数格式无效，请提供明确的订单号。",
            data=None,
        )

    try:
        result = await service.prepare_confirmation(
            principal=principal,
            conversation_id=conversation_id,
            source_client_message_id=source_client_message_id,
            lease=lease,
            order_id=parsed.order_id,
            intake=intake,
            trace_id=trace_id,
            action_type=action_type,
        )
    except ConfirmationIdempotencyConflictError:
        return ToolResult(
            ok=False,
            error_code="idempotency_conflict",
            summary="当前轮次请求键与已准备的确认参数冲突，请发起新轮次重新提交。",
            data=None,
        )
    except ConversationNotFoundError:
        return ToolResult(
            ok=False,
            error_code="conversation_not_found",
            summary="未找到对应的本人会话，无法准备确认记录。",
            data=None,
        )
    except LeaseLostError:
        return ToolResult(
            ok=False,
            error_code="lease_lost",
            summary="当前会话执行权已失效，请稍后重试。",
            data=None,
        )
    except UnsupportedConfirmationActionError:
        return ToolResult(
            ok=False,
            error_code="unsupported_action_type",
            summary="当前阶段仅支持收货地址修改确认。",
            data=None,
        )
    except AddressCipherError:
        logger.warning(
            "tool_prepare_address_change_confirmation_cipher_error",
            actor_id=principal.user_id,
            order_id=mask_text(parsed.order_id),
        )
        return ToolResult(
            ok=False,
            error_code="address_encryption_error",
            summary="受限地址安全校验失败，请稍后重试或联系客服处理。",
            data=None,
        )
    except Exception as exc:
        logger.exception(
            "tool_prepare_address_change_confirmation_unexpected_error",
            actor_id=principal.user_id,
            order_id=mask_text(parsed.order_id),
            error_type=type(exc).__name__,
        )
        return ToolResult(
            ok=False,
            error_code="service_unavailable",
            summary="改址确认准备服务暂时不可用，请稍后重试。",
            data=None,
        )

    if not result.ok:
        error_data = (
            mask_value({"order_id": result.order_id, "missing_fields": result.missing_fields})
            if result.order_id or result.missing_fields
            else None
        )
        return ToolResult(
            ok=False,
            error_code=result.error_code,
            summary=mask_text(result.summary),
            data=error_data,
        )

    data = mask_value(
        {
            "confirmation_id": result.confirmation_id,
            "action_id": result.action_id,
            "action_type": result.action_type,
            "order_id": result.order_id,
            "status": result.status,
            "expires_at": result.expires_at.isoformat() if result.expires_at else None,
            "original_address_masked": result.original_address_masked,
            "new_address_masked": result.new_address_masked,
            "replayed": result.replayed,
            "invalidated_confirmation_ids": result.invalidated_confirmation_ids,
        }
    )
    return ToolResult(
        ok=True,
        error_code=None,
        summary=mask_text(result.summary),
        data=data,
    )


_FORBIDDEN_EXECUTION_IDENTITY_KEYS: frozenset[str] = _FORBIDDEN_IDENTITY_KEYS | frozenset(
    {
        "consumed_client_message_id",
        "server_verified_confirmation",
    }
)

_FORBIDDEN_EXECUTION_RESTRICTED_KEYS: frozenset[str] = frozenset(
    {
        "address",
        "new_address",
        "shipping_address",
        "full_address",
        "detail",
        "phone",
        "mobile",
        "recipient_phone",
        "recipient_name",
        "action_id",
        "payload_hash",
        "ciphertext",
        "new_address_ciphertext",
        "decision",
        "approval",
        "approved",
        "confirmed",
        "confirm",
        "risk_decision",
        "override",
    }
)


class ExecuteAddressChangeInput(BaseModel):
    """Strict model-facing input schema for ``execute_address_change``.

    Only ``confirmation_id`` is accepted from the LLM. Identity, session,
    server-verified confirmation flag, lease, and restricted address/approval
    fields are injected exclusively by trusted server-side context.
    """

    model_config = ConfigDict(extra="forbid")

    confirmation_id: str = Field(
        min_length=1,
        max_length=64,
        description=(
            "Server-issued pending confirmation identifier to execute after customer confirmation."
        ),
    )


async def execute_address_change(
    raw_arguments: dict[str, Any],
    *,
    principal: Principal,
    conversation_id: str,
    consumed_client_message_id: str,
    lease: ThreadLease,
    trace_id: str,
    server_verified_confirmation: bool,
    service: AddressChangeExecutionService,
    expected_new_address_digest: str | None = None,
) -> ToolResult:
    """Execute a server-verified confirmed address change exactly once (SPEC §5.3).

    Requires an explicit server-side ``server_verified_confirmation=True`` flag
    and customer role. Rejects reviewer principals, unverified confirmations,
    and any forged identity/session/address/approval/decision fields before
    invoking the execution service (zero business execution on rejection).
    Masks all outputs and exceptions through ``observability/masking.py``.
    """
    if principal.role != "customer":
        logger.warning(
            "tool_execute_address_change_rejected_role",
            actor_id=principal.user_id,
            actor_role=principal.role,
        )
        return ToolResult(
            ok=False,
            error_code="forbidden_role",
            summary="当前身份无权执行顾客收货地址修改。",
            data=None,
        )

    if not server_verified_confirmation:
        logger.warning(
            "tool_execute_address_change_rejected_unverified_confirmation",
            actor_id=principal.user_id,
        )
        return ToolResult(
            ok=False,
            error_code="unverified_confirmation",
            summary="当前轮次未经服务端核实顾客明确确认，已拒绝执行收货地址修改。",
            data=None,
        )

    forged_identity = _FORBIDDEN_EXECUTION_IDENTITY_KEYS.intersection(raw_arguments.keys())
    if forged_identity:
        logger.warning(
            "tool_execute_address_change_rejected_forged_identity",
            actor_id=principal.user_id,
            forged_fields=sorted(forged_identity),
        )
        return ToolResult(
            ok=False,
            error_code="forged_identity_argument",
            summary="工具入参包含禁止的身份、会话或校验字段，已拒绝执行。",
            data=None,
        )

    forbidden_restricted = _FORBIDDEN_EXECUTION_RESTRICTED_KEYS.intersection(raw_arguments.keys())
    if forbidden_restricted:
        logger.warning(
            "tool_execute_address_change_rejected_restricted_args",
            actor_id=principal.user_id,
            forbidden_fields=sorted(forbidden_restricted),
        )
        return ToolResult(
            ok=False,
            error_code="forbidden_restricted_argument",
            summary="受限地址、审批结论或快照参数禁止通过模型入参传递，已拒绝执行。",
            data=None,
        )

    try:
        parsed = ExecuteAddressChangeInput.model_validate(raw_arguments)
    except ValidationError:
        return ToolResult(
            ok=False,
            error_code="invalid_arguments",
            summary="改址执行参数格式无效，请提供明确的待确认编号。",
            data=None,
        )

    try:
        result = await service.execute_address_change(
            principal=principal,
            conversation_id=conversation_id,
            consumed_client_message_id=consumed_client_message_id,
            lease=lease,
            trace_id=trace_id,
            confirmation_id=parsed.confirmation_id,
            expected_new_address_digest=expected_new_address_digest,
        )
    except ConversationNotFoundError:
        return ToolResult(
            ok=False,
            error_code="conversation_not_found",
            summary="未找到对应的本人会话，无法执行收货地址修改。",
            data=None,
        )
    except LeaseLostError:
        return ToolResult(
            ok=False,
            error_code="lease_lost",
            summary="当前会话执行权已失效，请稍后重试。",
            data=None,
        )
    except UnsupportedConfirmationActionError:
        return ToolResult(
            ok=False,
            error_code="unsupported_action_type",
            summary="当前阶段仅支持执行收货地址修改确认。",
            data=None,
        )
    except AddressCipherError as exc:
        logger.warning(
            "tool_execute_address_change_cipher_error",
            actor_id=principal.user_id,
            confirmation_id=mask_text(parsed.confirmation_id),
            error_detail=mask_text(str(exc)),
        )
        return ToolResult(
            ok=False,
            error_code="address_encryption_error",
            summary="受限地址安全校验失败，已拒绝修改，请稍后重试或联系客服处理。",
            data=None,
        )
    except Exception as exc:
        logger.warning(
            "tool_execute_address_change_unexpected_error",
            actor_id=principal.user_id,
            confirmation_id=mask_text(parsed.confirmation_id),
            error_type=type(exc).__name__,
            error_detail=format_masked_exception(sys.exc_info()),
        )
        return ToolResult(
            ok=False,
            error_code="service_unavailable",
            summary="收货地址修改服务暂时不可用，请稍后重试。",
            data=None,
        )

    if not result.ok:
        error_data = mask_value(
            {
                "confirmation_id": result.confirmation_id,
                "action_id": result.action_id,
                "order_id": result.order_id,
                "confirmation_status": result.confirmation_status,
                "requires_reconfirmation": result.requires_reconfirmation,
            }
        )
        return ToolResult(
            ok=False,
            error_code=result.error_code,
            summary=mask_text(result.summary),
            data=error_data,
        )

    data = mask_value(
        {
            "confirmation_id": result.confirmation_id,
            "action_id": result.action_id,
            "action_type": result.action_type,
            "order_id": result.order_id,
            "confirmation_status": result.confirmation_status,
            "consumed_client_message_id": result.consumed_client_message_id,
            "original_address_masked": result.original_address_masked,
            "new_address_masked": result.new_address_masked,
            "confirmed_at": result.confirmed_at.isoformat() if result.confirmed_at else None,
            "replayed": result.replayed,
            "audit_id": result.audit_id,
        }
    )
    return ToolResult(
        ok=True,
        error_code=None,
        summary=mask_text(result.summary),
        data=data,
    )
