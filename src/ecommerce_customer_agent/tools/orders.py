"""Owner-scoped order query tool for Order Query Sub-Agent (SPEC §3.3, §5.3)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.services.order_service import OrderService
from ecommerce_customer_agent.tools.schemas import ToolResult

logger = get_logger(__name__)

_FORBIDDEN_IDENTITY_KEYS: frozenset[str] = frozenset({"user_id", "role", "scope", "principal"})


class GetOrderDetailInput(BaseModel):
    """Strict model-facing input schema for ``get_order_detail``.

    Only ``order_id`` is accepted from the LLM. Any extra field (such as forged
    ``user_id`` or ``role``) is rejected before any business or DB query runs.
    """

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        min_length=1,
        max_length=64,
        description="Target order identifier belonging to the authenticated customer.",
    )


async def get_order_detail(
    raw_arguments: dict[str, Any],
    *,
    principal: Principal,
    order_service: OrderService,
) -> ToolResult:
    """Query detail of a single order owned by the server-verified ``principal``.

    Args:
        raw_arguments: Tool arguments emitted by the LLM. Must only contain ``order_id``.
        principal: Server-verified caller identity injected via trusted context.
        order_service: Shared owner-scoped order query service.

    Returns:
        Structured ``ToolResult`` with sanitized order facts or a uniform not-found error.
    """
    if principal.role != "customer":
        logger.warning(
            "tool_get_order_detail_rejected_role",
            actor_id=principal.user_id,
            actor_role=principal.role,
        )
        return ToolResult(
            ok=False,
            error_code="forbidden_role",
            summary="当前身份无权调用顾客订单查询工具。",
            data=None,
        )

    # Explicit pre-check to emit a clear security error code when identity spoofing is attempted.
    forged_keys = _FORBIDDEN_IDENTITY_KEYS.intersection(raw_arguments.keys())
    if forged_keys:
        logger.warning(
            "tool_get_order_detail_rejected_forged_identity",
            actor_id=principal.user_id,
            forged_fields=sorted(forged_keys),
        )
        return ToolResult(
            ok=False,
            error_code="forged_identity_argument",
            summary="工具入参包含禁止的身份字段，已拒绝执行。",
            data=None,
        )

    try:
        parsed = GetOrderDetailInput.model_validate(raw_arguments)
    except ValidationError:
        return ToolResult(
            ok=False,
            error_code="invalid_arguments",
            summary="订单查询参数格式无效，请提供有效的订单号。",
            data=None,
        )

    try:
        order = await order_service.get_order_detail(principal, parsed.order_id)
    except Exception as exc:
        logger.exception(
            "tool_get_order_detail_unexpected_error",
            actor_id=principal.user_id,
            order_id=parsed.order_id,
            error_type=type(exc).__name__,
        )
        return ToolResult(
            ok=False,
            error_code="service_unavailable",
            summary="订单查询服务暂时不可用，请稍后重试。",
            data=None,
        )

    if order is None:
        return ToolResult(
            ok=False,
            error_code="order_not_found",
            summary="未查询到对应的本人订单，请核对订单号是否正确。",
            data=None,
        )

    data = order.model_dump(mode="json")
    return ToolResult(
        ok=True,
        error_code=None,
        summary=(
            f"已查询到订单 {order.order_id}，当前状态：{order.status}，"
            f"实付总额：{order.total_amount:.2f} 元，共 {len(order.items)} 条明细。"
        ),
        data=data,
    )
