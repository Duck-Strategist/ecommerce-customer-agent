"""Owner-scoped order and shipment tracking tools for Order Sub-Agent (SPEC §3.3, §5.3)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.observability.masking import mask_text, mask_value
from ecommerce_customer_agent.services.order_service import (
    OrderService,
    ShipmentTrackingDisabledError,
)
from ecommerce_customer_agent.tools.schemas import ToolResult

logger = get_logger(__name__)

_FORBIDDEN_IDENTITY_KEYS: frozenset[str] = frozenset(
    {"user_id", "role", "scope", "principal", "thread_id", "conversation_id"}
)


class ListUserOrdersInput(BaseModel):
    """Strict model-facing input schema for ``list_user_orders``.

    Accepts optional ``limit`` only. Any identity, role, thread, or unknown
    field is rejected before any business or DB query runs.
    """

    model_config = ConfigDict(extra="forbid")

    limit: int = Field(
        default=20,
        ge=1,
        le=50,
        description="Maximum number of personal orders to return (newest first).",
    )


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


class GetShipmentTrackingInput(BaseModel):
    """Strict model-facing input schema for ``get_shipment_tracking``.

    Only ``order_id`` is accepted from the LLM. Any identity, role, thread, or
    unknown field is rejected before any business or DB query runs.
    """

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        min_length=1,
        max_length=64,
        description="Target order identifier belonging to the authenticated customer.",
    )


def _check_customer_and_forged_args(
    tool_name: str,
    raw_arguments: dict[str, Any],
    principal: Principal,
) -> ToolResult | None:
    if principal.role != "customer":
        logger.warning(
            f"tool_{tool_name}_rejected_role",
            actor_id=principal.user_id,
            actor_role=principal.role,
        )
        return ToolResult(
            ok=False,
            error_code="forbidden_role",
            summary="当前身份无权调用顾客订单查询工具。",
            data=None,
        )

    forged_keys = _FORBIDDEN_IDENTITY_KEYS.intersection(raw_arguments.keys())
    if forged_keys:
        logger.warning(
            f"tool_{tool_name}_rejected_forged_identity",
            actor_id=principal.user_id,
            forged_fields=sorted(forged_keys),
        )
        return ToolResult(
            ok=False,
            error_code="forged_identity_argument",
            summary="工具入参包含禁止的身份字段，已拒绝执行。",
            data=None,
        )
    return None


async def list_user_orders(
    raw_arguments: dict[str, Any],
    *,
    principal: Principal,
    order_service: OrderService,
) -> ToolResult:
    """List orders owned by the server-verified ``principal`` (newest first).

    Args:
        raw_arguments: Tool arguments emitted by the LLM. May be empty or contain ``limit``.
        principal: Server-verified caller identity injected via trusted context.
        order_service: Shared owner-scoped order query service.

    Returns:
        Structured ``ToolResult`` with sanitized personal order list and stage capabilities.
    """
    rejected = _check_customer_and_forged_args("list_user_orders", raw_arguments, principal)
    if rejected is not None:
        return rejected

    try:
        parsed = ListUserOrdersInput.model_validate(raw_arguments)
    except ValidationError:
        return ToolResult(
            ok=False,
            error_code="invalid_arguments",
            summary="订单列表查询参数格式无效。",
            data=None,
        )

    try:
        orders = await order_service.list_orders(principal)
    except Exception as exc:
        logger.exception(
            "tool_list_user_orders_unexpected_error",
            actor_id=principal.user_id,
            error_type=type(exc).__name__,
        )
        return ToolResult(
            ok=False,
            error_code="service_unavailable",
            summary="订单列表查询服务暂时不可用，请稍后重试。",
            data=None,
        )

    sliced = orders[: parsed.limit]
    serialized_orders = [order.model_dump(mode="json") for order in sliced]
    data = mask_value(
        {
            "orders": serialized_orders,
            "total_count": len(orders),
            "capabilities": order_service.capabilities.model_dump(mode="json"),
        }
    )
    return ToolResult(
        ok=True,
        error_code=None,
        summary=mask_text(f"已查询到您名下共 {len(orders)} 笔订单（展示 {len(sliced)} 笔）。"),
        data=data,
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
    rejected = _check_customer_and_forged_args("get_order_detail", raw_arguments, principal)
    if rejected is not None:
        return rejected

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
            order_id=mask_text(parsed.order_id),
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

    data = mask_value(order.model_dump(mode="json"))
    return ToolResult(
        ok=True,
        error_code=None,
        summary=mask_text(
            f"已查询到订单 {order.order_id}，当前状态：{order.status}，"
            f"实付总额：{order.total_amount:.2f} 元，共 {len(order.items)} 条明细。"
        ),
        data=data,
    )


async def get_shipment_tracking(
    raw_arguments: dict[str, Any],
    *,
    principal: Principal,
    order_service: OrderService,
) -> ToolResult:
    """Query owner-scoped shipment tracking for a single order.

    Respects ``order_service.capabilities.shipment``. Never infers logistics
    events from ``orders.status`` and returns the exact same ``order_not_found``
    response for both missing and other customers' orders.

    Args:
        raw_arguments: Tool arguments emitted by the LLM. Must only contain ``order_id``.
        principal: Server-verified caller identity injected via trusted context.
        order_service: Shared owner-scoped order and shipment service.

    Returns:
        Structured ``ToolResult`` with sanitized shipment tracking facts or safe error.
    """
    rejected = _check_customer_and_forged_args("get_shipment_tracking", raw_arguments, principal)
    if rejected is not None:
        return rejected

    try:
        parsed = GetShipmentTrackingInput.model_validate(raw_arguments)
    except ValidationError:
        return ToolResult(
            ok=False,
            error_code="invalid_arguments",
            summary="物流查询参数格式无效，请提供有效的订单号。",
            data=None,
        )

    if not order_service.capabilities.shipment:
        return ToolResult(
            ok=False,
            error_code="feature_disabled",
            summary="当前版本暂未启用实时物流轨迹查询功能。",
            data=None,
        )

    try:
        tracking = await order_service.get_shipment_tracking(principal, parsed.order_id)
    except ShipmentTrackingDisabledError:
        return ToolResult(
            ok=False,
            error_code="feature_disabled",
            summary="当前版本暂未启用实时物流轨迹查询功能。",
            data=None,
        )
    except Exception as exc:
        logger.exception(
            "tool_get_shipment_tracking_unexpected_error",
            actor_id=principal.user_id,
            order_id=mask_text(parsed.order_id),
            error_type=type(exc).__name__,
        )
        return ToolResult(
            ok=False,
            error_code="service_unavailable",
            summary="物流查询服务暂时不可用，请稍后重试。",
            data=None,
        )

    if tracking is None:
        return ToolResult(
            ok=False,
            error_code="order_not_found",
            summary="未查询到对应的本人订单，请核对订单号是否正确。",
            data=None,
        )

    data = mask_value(tracking.model_dump(mode="json"))
    if not tracking.shipped:
        summary = (
            f"订单 {tracking.order_id}（当前订单状态：{tracking.order_status}）"
            "暂未发货或暂无运单记录。"
        )
    elif not tracking.timeline:
        summary = (
            f"订单 {tracking.order_id} 已由 {tracking.carrier} 承运"
            f"（运单号：{tracking.tracking_no}），当前暂无物流轨迹节点。"
        )
    else:
        summary = (
            f"已查询到订单 {tracking.order_id} 的物流轨迹，承运商：{tracking.carrier}，"
            f"运单号：{tracking.tracking_no}，当前状态：{tracking.current_status}，"
            f"共 {len(tracking.timeline)} 条轨迹节点。"
        )

    return ToolResult(
        ok=True,
        error_code=None,
        summary=mask_text(summary),
        data=data,
    )
