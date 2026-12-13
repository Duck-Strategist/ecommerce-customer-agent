"""Unit tests for M2 PR-07 list_user_orders, get_shipment_tracking, guardrails, and routing."""

from __future__ import annotations

import io
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.db.m2_shipment_seed import (
    M2_EMPTY_TIMELINE_ORDER,
    M2_SHIPMENT_ORDERS,
)
from ecommerce_customer_agent.db.seed import validate_seed_order_totals
from ecommerce_customer_agent.graph.llm import MockLLMClient
from ecommerce_customer_agent.guardrails.output_guardrail import (
    validate_and_finalize_order_list_response,
    validate_and_finalize_shipment_response,
)
from ecommerce_customer_agent.observability.logging import configure_logging
from ecommerce_customer_agent.services.order_service import (
    OrderCapabilities,
    OrderDetailDTO,
    OrderItemDTO,
    OrderService,
    ShipmentEventDTO,
    ShipmentSummaryDTO,
    ShipmentTrackingDTO,
)
from ecommerce_customer_agent.tools.orders import get_shipment_tracking, list_user_orders


class _SpyOrderService(OrderService):
    def __init__(
        self,
        *,
        shipment_enabled: bool = True,
        orders: list[OrderDetailDTO] | None = None,
        tracking: ShipmentTrackingDTO | None = None,
        raise_err: bool = False,
    ) -> None:
        self._shipment_tracking_enabled = shipment_enabled
        self.list_calls = 0
        self.tracking_calls = 0
        self.last_principal: Principal | None = None
        self.last_order_id: str | None = None
        self._orders = orders or []
        self._tracking = tracking
        self._raise_err = raise_err

    async def list_orders(self, principal: Principal) -> list[OrderDetailDTO]:
        self.list_calls += 1
        self.last_principal = principal
        if self._raise_err:
            raise RuntimeError("postgresql://eca:secret_pwd@db:5432/prod phone=13812345678 failed")
        return list(self._orders)

    async def get_shipment_tracking(
        self,
        principal: Principal,
        order_id: str,
    ) -> ShipmentTrackingDTO | None:
        self.tracking_calls += 1
        self.last_principal = principal
        self.last_order_id = order_id
        if self._raise_err:
            raise RuntimeError("postgresql://eca:secret_pwd@db:5432/prod phone=13812345678 failed")
        return self._tracking


def _sample_order_with_shipment(*, enabled: bool = True) -> OrderDetailDTO:
    now = datetime(2026, 12, 11, 10, 0, 0, tzinfo=UTC)
    kwargs: dict[str, object] = {
        "order_id": "ORD-1003",
        "status": "shipped",
        "total_amount": Decimal("799.00"),
        "masked_shipping_address": "上海市浦东新区***",
        "delivered_at": None,
        "created_at": now,
        "updated_at": now,
        "items": [
            OrderItemDTO(
                order_item_id="ITEM-1003-1",
                sku_id="SKU-BUDS2-WHT",
                product_id="PROD-AUDIO-B2",
                product_model="SONIC-BUDS-2",
                product_name="声境 Sonic Buds 2 主动降噪耳机",
                variant="云雾白",
                quantity=1,
                unit_price=Decimal("799.00"),
                line_total=Decimal("799.00"),
                is_activated=False,
                is_opened=False,
                requires_activation=False,
            )
        ],
        "capabilities": OrderCapabilities(shipment=enabled),
    }
    if enabled:
        kwargs["shipments"] = [
            ShipmentSummaryDTO(
                tracking_no="XC-20261211-1003",
                carrier="星辰速运",
                current_status="out_for_delivery",
                timeline=[
                    ShipmentEventDTO(
                        timestamp="2026-12-11T12:15:00Z",
                        location="上海青浦自营仓",
                        status="picked_up",
                        description="包裹已完成出库并由星辰速运揽收",
                    )
                ],
                updated_at=now,
            )
        ]
    return OrderDetailDTO(**kwargs)  # type: ignore[arg-type]


def _sample_tracking(
    *,
    order_id: str = "ORD-1003",
    order_status: str = "shipped",
    shipped: bool = True,
    with_events: bool = True,
) -> ShipmentTrackingDTO:
    now = datetime(2026, 12, 12, 1, 20, 0, tzinfo=UTC)
    if not shipped:
        return ShipmentTrackingDTO(
            order_id=order_id,
            order_status=order_status,
            shipped=False,
            timeline=[],
            capabilities=OrderCapabilities(shipment=True),
        )
    events = (
        [
            ShipmentEventDTO(
                timestamp="2026-12-11T12:15:00Z",
                location="上海青浦自营仓",
                status="picked_up",
                description="包裹已完成出库并由星辰速运揽收",
            ),
            ShipmentEventDTO(
                timestamp="2026-12-12T01:20:00Z",
                location="上海张江配送网点",
                status="out_for_delivery",
                description="配送员已出发安排投递",
            ),
        ]
        if with_events
        else []
    )
    return ShipmentTrackingDTO(
        order_id=order_id,
        order_status=order_status,
        shipped=True,
        tracking_no="XC-20261211-1003",
        carrier="星辰速运",
        current_status="out_for_delivery" if with_events else "pending",
        timeline=events,
        updated_at=now,
        capabilities=OrderCapabilities(shipment=True),
    )


def test_m2_shipment_seed_totals_match_line_items() -> None:
    validate_seed_order_totals(M2_SHIPMENT_ORDERS)
    validate_seed_order_totals((M2_EMPTY_TIMELINE_ORDER,))


@pytest.mark.parametrize(
    "forged_args",
    [
        {"user_id": "USER-B"},
        {"role": "reviewer"},
        {"scope": "admin"},
        {"principal": {"user_id": "USER-B"}},
        {"thread_id": "THR-999"},
        {"conversation_id": "CONV-999"},
    ],
)
async def test_list_user_orders_rejects_forged_identity_zero_execution(
    forged_args: dict[str, object],
) -> None:
    spy = _SpyOrderService(orders=[_sample_order_with_shipment()])
    principal = Principal(user_id="USER-A", role="customer", scope="demo-store")

    result = await list_user_orders(forged_args, principal=principal, order_service=spy)

    assert result.ok is False
    assert result.error_code == "forged_identity_argument"
    assert result.data is None
    assert spy.list_calls == 0


async def test_list_user_orders_rejects_reviewer_and_extra_args_zero_execution() -> None:
    spy = _SpyOrderService(orders=[_sample_order_with_shipment()])
    reviewer = Principal(user_id="REV-01", role="reviewer", scope="demo-store")
    customer = Principal(user_id="USER-A", role="customer", scope="demo-store")

    rev_res = await list_user_orders({}, principal=reviewer, order_service=spy)
    assert rev_res.ok is False
    assert rev_res.error_code == "forbidden_role"

    extra_res = await list_user_orders(
        {"all_users": True},
        principal=customer,
        order_service=spy,
    )
    assert extra_res.ok is False
    assert extra_res.error_code == "invalid_arguments"
    assert spy.list_calls == 0


async def test_list_user_orders_returns_sanitized_orders_and_respects_limit() -> None:
    order_1 = _sample_order_with_shipment(enabled=True)
    order_2 = _sample_order_with_shipment(enabled=True).model_copy(update={"order_id": "ORD-1001"})
    spy = _SpyOrderService(shipment_enabled=True, orders=[order_1, order_2])
    customer = Principal(user_id="USER-A", role="customer", scope="demo-store")

    result = await list_user_orders({"limit": 1}, principal=customer, order_service=spy)

    assert result.ok is True
    assert result.error_code is None
    assert spy.list_calls == 1
    assert result.data is not None
    assert result.data["total_count"] == 2
    assert len(result.data["orders"]) == 1
    assert result.data["orders"][0]["order_id"] == "ORD-1003"
    assert result.data["capabilities"] == {
        "shipment": True,
        "after_sales": False,
        "approval": False,
    }


async def test_list_user_orders_masks_exception_and_logs() -> None:
    log_buf = io.StringIO()
    configure_logging("INFO", stream=log_buf)
    spy = _SpyOrderService(raise_err=True)
    customer = Principal(user_id="USER-A", role="customer", scope="demo-store")

    result = await list_user_orders({}, principal=customer, order_service=spy)

    assert result.ok is False
    assert result.error_code == "service_unavailable"
    assert "secret_pwd" not in result.summary
    assert "13812345678" not in result.summary
    assert "13812345678" not in log_buf.getvalue()
    assert "secret_pwd" not in log_buf.getvalue()


@pytest.mark.parametrize(
    "forged_args",
    [
        {"order_id": "ORD-2001", "user_id": "USER-B"},
        {"order_id": "ORD-2001", "role": "reviewer"},
        {"order_id": "ORD-2001", "scope": "admin"},
        {"order_id": "ORD-2001", "thread_id": "THR-1"},
    ],
)
async def test_get_shipment_tracking_rejects_forged_identity_zero_execution(
    forged_args: dict[str, object],
) -> None:
    spy = _SpyOrderService(shipment_enabled=True, tracking=_sample_tracking())
    customer = Principal(user_id="USER-A", role="customer", scope="demo-store")

    result = await get_shipment_tracking(forged_args, principal=customer, order_service=spy)

    assert result.ok is False
    assert result.error_code == "forged_identity_argument"
    assert spy.tracking_calls == 0


async def test_get_shipment_tracking_disabled_capability_zero_execution() -> None:
    spy = _SpyOrderService(shipment_enabled=False, tracking=_sample_tracking())
    customer = Principal(user_id="USER-A", role="customer", scope="demo-store")

    result = await get_shipment_tracking(
        {"order_id": "ORD-1003"},
        principal=customer,
        order_service=spy,
    )

    assert result.ok is False
    assert result.error_code == "feature_disabled"
    assert result.data is None
    assert spy.tracking_calls == 0


async def test_get_shipment_tracking_distinguishes_unshipped_empty_and_multi_events() -> None:
    customer = Principal(user_id="USER-A", role="customer", scope="demo-store")

    # 1. Unshipped order
    unshipped_spy = _SpyOrderService(
        shipment_enabled=True,
        tracking=_sample_tracking(order_id="ORD-1001", order_status="paid", shipped=False),
    )
    res_unshipped = await get_shipment_tracking(
        {"order_id": "ORD-1001"},
        principal=customer,
        order_service=unshipped_spy,
    )
    assert res_unshipped.ok is True
    assert res_unshipped.data is not None
    assert res_unshipped.data["shipped"] is False
    assert res_unshipped.data["timeline"] == []
    assert "暂未发货" in res_unshipped.summary

    # 2. Shipped with empty timeline []
    empty_spy = _SpyOrderService(
        shipment_enabled=True,
        tracking=_sample_tracking(order_id="ORD-1004", shipped=True, with_events=False),
    )
    res_empty = await get_shipment_tracking(
        {"order_id": "ORD-1004"},
        principal=customer,
        order_service=empty_spy,
    )
    assert res_empty.ok is True
    assert res_empty.data is not None
    assert res_empty.data["shipped"] is True
    assert res_empty.data["timeline"] == []
    assert "暂无物流轨迹节点" in res_empty.summary

    # 3. Shipped with multiple events
    multi_spy = _SpyOrderService(
        shipment_enabled=True,
        tracking=_sample_tracking(order_id="ORD-1003", shipped=True, with_events=True),
    )
    res_multi = await get_shipment_tracking(
        {"order_id": "ORD-1003"},
        principal=customer,
        order_service=multi_spy,
    )
    assert res_multi.ok is True
    assert res_multi.data is not None
    assert res_multi.data["shipped"] is True
    assert len(res_multi.data["timeline"]) == 2
    assert "共 2 条轨迹节点" in res_multi.summary


async def test_get_shipment_tracking_masks_exception_and_logs() -> None:
    log_buf = io.StringIO()
    configure_logging("INFO", stream=log_buf)
    spy = _SpyOrderService(shipment_enabled=True, raise_err=True)
    customer = Principal(user_id="USER-A", role="customer", scope="demo-store")

    result = await get_shipment_tracking(
        {"order_id": "ORD-1003"},
        principal=customer,
        order_service=spy,
    )

    assert result.ok is False
    assert result.error_code == "service_unavailable"
    assert "secret_pwd" not in result.summary
    assert "13812345678" not in result.summary
    assert "13812345678" not in log_buf.getvalue()
    assert "secret_pwd" not in log_buf.getvalue()


def test_output_guardrail_shipment_and_order_list_rendering() -> None:
    # Multi-event shipment discards fabricated unauthorized carrier
    fact_multi = _sample_tracking(shipped=True, with_events=True).model_dump(mode="json")
    checked = validate_and_finalize_shipment_response(
        fact_multi,
        "您的包裹由顺丰承运，预计明日送达。",
    )
    assert checked.guardrailed is True
    assert "fabricated_logistics_discarded" in checked.flags
    assert "顺丰" not in checked.safe_content
    assert "星辰速运" in checked.safe_content
    assert "XC-20261211-1003" in checked.safe_content

    # Empty-timeline shipment discards fabricated tracking claims
    fact_empty = _sample_tracking(shipped=True, with_events=False).model_dump(mode="json")
    checked_empty = validate_and_finalize_shipment_response(
        fact_empty,
        "包裹正在派送中，请保持电话畅通。",
    )
    assert checked_empty.guardrailed is True
    assert "fabricated_logistics_discarded" in checked_empty.flags
    assert "暂无物流轨迹节点记录" in checked_empty.safe_content

    # Order list discards fabricated wrong amount
    list_fact = {
        "orders": [_sample_order_with_shipment(enabled=True).model_dump(mode="json")],
        "total_count": 1,
        "capabilities": {"shipment": True, "after_sales": False, "approval": False},
    }
    checked_list = validate_and_finalize_order_list_response(
        list_fact,
        "您一共支付了 9999.00 元。",
    )
    assert checked_list.guardrailed is True
    assert "wrong_amount_discarded" in checked_list.flags
    assert "9999.00" not in checked_list.safe_content
    assert "799.00" in checked_list.safe_content


async def test_mock_llm_distinguishes_list_tracking_detail_and_clarify() -> None:
    llm = MockLLMClient()

    p_list = await llm.plan_order_query(masked_input="帮我查一下我的订单列表")
    assert p_list.tool_name == "list_user_orders"
    assert p_list.arguments == {}

    p_track = await llm.plan_order_query(masked_input="查一下 ORD-1003 的物流轨迹")
    assert p_track.tool_name == "get_shipment_tracking"
    assert p_track.arguments == {"order_id": "ORD-1003"}

    p_detail = await llm.plan_order_query(
        masked_input="订单 ORD-2001 我已经催了好几次了！赶紧帮我看看到底发货没有！"
    )
    assert p_detail.tool_name == "get_order_detail"
    assert p_detail.arguments == {"order_id": "ORD-2001"}

    p_clarify_ship = await llm.plan_order_query(masked_input="我的快递到哪了？")
    assert p_clarify_ship.tool_name is None
    assert p_clarify_ship.clarify_message is not None
    assert "订单号" in p_clarify_ship.clarify_message

    p_clarify_m1 = await llm.plan_order_query(masked_input="我买的手机发货了吗？")
    assert p_clarify_m1.tool_name is None
