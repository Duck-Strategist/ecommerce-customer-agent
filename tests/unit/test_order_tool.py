"""Unit tests for PR-03 seed totals and get_order_detail tool isolation."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.db.seed import SEED_ORDERS, validate_seed_order_totals
from ecommerce_customer_agent.services.order_service import (
    OrderCapabilities,
    OrderDetailDTO,
    OrderItemDTO,
    OrderService,
)
from ecommerce_customer_agent.tools.orders import get_order_detail


class _SpyOrderService(OrderService):
    def __init__(
        self, *, return_order: OrderDetailDTO | None = None, raise_err: bool = False
    ) -> None:
        self.call_count = 0
        self.last_principal: Principal | None = None
        self.last_order_id: str | None = None
        self._return_order = return_order
        self._raise_err = raise_err

    async def get_order_detail(
        self,
        principal: Principal,
        order_id: str,
    ) -> OrderDetailDTO | None:
        self.call_count += 1
        self.last_principal = principal
        self.last_order_id = order_id
        if self._raise_err:
            raise RuntimeError("postgresql://eca:secret_pwd@db:5432/prod connection reset")
        return self._return_order


def _sample_order_dto() -> OrderDetailDTO:
    now = datetime(2026, 12, 10, 8, 30, 0, tzinfo=UTC)
    return OrderDetailDTO(
        order_id="ORD-1001",
        status="paid",
        total_amount=Decimal("4597.00"),
        masked_shipping_address="上海市浦东新区***",
        delivered_at=None,
        created_at=now,
        updated_at=now,
        items=[
            OrderItemDTO(
                order_item_id="ITEM-1001-1",
                sku_id="SKU-X1-256-BLK",
                product_id="PROD-PHONE-X1",
                product_model="NOVA-X1-PRO",
                product_name="星辰 Nova X1 Pro 5G 智能手机",
                variant="曜石黑 12GB+256GB",
                quantity=1,
                unit_price=Decimal("4299.00"),
                line_total=Decimal("4299.00"),
                is_activated=False,
                is_opened=False,
                requires_activation=True,
            ),
        ],
        capabilities=OrderCapabilities(),
    )


def test_seed_order_totals_match_line_items() -> None:
    validate_seed_order_totals(SEED_ORDERS)
    assert len(SEED_ORDERS) >= 3


@pytest.mark.parametrize(
    "forged_args",
    [
        {"order_id": "ORD-2001", "user_id": "USER-B"},
        {"order_id": "ORD-2001", "role": "reviewer"},
        {"order_id": "ORD-2001", "scope": "admin"},
        {"order_id": "ORD-2001", "principal": {"user_id": "USER-B"}},
    ],
)
async def test_get_order_detail_rejects_forged_identity_before_query(
    forged_args: dict[str, object],
) -> None:
    spy = _SpyOrderService(return_order=_sample_order_dto())
    principal = Principal(user_id="USER-A", role="customer", scope="demo-store")

    result = await get_order_detail(forged_args, principal=principal, order_service=spy)

    assert result.ok is False
    assert result.error_code == "forged_identity_argument"
    assert result.data is None
    assert spy.call_count == 0


async def test_get_order_detail_rejects_extra_unknown_argument_before_query() -> None:
    spy = _SpyOrderService(return_order=_sample_order_dto())
    principal = Principal(user_id="USER-A", role="customer", scope="demo-store")

    result = await get_order_detail(
        {"order_id": "ORD-1001", "bypass_owner": True},
        principal=principal,
        order_service=spy,
    )

    assert result.ok is False
    assert result.error_code == "invalid_arguments"
    assert spy.call_count == 0


async def test_get_order_detail_rejects_reviewer_role_before_query() -> None:
    spy = _SpyOrderService(return_order=_sample_order_dto())
    reviewer = Principal(user_id="REV-01", role="reviewer", scope="demo-store")

    result = await get_order_detail(
        {"order_id": "ORD-1001"},
        principal=reviewer,
        order_service=spy,
    )

    assert result.ok is False
    assert result.error_code == "forbidden_role"
    assert spy.call_count == 0


async def test_get_order_detail_masks_unexpected_service_exception() -> None:
    spy = _SpyOrderService(raise_err=True)
    principal = Principal(user_id="USER-A", role="customer", scope="demo-store")

    result = await get_order_detail(
        {"order_id": "ORD-1001"},
        principal=principal,
        order_service=spy,
    )

    assert result.ok is False
    assert result.error_code == "service_unavailable"
    assert "secret_pwd" not in result.summary
    assert "Traceback" not in result.summary


async def test_get_order_detail_returns_structured_facts_on_hit() -> None:
    spy = _SpyOrderService(return_order=_sample_order_dto())
    principal = Principal(user_id="USER-A", role="customer", scope="demo-store")

    result = await get_order_detail(
        {"order_id": "ORD-1001"},
        principal=principal,
        order_service=spy,
    )

    assert result.ok is True
    assert result.error_code is None
    assert spy.call_count == 1
    assert spy.last_principal == principal
    assert result.data is not None
    assert result.data["order_id"] == "ORD-1001"
    assert result.data["total_amount"] == "4597.00"
    assert result.data["capabilities"] == {
        "shipment": False,
        "after_sales": False,
        "approval": False,
    }
