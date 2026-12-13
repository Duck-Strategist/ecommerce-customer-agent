"""Customer owner-scoped order REST endpoints (SPEC §5.1, §7.1)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.dependencies import require_customer
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.repositories.orders import OrderRepository
from ecommerce_customer_agent.db.session import DatabaseManager
from ecommerce_customer_agent.observability.context import generate_trace_id, get_trace_id
from ecommerce_customer_agent.services.order_service import (
    OrderCapabilities,
    OrderDetailDTO,
    OrderService,
)

router = APIRouter(prefix="/api/v1/orders", tags=["orders"])


class OrderListResponse(BaseModel):
    """Response payload for GET /api/v1/orders."""

    orders: list[OrderDetailDTO]
    capabilities: OrderCapabilities


async def _get_order_service(request: Request) -> AsyncIterator[OrderService]:
    db_manager: DatabaseManager = request.app.state.db
    settings: Settings = request.app.state.settings
    cipher = AddressCipher.from_settings(settings)
    async with db_manager.session_factory() as session:
        yield OrderService(
            OrderRepository(session),
            cipher,
            shipment_tracking_enabled=settings.shipment_tracking_enabled,
        )


@router.get("", response_model=OrderListResponse)
async def list_orders(
    principal: Annotated[Principal, Depends(require_customer)],
    order_service: Annotated[OrderService, Depends(_get_order_service)],
) -> OrderListResponse:
    """List orders owned by the authenticated customer."""
    orders = await order_service.list_orders(principal)
    return OrderListResponse(orders=orders, capabilities=order_service.capabilities)


@router.get("/{order_id}", response_model=OrderDetailDTO)
async def get_order_detail_endpoint(
    order_id: str,
    principal: Annotated[Principal, Depends(require_customer)],
    order_service: Annotated[OrderService, Depends(_get_order_service)],
) -> OrderDetailDTO:
    """Return detail of a single order owned by the authenticated customer.

    Both non-existent orders and orders belonging to another customer return
    the exact same public 404 payload to prevent IDOR enumeration.
    """
    order = await order_service.get_order_detail(principal, order_id)
    if order is None:
        trace_id = get_trace_id() or generate_trace_id()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "order_not_found",
                "trace_id": trace_id,
                "retryable": False,
            },
        )
    return order
