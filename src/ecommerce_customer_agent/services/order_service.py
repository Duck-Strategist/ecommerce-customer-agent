"""Owner-scoped OrderService shared by REST endpoints and Agent tools."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, Field

from ecommerce_customer_agent.auth.crypto import AddressCipher, AddressCipherError
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.db.models.order import Order, OrderItem
from ecommerce_customer_agent.db.repositories.orders import OrderRepository
from ecommerce_customer_agent.observability.masking import REDACTED_ADDRESS, mask_address


class OrderCapabilities(BaseModel):
    """Enabled stage capabilities exposed on order read responses (SPEC §5.1)."""

    shipment: bool = False
    after_sales: bool = False
    approval: bool = False


class OrderItemDTO(BaseModel):
    """Sanitized order line item projection."""

    order_item_id: str
    sku_id: str
    product_id: str
    product_model: str
    product_name: str
    variant: str
    quantity: int
    unit_price: Decimal
    line_total: Decimal
    is_activated: bool
    is_opened: bool
    requires_activation: bool


class OrderDetailDTO(BaseModel):
    """Sanitized order projection (no plaintext shipping address; M1 capabilities)."""

    order_id: str
    status: str
    total_amount: Decimal
    masked_shipping_address: str
    delivered_at: datetime | None = None
    created_at: datetime
    updated_at: datetime
    items: list[OrderItemDTO] = Field(default_factory=list)
    capabilities: OrderCapabilities = Field(default_factory=OrderCapabilities)


class OrderService:
    """Shared authorization and projection service for customer orders."""

    def __init__(self, repository: OrderRepository, cipher: AddressCipher) -> None:
        self._repository = repository
        self._cipher = cipher

    def _mask_encrypted_address(self, encrypted_value: str) -> str:
        try:
            plaintext = self._cipher.decrypt(encrypted_value)
        except AddressCipherError:
            return REDACTED_ADDRESS
        return mask_address(plaintext)

    @staticmethod
    def _map_item(item: OrderItem) -> OrderItemDTO:
        return OrderItemDTO(
            order_item_id=item.order_item_id,
            sku_id=item.sku_id,
            product_id=item.product_id,
            product_model=item.product_model_snapshot,
            product_name=item.product_name_snapshot,
            variant=item.variant_snapshot,
            quantity=item.quantity,
            unit_price=item.unit_price,
            line_total=(item.unit_price * item.quantity).quantize(Decimal("0.01")),
            is_activated=item.is_activated,
            is_opened=item.is_opened,
            requires_activation=item.requires_activation,
        )

    def _map_order(self, order: Order) -> OrderDetailDTO:
        return OrderDetailDTO(
            order_id=order.order_id,
            status=order.status,
            total_amount=order.total_amount,
            masked_shipping_address=self._mask_encrypted_address(order.shipping_address),
            delivered_at=order.delivered_at,
            created_at=order.created_at,
            updated_at=order.updated_at,
            items=[self._map_item(item) for item in order.items],
            capabilities=OrderCapabilities(),
        )

    async def list_orders(self, principal: Principal) -> list[OrderDetailDTO]:
        """List all orders belonging to the authenticated customer."""
        if principal.role != "customer":
            raise PermissionError("Only customer principals may list personal orders")
        orders = await self._repository.list_by_user(user_id=principal.user_id)
        return [self._map_order(order) for order in orders]

    async def get_order_detail(
        self,
        principal: Principal,
        order_id: str,
    ) -> OrderDetailDTO | None:
        """Fetch a single order owned by ``principal`` or return ``None``."""
        if principal.role != "customer":
            raise PermissionError("Only customer principals may read personal orders")
        normalized_id = order_id.strip()
        if not normalized_id:
            return None
        order = await self._repository.get_by_id_for_user(
            user_id=principal.user_id,
            order_id=normalized_id,
        )
        if order is None:
            return None
        return self._map_order(order)
