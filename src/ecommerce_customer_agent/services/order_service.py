"""Owner-scoped OrderService shared by REST endpoints and Agent tools."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field, SerializerFunctionWrapHandler, model_serializer

from ecommerce_customer_agent.auth.crypto import AddressCipher, AddressCipherError
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.order import Order, OrderItem
from ecommerce_customer_agent.db.models.shipment import Shipment
from ecommerce_customer_agent.db.repositories.orders import OrderRepository
from ecommerce_customer_agent.observability.masking import (
    REDACTED_ADDRESS,
    mask_address,
    mask_text,
)


class ShipmentTrackingDisabledError(RuntimeError):
    """Raised when shipment tracking is requested while the capability is disabled."""


class OrderCapabilities(BaseModel):
    """Enabled stage capabilities exposed on order read responses (SPEC §5.1)."""

    shipment: bool = False
    after_sales: bool = False
    approval: bool = False

    @classmethod
    def from_settings(cls, settings: Settings) -> OrderCapabilities:
        """Build unified stage capabilities from runtime settings."""
        return cls(
            shipment=settings.shipment_tracking_enabled,
            after_sales=False,
            approval=False,
        )


class ShipmentEventDTO(BaseModel):
    """Single sanitized logistics tracking event."""

    timestamp: str
    location: str
    status: str
    description: str


class ShipmentSummaryDTO(BaseModel):
    """Sanitized shipment summary attached to orders when shipment capability is enabled."""

    tracking_no: str
    carrier: str
    current_status: str
    timeline: list[ShipmentEventDTO] = Field(default_factory=list)
    updated_at: datetime


class ShipmentTrackingDTO(BaseModel):
    """Authoritative shipment tracking projection for a single customer-owned order."""

    order_id: str
    order_status: str
    shipped: bool
    tracking_no: str | None = None
    carrier: str | None = None
    current_status: str | None = None
    timeline: list[ShipmentEventDTO] = Field(default_factory=list)
    updated_at: datetime | None = None
    capabilities: OrderCapabilities = Field(default_factory=OrderCapabilities)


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
    """Sanitized order projection (no plaintext shipping address; stage-gated capabilities)."""

    order_id: str
    status: str
    total_amount: Decimal
    masked_shipping_address: str
    delivered_at: datetime | None = None
    created_at: datetime
    updated_at: datetime
    items: list[OrderItemDTO] = Field(default_factory=list)
    shipments: list[ShipmentSummaryDTO] | None = None
    capabilities: OrderCapabilities = Field(default_factory=OrderCapabilities)

    @model_serializer(mode="wrap")
    def _serialize_stage_gated_fields(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if not self.capabilities.shipment:
            data.pop("shipments", None)
        elif data.get("shipments") is None:
            data["shipments"] = []
        return data


class OrderService:
    """Shared authorization and projection service for customer orders and shipments."""

    def __init__(
        self,
        repository: OrderRepository,
        cipher: AddressCipher,
        *,
        shipment_tracking_enabled: bool = False,
    ) -> None:
        self._repository = repository
        self._cipher = cipher
        self._shipment_tracking_enabled = shipment_tracking_enabled

    @property
    def capabilities(self) -> OrderCapabilities:
        """Unified stage capabilities exposed by REST and Agent tool surfaces."""
        return OrderCapabilities(
            shipment=self._shipment_tracking_enabled,
            after_sales=False,
            approval=False,
        )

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

    @staticmethod
    def _map_timeline(raw_timeline: list[dict[str, Any]] | None) -> list[ShipmentEventDTO]:
        if not raw_timeline:
            return []
        events: list[ShipmentEventDTO] = []
        for entry in raw_timeline:
            if not isinstance(entry, dict):
                continue
            events.append(
                ShipmentEventDTO(
                    timestamp=mask_text(str(entry.get("timestamp", ""))),
                    location=mask_text(str(entry.get("location", ""))),
                    status=mask_text(str(entry.get("status", ""))),
                    description=mask_text(str(entry.get("description", ""))),
                )
            )
        return events

    def _map_shipment_summary(self, shipment: Shipment) -> ShipmentSummaryDTO:
        return ShipmentSummaryDTO(
            tracking_no=mask_text(shipment.tracking_no),
            carrier=mask_text(shipment.carrier),
            current_status=shipment.current_status,
            timeline=self._map_timeline(shipment.timeline),
            updated_at=shipment.updated_at,
        )

    def _map_order(self, order: Order) -> OrderDetailDTO:
        caps = self.capabilities
        base_kwargs: dict[str, Any] = {
            "order_id": order.order_id,
            "status": order.status,
            "total_amount": order.total_amount,
            "masked_shipping_address": self._mask_encrypted_address(order.shipping_address),
            "delivered_at": order.delivered_at,
            "created_at": order.created_at,
            "updated_at": order.updated_at,
            "items": [self._map_item(item) for item in order.items],
            "capabilities": caps,
        }
        if self._shipment_tracking_enabled:
            base_kwargs["shipments"] = (
                [self._map_shipment_summary(order.shipment)] if order.shipment is not None else []
            )
        return OrderDetailDTO(**base_kwargs)

    async def list_orders(self, principal: Principal) -> list[OrderDetailDTO]:
        """List all orders belonging to the authenticated customer."""
        if principal.role != "customer":
            raise PermissionError("Only customer principals may list personal orders")
        orders = await self._repository.list_by_user(
            user_id=principal.user_id,
            include_shipment=self._shipment_tracking_enabled,
        )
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
            include_shipment=self._shipment_tracking_enabled,
        )
        if order is None:
            return None
        return self._map_order(order)

    async def get_shipment_tracking(
        self,
        principal: Principal,
        order_id: str,
    ) -> ShipmentTrackingDTO | None:
        """Fetch owner-scoped shipment tracking for a single order.

        Returns ``None`` when the order does not exist or belongs to another customer.
        Never infers tracking events from ``orders.status`` when no shipment row exists.
        """
        if principal.role != "customer":
            raise PermissionError("Only customer principals may read personal shipment tracking")
        if not self._shipment_tracking_enabled:
            raise ShipmentTrackingDisabledError(
                "Shipment tracking capability is disabled in runtime configuration"
            )
        normalized_id = order_id.strip()
        if not normalized_id:
            return None
        order = await self._repository.get_by_id_for_user(
            user_id=principal.user_id,
            order_id=normalized_id,
            include_shipment=True,
        )
        if order is None:
            return None
        if order.shipment is None:
            return ShipmentTrackingDTO(
                order_id=order.order_id,
                order_status=order.status,
                shipped=False,
                tracking_no=None,
                carrier=None,
                current_status=None,
                timeline=[],
                updated_at=None,
                capabilities=self.capabilities,
            )
        summary = self._map_shipment_summary(order.shipment)
        return ShipmentTrackingDTO(
            order_id=order.order_id,
            order_status=order.status,
            shipped=True,
            tracking_no=summary.tracking_no,
            carrier=summary.carrier,
            current_status=summary.current_status,
            timeline=summary.timeline,
            updated_at=summary.updated_at,
            capabilities=self.capabilities,
        )
