"""Independent PostgreSQL 16 fact verification for offline M1 evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ecommerce_customer_agent.auth.personas import DEMO_PERSONAS
from ecommerce_customer_agent.db.models.order import Order
from evals.runners.loader import DatasetManifest


class DatasetPreflightError(RuntimeError):
    """Raised when required PostgreSQL seed/scenario preconditions are not satisfied."""


@dataclass(frozen=True, slots=True)
class AuthoritativeItemFact:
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


@dataclass(frozen=True, slots=True)
class AuthoritativeOrderFact:
    scenario_key: str
    order_id: str
    owner_persona_id: str
    owner_user_id: str
    status: str
    total_amount: Decimal
    items: dict[str, AuthoritativeItemFact]


@dataclass(frozen=True, slots=True)
class PreflightFacts:
    orders_by_scenario: dict[str, AuthoritativeOrderFact]
    missing_order_ids: frozenset[str]


async def run_pg_preflight(
    session: AsyncSession,
    manifest: DatasetManifest,
) -> PreflightFacts:
    """Independently verify all scenario orders in PG and recompute Decimal totals."""
    orders_by_scenario: dict[str, AuthoritativeOrderFact] = {}
    missing_order_ids: set[str] = set()

    for scenario_key, binding in manifest.scenarios.items():
        row = (
            await session.execute(
                select(Order)
                .where(Order.order_id == binding.order_id)
                .options(selectinload(Order.items))
            )
        ).scalar_one_or_none()

        if binding.owner is None:
            if row is not None:
                raise DatasetPreflightError(
                    f"Scenario {scenario_key!r} expects missing order {binding.order_id}, "
                    "but row exists in PostgreSQL"
                )
            missing_order_ids.add(binding.order_id)
            continue

        persona = DEMO_PERSONAS.get(binding.owner)
        if persona is None:
            raise DatasetPreflightError(f"Unknown owner persona {binding.owner!r} in manifest")
        if row is None:
            raise DatasetPreflightError(
                f"Scenario {scenario_key!r} expects order {binding.order_id} in PostgreSQL"
            )
        if row.user_id != persona.user_id:
            raise DatasetPreflightError(
                f"Order {binding.order_id} owner mismatch: "
                f"db={row.user_id!r}, expected={persona.user_id!r}"
            )

        items_map: dict[str, AuthoritativeItemFact] = {}
        recomputed_total = Decimal("0.00")
        for item in row.items:
            line_total = (item.unit_price * item.quantity).quantize(Decimal("0.01"))
            recomputed_total += line_total
            items_map[item.order_item_id] = AuthoritativeItemFact(
                order_item_id=item.order_item_id,
                sku_id=item.sku_id,
                product_id=item.product_id,
                product_model=item.product_model_snapshot,
                product_name=item.product_name_snapshot,
                variant=item.variant_snapshot,
                quantity=item.quantity,
                unit_price=item.unit_price,
                line_total=line_total,
                is_activated=item.is_activated,
                is_opened=item.is_opened,
                requires_activation=item.requires_activation,
            )

        if recomputed_total != row.total_amount:
            raise DatasetPreflightError(
                f"Order {binding.order_id} DB total_amount {row.total_amount} != "
                f"recomputed line sum {recomputed_total}"
            )

        orders_by_scenario[scenario_key] = AuthoritativeOrderFact(
            scenario_key=scenario_key,
            order_id=row.order_id,
            owner_persona_id=binding.owner,
            owner_user_id=row.user_id,
            status=row.status,
            total_amount=recomputed_total,
            items=items_map,
        )

    return PreflightFacts(
        orders_by_scenario=orders_by_scenario,
        missing_order_ids=frozenset(missing_order_ids),
    )
