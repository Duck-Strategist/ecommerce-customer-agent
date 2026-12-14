"""Append-only, scenario-scoped M3 fixtures. Caller owns the transaction."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.db.m3_scenarios import (
    SHANGHAI_TZ,
    M3ScenarioHandles,
    shanghai_anniversary_delivered_at,
    shanghai_delivered_at,
)
from ecommerce_customer_agent.db.models.after_sales import AfterSalesTicket
from ecommerce_customer_agent.db.models.conversation import Conversation
from ecommerce_customer_agent.db.models.handoff import HandoffTicket
from ecommerce_customer_agent.db.models.order import Order, OrderItem, ProductSku
from ecommerce_customer_agent.db.models.user import User
from ecommerce_customer_agent.db.seed import SEED_PRODUCTS, SEED_SKUS

VERSION = "seed-m3-v1"
A, B = "USER-A", "USER-B"
CASE, BUDS, PHONE = "SKU-CASE-X1-BLK", "SKU-BUDS2-WHT", "SKU-X1-256-BLK"
SKUS = {s.sku_id: s for s in SEED_SKUS}
PRODUCTS = {p.product_id: p for p in SEED_PRODUCTS}


@dataclass(frozen=True)
class Line:
    item: str
    price: str = "299.00"
    sku: str = CASE
    opened: bool = False
    activated: bool = False
    quantity: int = 1


@dataclass(frozen=True)
class Sample:
    key: str
    owner: str
    order: str
    lines: tuple[Line, ...]
    days: int | None = 3
    status: str = "delivered"
    history: str = ""
    kind: str = "return_refund"
    age: int = 1


def catalog() -> dict[str, Sample]:
    """Stable keys and relative dates. No current action or expected decision is seeded."""
    h = M3ScenarioHandles(datetime(2026, 12, 1, tzinfo=UTC))
    rows = [
        Sample(
            "activation",
            A,
            h.low_price_activation_order_id,
            (
                Line(h.low_price_activated_item_id, "399.00", BUDS, True, True),
                Line(h.low_price_opened_unactivated_item_id, "399.00", BUDS, True),
            ),
        ),
        Sample(
            "amount",
            A,
            h.r1_boundary_order_id,
            (
                Line(h.r1_below_item_id, "500.00", BUDS),
                Line(h.r1_above_item_id, "500.01", BUDS),
                Line("ITEM-M3-R1-49999", "499.99", BUDS),
            ),
            2,
        ),
        Sample(
            "combo", A, h.combo_order_id, (Line(h.combo_item_id, "4299.00", PHONE, True, True),), 8
        ),
        Sample(
            "foreign",
            B,
            h.other_customer_same_model_order_id,
            (Line(h.other_customer_same_model_item_id, "4299.00", PHONE),),
        ),
        Sample("pair1", A, h.r4_concurrent_order_1_id, (Line(h.r4_concurrent_item_1_id),), 2),
        Sample("pair2", A, h.r4_concurrent_order_2_id, (Line(h.r4_concurrent_item_2_id),), 2),
        Sample("batch", A, "ORD-M3-BATCH", (Line("ITEM-M3-BATCH", "149.00", quantity=3),)),
    ]
    for key, days in (
        ("d0", 0),
        ("d7", 7),
        ("d8", 8),
        ("d15", 15),
        ("d16", 16),
        ("warranty-ok", 365),
        ("warranty-exp", 366),
        ("missing", None),
        ("future", -1),
    ):
        rows.append(
            Sample(key, A, "ORD-M3-" + key.upper(), (Line("ITEM-M3-" + key.upper()),), days)
        )
    for status in ("pending", "paid", "shipped", "completed", "cancelled"):
        rows.append(
            Sample(
                status,
                A,
                "ORD-M3-" + status.upper(),
                (Line("ITEM-M3-" + status.upper()),),
                2 if status == "completed" else None,
                status,
            )
        )
    for state in (
        "completed",
        "failed",
        "cancelled",
        "rejected",
        "processing",
        "exchange",
        "warranty",
    ):
        key = "prior-" + state
        kind = state if state in {"exchange", "warranty"} else "return_refund"
        rows.append(
            Sample(
                key,
                A,
                "ORD-M3-" + state.upper() + "-OLD",
                (Line("ITEM-M3-" + state.upper() + "-OLD"),),
                3,
                "delivered",
                state if kind == "return_refund" else "completed",
                kind,
            )
        )
    # One shared series for the 0/1/2/3-prior controls. The fourth row is outside 720 h.
    for idx, (age, state) in enumerate(
        ((10, "completed"), (6, "failed"), (2, "rejected"), (31, "completed"))
    ):
        key = "hist" + str(idx + 1)
        rows.append(
            Sample(
                key,
                A,
                h.r4_history_order_id if not idx else "ORD-M3-" + key.upper(),
                (Line(h.r4_history_item_id if not idx else "ITEM-M3-" + key.upper()),),
                age + 2,
                "delivered",
                state,
                age=age,
            )
        )
    # Other owners with the same product and independent refund histories.
    for n in range(6):
        for j, age in enumerate((2, 14, 35)):
            tag = f"CTRL-{n}-{j}"
            rows.append(
                Sample(
                    tag.lower(),
                    f"USER-M3-{n}",
                    "ORD-M3-" + tag,
                    (Line("ITEM-M3-" + tag), Line("ITEM-M3-" + tag + "-B", "399.00", BUDS)),
                    age + 1,
                    "delivered",
                    ("completed", "failed", "cancelled")[j],
                    age=age,
                )
            )
    return {row.key: row for row in rows}


SAMPLES = catalog()
GROUPS = {
    "r4-one": ("pair1", "pair2", "hist1", "hist4", "ctrl-0-0"),
    "r4-two": ("pair1", "hist1", "hist2", "hist4", "ctrl-0-0"),
    "r4-three": ("pair1", "hist1", "hist2", "hist3", "hist4"),
    "combined": ("combo", "hist1", "hist2"),
    "switch": ("d7", "paid", "d15"),
    "snapshot": ("prior-exchange", "ctrl-0-0"),
    "empty": (),
    "library": tuple(SAMPLES),
}


def scenarios(key: str) -> list[Sample]:
    """Expand one case, never implicitly combine unrelated histories."""
    return [SAMPLES[k] for k in GROUPS.get(key, (key,))]


def delivery(row: Sample, anchor: datetime) -> datetime | None:
    if row.days is None:
        return None
    if row.key.startswith("warranty-"):
        # A Feb 29 delivery expires after Feb 28 of the following year.
        day = anchor.astimezone(SHANGHAI_TZ).date()
        target = day - timedelta(days=int(row.key == "warranty-exp"))
        if (target.month, target.day) == (2, 28):
            march = target.replace(year=target.year - 1, month=3, day=1)
            return shanghai_delivered_at(anchor, days_ago=(day - march).days + 1)
        if (day.month, day.day) == (2, 29) and row.key == "warranty-ok":
            # No prior-year anniversary falls on this day. Use the nearest valid one.
            return shanghai_delivered_at(anchor, days_ago=365)
        return shanghai_anniversary_delivered_at(
            anchor, extra_days_ago=int(row.key == "warranty-exp")
        )
    return shanghai_delivered_at(anchor, days_ago=row.days, hour=0)


async def _ensure(
    session: AsyncSession, model: Any, pk: str, values: dict[str, Any], cipher: AddressCipher
) -> None:
    """Insert once. Verify all supplied fields, comparing encrypted data after decryption."""
    col = getattr(model, pk)
    result = await session.scalar(
        insert(model).values(**values).on_conflict_do_nothing(index_elements=[col]).returning(col)
    )
    if result is not None:
        return
    saved = (
        (await session.execute(select(model.__table__).where(col == values[pk]))).mappings().one()
    )
    for field, expected in values.items():
        actual = saved[field]
        if field in {"shipping_address", "default_address"}:
            actual, expected = cipher.decrypt(actual), cipher.decrypt(expected)
        if actual != expected:
            raise ValueError("M3 fixture conflict: " + model.__tablename__ + "." + field)


async def _history(
    session: AsyncSession, cipher: AddressCipher, row: Sample, anchor: datetime
) -> None:
    line = row.lines[0]
    created = anchor - timedelta(days=row.age)
    nonrefund = row.kind in {"exchange", "warranty"}
    await _ensure(
        session,
        AfterSalesTicket,
        "ticket_id",
        dict(
            ticket_id="TKT-M3-" + row.key,
            order_id=row.order,
            order_item_id=line.item,
            user_id=row.owner,
            action_id="ACT-M3-" + row.key,
            idempotency_key="HIST-M3-" + row.key,
            ticket_type=row.kind,
            status=row.history,
            refund_amount=Decimal("0.00") if nonrefund else Decimal(line.price),
            reason="历史质量问题" if nonrefund else "历史退货",
            reason_code="quality" if nonrefund else "normal",
            outcome_reason=None if row.history == "processing" else row.history,
            created_at=created,
            updated_at=created,
        ),
        cipher,
    )


async def _handoffs(session: AsyncSession, cipher: AddressCipher, anchor: datetime) -> None:
    for n, age in enumerate((5, 91, 89, 95, 12, 100)):
        owner = A if n < 2 else f"USER-M3-{n}"
        created = anchor - timedelta(days=age)
        ids = dict(
            user_id=owner,
            conversation_id=f"CONV-M3-H-{n}",
            thread_id=f"TH-M3-H-{n}",
            created_at=created,
            updated_at=created,
        )
        await _ensure(
            session,
            Conversation,
            "conversation_id",
            dict(**ids, status="closed", active_pending_approval_id=None),
            cipher,
        )
        await _ensure(
            session,
            HandoffTicket,
            "handoff_id",
            dict(
                **ids,
                handoff_id=f"HO-M3-{n}",
                source_client_message_id=f"m3-history-{n}",
                review_scope="demo-store" if n < 2 else "vip-store",
                trigger_reason="user_request",
                status="resolved",
                structured_summary=dict(
                    customer_intent="咨询人工服务",
                    related_order_ids=[],
                    related_item_ids=[],
                    actions_taken=["人工跟进"],
                    blocking_reason="顾客要求人工",
                    sentiment_level="neutral",
                    suggested_next_step="已处理",
                ),
            ),
            cipher,
        )


async def seed_m3(
    session: AsyncSession,
    cipher: AddressCipher,
    scenario: str,
    *,
    database: str,
    anchor: datetime | None = None,
) -> datetime:
    """Load into an already migrated isolated M1-seeded PG database in caller's transaction."""
    if (
        not database.endswith("_test")
        or await session.scalar(select(func.current_database())) != database
    ):
        raise ValueError("M3 requires a matching isolated test database")
    rows = scenarios(scenario)
    for table in (
        "after_sales_tickets",
        "risk_assessments",
        "approval_requests",
        "approval_decisions",
        "handoff_tickets",
    ):
        if not await session.scalar(
            text("SELECT to_regclass(:name) IS NOT NULL"), {"name": "public." + table}
        ):
            raise ValueError("M3 migration missing")
    if anchor is None:
        anchor = (await session.execute(select(func.clock_timestamp()))).scalar_one()
    if anchor is None or anchor.tzinfo is None:
        raise ValueError("Timezone-aware reference required")
    anchor = anchor.astimezone(UTC)
    if not {A, B}.issubset(await session.scalars(select(User.user_id))):
        raise ValueError("M1 customers missing")
    mapping = {
        sku: product
        for sku, product in await session.execute(select(ProductSku.sku_id, ProductSku.product_id))
    }
    if any(mapping.get(k) != SKUS[k].product_id for k in (CASE, PHONE, BUDS)):
        raise ValueError("M1 SKU mismatch")
    # Refuse mixed runs even when other histories reference unrelated orders.
    expected = {r.order for r in rows}
    existing = set(
        await session.scalars(select(Order.order_id).where(Order.order_id.like("ORD-M3-%")))
    )
    if existing - expected:
        raise ValueError("Use a clean database per scenario")
    ticket_ids = {"TKT-M3-" + r.key for r in rows if r.history}
    if set(await session.scalars(select(AfterSalesTicket.ticket_id))) - ticket_ids:
        raise ValueError("Unexpected prior tickets")
    allowed_handoffs = (
        {f"HO-M3-{n}" for n in range(6)} if scenario in {"snapshot", "library"} else set()
    )
    if set(await session.scalars(select(HandoffTicket.handoff_id))) - allowed_handoffs:
        raise ValueError("Unexpected prior handoffs")
    owners = {r.owner for r in rows} - {A, B}
    if scenario in {"snapshot", "library"}:
        owners.update(f"USER-M3-{n}" for n in range(2, 6))
    for owner in sorted(owners):
        await _ensure(
            session,
            User,
            "user_id",
            dict(
                user_id=owner,
                tier="standard",
                name="合成对照顾客",
                default_address=cipher.encrypt("合成收货点" + owner),
                created_at=anchor - timedelta(days=400),
            ),
            cipher,
        )
    for r in rows:
        delivered = delivery(r, anchor)
        created = min(delivered or anchor, anchor) - timedelta(days=2)
        total = sum(Decimal(line.price) * line.quantity for line in r.lines)
        await _ensure(
            session,
            Order,
            "order_id",
            dict(
                order_id=r.order,
                user_id=r.owner,
                status=r.status,
                total_amount=total,
                shipping_address=cipher.encrypt("合成收货点" + r.owner),
                delivered_at=delivered,
                created_at=created,
                updated_at=created,
            ),
            cipher,
        )
        for line in r.lines:
            sku = SKUS[line.sku]
            product = PRODUCTS[sku.product_id]
            await _ensure(
                session,
                OrderItem,
                "order_item_id",
                dict(
                    order_item_id=line.item,
                    order_id=r.order,
                    sku_id=line.sku,
                    product_id=sku.product_id,
                    product_model_snapshot=product.model_code,
                    product_name_snapshot=product.name,
                    variant_snapshot=sku.variant_name,
                    quantity=line.quantity,
                    unit_price=Decimal(line.price),
                    requires_activation=line.sku != CASE,
                    is_activated=line.activated,
                    is_opened=line.opened,
                    created_at=created,
                ),
                cipher,
            )
        if r.history:
            await _history(session, cipher, r, anchor)
    if scenario in {"snapshot", "library"}:
        await _handoffs(session, cipher, anchor)
    item_ids = set(
        await session.scalars(
            select(OrderItem.order_item_id).where(OrderItem.order_id.in_(expected))
        )
    )
    if item_ids != {line.item for row in rows for line in row.lines}:
        raise ValueError("Unexpected fixture items")
    return anchor
