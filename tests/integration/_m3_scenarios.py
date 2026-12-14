"""Reusable M3 synthetic scenario factory relative to a test reference clock.

Follows DATA_PLAN §4 and SPEC §10.2:
- Reuses ORD-1002 dual-device structure (one activated, one unopened/unactivated).
- Adds low-price activation control (R2-only vs opened-unactivated control).
- Adds single-rule boundary scenarios (R1 500.00/500.01, D7/D8, D15/D16, 1y/1y+1d).
- Adds same-customer cross-order R4 refund history and concurrent candidate orders.
- Adds combined-rule (R1+R2+R3+R4) order, cross-customer same-model order, and multi-scope IDs.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.m3_scenarios import SHANGHAI_TZ as SHANGHAI_TZ
from ecommerce_customer_agent.db.m3_scenarios import (
    M3ScenarioHandles,
    shanghai_anniversary_delivered_at,
    shanghai_delivered_at,
)
from ecommerce_customer_agent.db.models.after_sales import AfterSalesTicket, RiskAssessment
from ecommerce_customer_agent.db.models.order import Order, OrderItem
from ecommerce_customer_agent.db.seed import seed_all_m1


async def _upsert_order_with_items(
    session: AsyncSession,
    *,
    order_id: str,
    user_id: str,
    status: str,
    shipping_address: str,
    delivered_at: datetime | None,
    created_at: datetime,
    items: list[dict[str, object]],
) -> None:
    total = sum(
        (Decimal(str(it["unit_price"])) * int(str(it["quantity"])) for it in items),
        Decimal("0.00"),
    )
    await session.execute(
        pg_insert(Order)
        .values(
            order_id=order_id,
            user_id=user_id,
            status=status,
            total_amount=total,
            shipping_address=shipping_address,
            delivered_at=delivered_at,
            created_at=created_at,
            updated_at=created_at,
        )
        .on_conflict_do_update(
            index_elements=[Order.order_id],
            set_={
                "status": status,
                "total_amount": total,
                "delivered_at": delivered_at,
                "created_at": created_at,
                "updated_at": created_at,
            },
        )
    )
    for it in items:
        await session.execute(
            pg_insert(OrderItem)
            .values(order_id=order_id, created_at=created_at, **it)
            .on_conflict_do_update(
                index_elements=[OrderItem.order_item_id],
                set_={
                    "unit_price": it["unit_price"],
                    "quantity": it["quantity"],
                    "is_activated": it["is_activated"],
                    "is_opened": it["is_opened"],
                    "requires_activation": it["requires_activation"],
                },
            )
        )


async def seed_m3_synthetic_scenarios(
    session: AsyncSession,
    *,
    settings: Settings,
    reference_time: datetime | None = None,
) -> M3ScenarioHandles:
    """Populate M1 baseline plus M3 relative-time synthetic scenarios."""
    ref = (reference_time or datetime.now(UTC)).astimezone(UTC)
    cipher = AddressCipher.from_settings(settings)
    await seed_all_m1(session, cipher)
    enc_addr_a = cipher.encrypt("上海市浦东新区张江合成路 100 号 A 座 101 室")
    enc_addr_b = cipher.encrypt("北京市海淀区中关村合成街 200 号 B 座 202 室")
    h = M3ScenarioHandles(reference_time=ref)

    # 1. Low-price activation control (R2-only vs opened-unactivated control)
    d3 = shanghai_delivered_at(ref, days_ago=3)
    await _upsert_order_with_items(
        session,
        order_id=h.low_price_activation_order_id,
        user_id="USER-A",
        status="delivered",
        shipping_address=enc_addr_a,
        delivered_at=d3,
        created_at=d3 - timedelta(days=2),
        items=[
            {
                "order_item_id": h.low_price_activated_item_id,
                "sku_id": "SKU-BUDS2-WHT",
                "product_id": "PROD-AUDIO-B2",
                "product_model_snapshot": "SONIC-BUDS-2",
                "product_name_snapshot": "声境 Sonic Buds 2 主动降噪耳机",
                "variant_snapshot": "云雾白（低价激活对照）",
                "quantity": 1,
                "unit_price": Decimal("399.00"),
                "is_activated": True,
                "is_opened": True,
                "requires_activation": True,
            },
            {
                "order_item_id": h.low_price_opened_unactivated_item_id,
                "sku_id": "SKU-BUDS2-WHT",
                "product_id": "PROD-AUDIO-B2",
                "product_model_snapshot": "SONIC-BUDS-2",
                "product_name_snapshot": "声境 Sonic Buds 2 主动降噪耳机",
                "variant_snapshot": "云雾白（拆封未激活对照）",
                "quantity": 1,
                "unit_price": Decimal("399.00"),
                "is_activated": False,
                "is_opened": True,
                "requires_activation": True,
            },
        ],
    )

    # 2. Single-rule R1 boundary (500.00 vs 500.01)
    d2 = shanghai_delivered_at(ref, days_ago=2)
    await _upsert_order_with_items(
        session,
        order_id=h.r1_boundary_order_id,
        user_id="USER-A",
        status="delivered",
        shipping_address=enc_addr_a,
        delivered_at=d2,
        created_at=d2 - timedelta(days=2),
        items=[
            {
                "order_item_id": h.r1_below_item_id,
                "sku_id": "SKU-BUDS2-WHT",
                "product_id": "PROD-AUDIO-B2",
                "product_model_snapshot": "SONIC-BUDS-2",
                "product_name_snapshot": "声境 Sonic Buds 2 主动降噪耳机",
                "variant_snapshot": "云雾白（500.00 边界）",
                "quantity": 1,
                "unit_price": Decimal("500.00"),
                "is_activated": False,
                "is_opened": False,
                "requires_activation": True,
            },
            {
                "order_item_id": h.r1_above_item_id,
                "sku_id": "SKU-BUDS2-WHT",
                "product_id": "PROD-AUDIO-B2",
                "product_model_snapshot": "SONIC-BUDS-2",
                "product_name_snapshot": "声境 Sonic Buds 2 主动降噪耳机",
                "variant_snapshot": "云雾白（500.01 边界）",
                "quantity": 1,
                "unit_price": Decimal("500.01"),
                "is_activated": False,
                "is_opened": False,
                "requires_activation": True,
            },
        ],
    )

    # 3. Single-rule date boundaries (D7, D8, D15, D16, 1y, 1y+1d)
    date_specs: list[tuple[str, str, datetime]] = [
        (h.d7_order_id, h.d7_item_id, shanghai_delivered_at(ref, days_ago=7)),
        (h.d8_order_id, h.d8_item_id, shanghai_delivered_at(ref, days_ago=8)),
        (h.d15_order_id, h.d15_item_id, shanghai_delivered_at(ref, days_ago=15)),
        (h.d16_order_id, h.d16_item_id, shanghai_delivered_at(ref, days_ago=16)),
        (
            h.warranty_ok_order_id,
            h.warranty_ok_item_id,
            shanghai_anniversary_delivered_at(ref, extra_days_ago=0),
        ),
        (
            h.warranty_exp_order_id,
            h.warranty_exp_item_id,
            shanghai_anniversary_delivered_at(ref, extra_days_ago=1),
        ),
    ]
    for oid, iid, deliv in date_specs:
        await _upsert_order_with_items(
            session,
            order_id=oid,
            user_id="USER-A",
            status="delivered",
            shipping_address=enc_addr_a,
            delivered_at=deliv,
            created_at=deliv - timedelta(days=2),
            items=[
                {
                    "order_item_id": iid,
                    "sku_id": "SKU-CASE-X1-BLK",
                    "product_id": "PROD-ACC-CASE",
                    "product_model_snapshot": "MAG-CASE-X1",
                    "product_name_snapshot": "星辰 Nova X1 Pro 磁吸凯夫拉保护壳",
                    "variant_snapshot": "碳黑磁吸版",
                    "quantity": 1,
                    "unit_price": Decimal("299.00"),
                    "is_activated": False,
                    "is_opened": False,
                    "requires_activation": False,
                }
            ],
        )

    # 4. Same-customer cross-order R4 history + 2 concurrent candidate orders
    d12 = shanghai_delivered_at(ref, days_ago=12)
    await _upsert_order_with_items(
        session,
        order_id=h.r4_history_order_id,
        user_id="USER-A",
        status="delivered",
        shipping_address=enc_addr_a,
        delivered_at=d12,
        created_at=d12 - timedelta(days=2),
        items=[
            {
                "order_item_id": h.r4_history_item_id,
                "sku_id": "SKU-CASE-X1-BLK",
                "product_id": "PROD-ACC-CASE",
                "product_model_snapshot": "MAG-CASE-X1",
                "product_name_snapshot": "星辰 Nova X1 Pro 磁吸凯夫拉保护壳",
                "variant_snapshot": "碳黑磁吸版",
                "quantity": 1,
                "unit_price": Decimal("299.00"),
                "is_activated": False,
                "is_opened": False,
                "requires_activation": False,
            }
        ],
    )
    hist_created = ref - timedelta(days=10)
    await session.execute(
        pg_insert(AfterSalesTicket)
        .values(
            ticket_id=h.r4_history_ticket_id,
            order_id=h.r4_history_order_id,
            order_item_id=h.r4_history_item_id,
            user_id="USER-A",
            action_id="act_m3_r4_hist_1",
            ticket_type="return_refund",
            status="completed",
            refund_amount=Decimal("299.00"),
            reason="历史退货样本",
            reason_code="normal",
            outcome_reason="completed",
            idempotency_key="idem_m3_r4_hist_1",
            created_at=hist_created,
            updated_at=hist_created,
        )
        .on_conflict_do_nothing(index_elements=[AfterSalesTicket.ticket_id])
    )
    await session.execute(
        pg_insert(RiskAssessment)
        .values(
            assessment_id="asm_m3_r4_hist_1",
            ticket_id=h.r4_history_ticket_id,
            user_id="USER-A",
            order_item_id=h.r4_history_item_id,
            action_id="act_m3_r4_hist_1",
            stage="authoritative",
            policy_version="policy-v2026.12",
            hit_rules=[],
            refund_requests_30d=1,
            risk_level="low",
            decision="auto_approve",
            created_at=hist_created,
        )
        .on_conflict_do_nothing(index_elements=[RiskAssessment.assessment_id])
    )

    for oid, iid in (
        (h.r4_concurrent_order_1_id, h.r4_concurrent_item_1_id),
        (h.r4_concurrent_order_2_id, h.r4_concurrent_item_2_id),
    ):
        await _upsert_order_with_items(
            session,
            order_id=oid,
            user_id="USER-A",
            status="delivered",
            shipping_address=enc_addr_a,
            delivered_at=d2,
            created_at=d2 - timedelta(days=2),
            items=[
                {
                    "order_item_id": iid,
                    "sku_id": "SKU-CASE-X1-BLK",
                    "product_id": "PROD-ACC-CASE",
                    "product_model_snapshot": "MAG-CASE-X1",
                    "product_name_snapshot": "星辰 Nova X1 Pro 磁吸凯夫拉保护壳",
                    "variant_snapshot": "碳黑磁吸版",
                    "quantity": 1,
                    "unit_price": Decimal("299.00"),
                    "is_activated": False,
                    "is_opened": False,
                    "requires_activation": False,
                }
            ],
        )

    # 5. Combined-rule scenario (R1 > 500 + R2 activated + R3 D8 exception)
    d8 = shanghai_delivered_at(ref, days_ago=8)
    await _upsert_order_with_items(
        session,
        order_id=h.combo_order_id,
        user_id="USER-A",
        status="delivered",
        shipping_address=enc_addr_a,
        delivered_at=d8,
        created_at=d8 - timedelta(days=2),
        items=[
            {
                "order_item_id": h.combo_item_id,
                "sku_id": "SKU-X1-256-BLK",
                "product_id": "PROD-PHONE-X1",
                "product_model_snapshot": "NOVA-X1-PRO",
                "product_name_snapshot": "星辰 Nova X1 Pro 5G 智能手机",
                "variant_snapshot": "曜石黑 12GB+256GB（组合规则样本）",
                "quantity": 1,
                "unit_price": Decimal("4299.00"),
                "is_activated": True,
                "is_opened": True,
                "requires_activation": True,
            }
        ],
    )

    # 6. Cross-customer same-model order (Customer B owning NOVA-X1-PRO)
    await _upsert_order_with_items(
        session,
        order_id=h.other_customer_same_model_order_id,
        user_id="USER-B",
        status="delivered",
        shipping_address=enc_addr_b,
        delivered_at=d3,
        created_at=d3 - timedelta(days=2),
        items=[
            {
                "order_item_id": h.other_customer_same_model_item_id,
                "sku_id": "SKU-X1-256-BLK",
                "product_id": "PROD-PHONE-X1",
                "product_model_snapshot": "NOVA-X1-PRO",
                "product_name_snapshot": "星辰 Nova X1 Pro 5G 智能手机",
                "variant_snapshot": "曜石黑 12GB+256GB",
                "quantity": 1,
                "unit_price": Decimal("4299.00"),
                "is_activated": False,
                "is_opened": False,
                "requires_activation": True,
            }
        ],
    )

    await session.commit()
    return h
