"""Shared PR-01 fixtures and Shanghai calendar anchors for M3 tests and evals."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

SCOPE_DEMO_STORE = "demo-store"
SCOPE_OTHER_STORE = "vip-store"


def shanghai_delivered_at(
    reference_time: datetime,
    *,
    days_ago: int,
    hour: int = 10,
    minute: int = 0,
) -> datetime:
    """Compute a UTC timestamp corresponding to ``days_ago`` in Asia/Shanghai."""
    ref_shanghai = reference_time.astimezone(SHANGHAI_TZ)
    target_date = ref_shanghai.date() - timedelta(days=days_ago)
    local_dt = datetime(
        target_date.year,
        target_date.month,
        target_date.day,
        hour,
        minute,
        0,
        tzinfo=SHANGHAI_TZ,
    )
    return local_dt.astimezone(UTC)


def shanghai_anniversary_delivered_at(
    reference_time: datetime,
    *,
    extra_days_ago: int = 0,
    hour: int = 10,
    minute: int = 0,
) -> datetime:
    """Compute a UTC timestamp 1 calendar year (plus optional extra days) before reference_time."""
    ref_shanghai = reference_time.astimezone(SHANGHAI_TZ)
    try:
        anniv_date = ref_shanghai.date().replace(year=ref_shanghai.year - 1)
    except ValueError:
        # Feb 29 -> Feb 28 in non-leap prior year
        anniv_date = ref_shanghai.date().replace(year=ref_shanghai.year - 1, day=28)
    target_date = anniv_date - timedelta(days=extra_days_ago)
    local_dt = datetime(
        target_date.year,
        target_date.month,
        target_date.day,
        hour,
        minute,
        0,
        tzinfo=SHANGHAI_TZ,
    )
    return local_dt.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class M3ScenarioHandles:
    """Stable identifiers for M3 synthetic scenarios created relative to ``reference_time``."""

    reference_time: datetime
    # Baseline M1 dual-device order (Customer A)
    dual_device_order_id: str = "ORD-1002"
    dual_device_activated_item_id: str = "ITEM-1002-1"
    dual_device_unactivated_item_id: str = "ITEM-1002-2"
    # Low-price activation control (Customer A, <= 500.00 so R1 never triggers)
    low_price_activation_order_id: str = "ORD-M3-LOW-ACT"
    low_price_activated_item_id: str = "ITEM-M3-LOW-ACT-1"
    low_price_opened_unactivated_item_id: str = "ITEM-M3-LOW-ACT-2"
    # Single-rule R1 boundary (Customer A, delivered D2, unactivated)
    r1_boundary_order_id: str = "ORD-M3-R1-BOUNDARY"
    r1_below_item_id: str = "ITEM-M3-R1-500"
    r1_above_item_id: str = "ITEM-M3-R1-50001"
    # Single-rule date boundaries (Customer A, low-price unactivated)
    d7_order_id: str = "ORD-M3-D7"
    d7_item_id: str = "ITEM-M3-D7"
    d8_order_id: str = "ORD-M3-D8"
    d8_item_id: str = "ITEM-M3-D8"
    d15_order_id: str = "ORD-M3-D15"
    d15_item_id: str = "ITEM-M3-D15"
    d16_order_id: str = "ORD-M3-D16"
    d16_item_id: str = "ITEM-M3-D16"
    warranty_ok_order_id: str = "ORD-M3-WARRANTY-OK"
    warranty_ok_item_id: str = "ITEM-M3-WARRANTY-OK"
    warranty_exp_order_id: str = "ORD-M3-WARRANTY-EXP"
    warranty_exp_item_id: str = "ITEM-M3-WARRANTY-EXP"
    # Same-customer cross-order R4 scenario (Customer A)
    r4_history_order_id: str = "ORD-M3-R4-HIST"
    r4_history_item_id: str = "ITEM-M3-R4-HIST"
    r4_history_ticket_id: str = "TKT-M3-R4-HIST-1"
    r4_concurrent_order_1_id: str = "ORD-M3-R4-CONC-1"
    r4_concurrent_item_1_id: str = "ITEM-M3-R4-CONC-1"
    r4_concurrent_order_2_id: str = "ORD-M3-R4-CONC-2"
    r4_concurrent_item_2_id: str = "ITEM-M3-R4-CONC-2"
    # Combined-rule scenario (Customer A: R1 + R2 + R3 + R4)
    combo_order_id: str = "ORD-M3-COMBO"
    combo_item_id: str = "ITEM-M3-COMBO"
    # Cross-customer same model (Customer B owning NOVA-X1-PRO)
    other_customer_same_model_order_id: str = "ORD-M3-B-SAME-MODEL"
    other_customer_same_model_item_id: str = "ITEM-M3-B-X1"
    # Distinct review scopes
    primary_review_scope: str = SCOPE_DEMO_STORE
    secondary_review_scope: str = SCOPE_OTHER_STORE
