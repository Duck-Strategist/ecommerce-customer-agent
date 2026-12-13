"""Unit tests for M2 PR-01 owner-scoped customer context snapshots and disambiguation."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.db.repositories.products import (
    CustomerContextRepository,
    CustomerProfileRow,
    PurchasedItemRow,
)
from ecommerce_customer_agent.services.context_snapshot import (
    ContextSnapshotService,
    resolve_target_model,
)


class _FakeCustomerContextRepository(CustomerContextRepository):
    def __init__(
        self,
        profiles: dict[str, CustomerProfileRow],
        items_by_user: dict[str, list[PurchasedItemRow]],
    ) -> None:
        self._profiles = profiles
        self._items_by_user = items_by_user
        self.profile_calls = 0
        self.items_calls = 0

    async def get_user_profile(self, *, user_id: str) -> CustomerProfileRow | None:
        self.profile_calls += 1
        return self._profiles.get(user_id)

    async def list_purchased_items_for_user(self, *, user_id: str) -> list[PurchasedItemRow]:
        self.items_calls += 1
        return list(self._items_by_user.get(user_id, []))


def _make_fake_repo() -> _FakeCustomerContextRepository:
    t1 = datetime(2026, 12, 10, 8, 30, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 2, 6, 0, 0, tzinfo=UTC)
    t3 = datetime(2026, 12, 9, 14, 15, 0, tzinfo=UTC)
    return _FakeCustomerContextRepository(
        profiles={
            "USER-A": CustomerProfileRow(user_id="USER-A", tier="standard"),
            "USER-B": CustomerProfileRow(user_id="USER-B", tier="vip"),
            "USER-EMPTY": CustomerProfileRow(user_id="USER-EMPTY", tier="standard"),
            "USER-SINGLE": CustomerProfileRow(user_id="USER-SINGLE", tier="vip"),
        },
        items_by_user={
            "USER-A": [
                PurchasedItemRow(
                    order_id="ORD-1001",
                    order_status="paid",
                    order_created_at=t1,
                    order_item_id="ITEM-1001-1",
                    sku_id="SKU-X1-256-BLK",
                    product_id="PROD-PHONE-X1",
                    product_model_snapshot="NOVA-X1-PRO",
                    product_name_snapshot="星辰 Nova X1 Pro 5G 智能手机",
                    variant_snapshot="曜石黑 12GB+256GB",
                    quantity=1,
                ),
                PurchasedItemRow(
                    order_id="ORD-1001",
                    order_status="paid",
                    order_created_at=t1,
                    order_item_id="ITEM-1001-2",
                    sku_id="SKU-CASE-X1-BLK",
                    product_id="PROD-ACC-CASE",
                    product_model_snapshot="MAG-CASE-X1",
                    product_name_snapshot="星辰 Nova X1 Pro 磁吸凯夫拉保护壳",
                    variant_snapshot="碳黑磁吸版",
                    quantity=2,
                ),
                PurchasedItemRow(
                    order_id="ORD-1002",
                    order_status="delivered",
                    order_created_at=t2,
                    order_item_id="ITEM-1002-2",
                    sku_id="SKU-X1-512-SLV",
                    product_id="PROD-PHONE-X1",
                    product_model_snapshot="NOVA-X1-PRO",
                    product_name_snapshot="星辰 Nova X1 Pro 5G 智能手机",
                    variant_snapshot="钛空银 16GB+512GB",
                    quantity=1,
                ),
            ],
            "USER-B": [
                PurchasedItemRow(
                    order_id="ORD-2001",
                    order_status="shipped",
                    order_created_at=t3,
                    order_item_id="ITEM-2001-1",
                    sku_id="SKU-AERO14-32G",
                    product_id="PROD-LAPTOP-A14",
                    product_model_snapshot="AERO-BOOK-14",
                    product_name_snapshot="极光 AeroBook 14 轻薄笔记本",
                    variant_snapshot="深空灰 32GB+1TB",
                    quantity=1,
                ),
            ],
            "USER-SINGLE": [
                PurchasedItemRow(
                    order_id="ORD-3001",
                    order_status="paid",
                    order_created_at=t1,
                    order_item_id="ITEM-3001-1",
                    sku_id="SKU-BUDS2-WHT",
                    product_id="PROD-AUDIO-B2",
                    product_model_snapshot="SONIC-BUDS-2",
                    product_name_snapshot="声境 Sonic Buds 2 主动降噪耳机",
                    variant_snapshot="云雾白",
                    quantity=1,
                ),
            ],
        },
    )


async def test_snapshot_aggregates_owner_models_and_isolates_other_users() -> None:
    repo = _make_fake_repo()
    service = ContextSnapshotService(repo)
    principal_a = Principal(user_id="USER-A", role="customer", scope="demo-store")

    snapshot = await service.build_snapshot(principal_a)

    assert snapshot.user_id == "USER-A"
    assert snapshot.membership_tier == "standard"
    assert snapshot.has_order_history is True
    assert [m.model_code for m in snapshot.purchased_models] == ["NOVA-X1-PRO", "MAG-CASE-X1"]

    nova = snapshot.purchased_models[0]
    assert nova.order_count == 2
    assert nova.total_quantity == 2
    assert nova.sku_ids == ["SKU-X1-256-BLK", "SKU-X1-512-SLV"]

    # Must never contain Customer B's models or PII
    assert "AERO-BOOK-14" not in snapshot.summary_text
    assert "USER-B" not in snapshot.summary_text
    assert "张江高科路" not in snapshot.summary_text
    assert "enc:v1:" not in snapshot.summary_text


async def test_snapshot_handles_empty_order_history_and_rejects_reviewer() -> None:
    repo = _make_fake_repo()
    service = ContextSnapshotService(repo)

    empty_principal = Principal(user_id="USER-EMPTY", role="customer", scope="demo-store")
    snapshot = await service.build_snapshot(empty_principal)
    assert snapshot.membership_tier == "standard"
    assert snapshot.has_order_history is False
    assert snapshot.purchased_models == []
    assert "暂无历史订单记录" in snapshot.summary_text

    reviewer = Principal(user_id="REV-01", role="reviewer", scope="demo-store")
    with pytest.raises(PermissionError):
        await service.build_snapshot(reviewer)


async def test_load_or_refresh_reuses_existing_snapshot_unless_forced() -> None:
    repo = _make_fake_repo()
    service = ContextSnapshotService(repo)
    principal_a = Principal(user_id="USER-A", role="customer", scope="demo-store")

    first = await service.load_or_refresh(principal_a, existing_snapshot="")
    assert "NOVA-X1-PRO" in first
    assert repo.profile_calls == 1

    reused = await service.load_or_refresh(principal_a, existing_snapshot=first)
    assert reused == first
    assert repo.profile_calls == 1

    refreshed = await service.load_or_refresh(
        principal_a,
        existing_snapshot=first,
        force_refresh=True,
    )
    assert refreshed == first
    assert repo.profile_calls == 2


async def test_load_or_refresh_rejects_reviewer_even_with_cached_snapshot() -> None:
    repo = _make_fake_repo()
    service = ContextSnapshotService(repo)
    reviewer = Principal(user_id="REV-01", role="reviewer", scope="demo-store")

    with pytest.raises(PermissionError):
        await service.load_or_refresh(
            reviewer,
            existing_snapshot="会员等级：standard；历史购买型号：NOVA-X1-PRO。",
        )
    assert repo.profile_calls == 0
    assert repo.items_calls == 0


async def test_resolve_target_model_disambiguation_precedence() -> None:
    repo = _make_fake_repo()
    service = ContextSnapshotService(repo)

    snap_multi = await service.build_snapshot(
        Principal(user_id="USER-A", role="customer", scope="demo-store")
    )
    snap_single = await service.build_snapshot(
        Principal(user_id="USER-SINGLE", role="customer", scope="demo-store")
    )
    snap_empty = await service.build_snapshot(
        Principal(user_id="USER-EMPTY", role="customer", scope="demo-store")
    )

    # 1. Explicit user input ALWAYS overrides snapshot
    explicit = resolve_target_model(explicit_model="NOVA-X1-AIR", snapshot=snap_single)
    assert explicit.status == "resolved"
    assert explicit.resolved_model == "NOVA-X1-AIR"
    assert explicit.source == "explicit_input"

    # 2. Single historical model resolves from snapshot when explicit input omitted
    from_single = resolve_target_model(explicit_model=None, snapshot=snap_single)
    assert from_single.status == "resolved"
    assert from_single.resolved_model == "SONIC-BUDS-2"
    assert from_single.source == "context_snapshot"

    # 3. Multiple historical models require clarification
    from_multi = resolve_target_model(explicit_model="", snapshot=snap_multi)
    assert from_multi.status == "clarify_required"
    assert from_multi.resolved_model is None
    assert from_multi.candidates == ["NOVA-X1-PRO", "MAG-CASE-X1"]

    # 4. Category hint narrows multiple candidates when unambiguous
    narrowed = resolve_target_model(
        explicit_model=None,
        snapshot=snap_multi,
        category_hint="phone",
        model_categories={"NOVA-X1-PRO": "phone", "MAG-CASE-X1": "accessory"},
    )
    assert narrowed.status == "resolved"
    assert narrowed.resolved_model == "NOVA-X1-PRO"

    # 5. Empty history returns unresolved
    from_empty = resolve_target_model(explicit_model=None, snapshot=snap_empty)
    assert from_empty.status == "unresolved"
    assert from_empty.resolved_model is None
    assert from_empty.source == "none"


async def test_snapshot_masks_pii_if_present_in_item_text() -> None:
    now = datetime(2026, 12, 12, 8, 0, 0, tzinfo=UTC)
    repo = _FakeCustomerContextRepository(
        profiles={"USER-PII": CustomerProfileRow(user_id="USER-PII", tier="standard")},
        items_by_user={
            "USER-PII": [
                PurchasedItemRow(
                    order_id="ORD-PII-1",
                    order_status="paid",
                    order_created_at=now,
                    order_item_id="ITEM-PII-1",
                    sku_id="SKU-X1-256-BLK",
                    product_id="PROD-PHONE-X1",
                    product_model_snapshot="NOVA-X1-PRO",
                    product_name_snapshot=(
                        "定制机 13812345678 上海市浦东新区张江高科路108号2栋601室"
                    ),
                    variant_snapshot="曜石黑",
                    quantity=1,
                )
            ]
        },
    )
    service = ContextSnapshotService(repo)
    snapshot = await service.build_snapshot(
        Principal(user_id="USER-PII", role="customer", scope="demo-store")
    )
    assert "13812345678" not in snapshot.summary_text
    assert "张江高科路108号2栋601室" not in snapshot.summary_text
    assert "138****5678" in snapshot.summary_text
