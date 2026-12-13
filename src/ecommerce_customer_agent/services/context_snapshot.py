"""Read-only owner-scoped customer context snapshot service (SPEC §3.1, §5.2, §8.1)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.db.repositories.products import (
    CustomerContextRepository,
    PurchasedItemRow,
)
from ecommerce_customer_agent.observability.masking import mask_text
from ecommerce_customer_agent.services.catalog_service import normalize_display_query

_SNAPSHOT_DISCLAIMER = "仅用于指代消解，实时价格、库存与订单状态以工具查询为准。"


class PurchasedModelSummary(BaseModel):
    """Sanitized summary of a single historically purchased product model."""

    model_config = ConfigDict(frozen=True)

    model_code: str
    product_name: str
    sku_ids: list[str] = Field(default_factory=list)
    order_count: int
    total_quantity: int


class CustomerContextSnapshot(BaseModel):
    """Read-only, non-PII customer context snapshot for disambiguation (M2 scope)."""

    model_config = ConfigDict(frozen=True)

    user_id: str
    membership_tier: str
    purchased_models: list[PurchasedModelSummary] = Field(default_factory=list)
    has_order_history: bool
    summary_text: str


class ModelDisambiguationResult(BaseModel):
    """Result of resolving a target product model using explicit input vs snapshot."""

    model_config = ConfigDict(frozen=True)

    status: Literal["resolved", "clarify_required", "unresolved"]
    resolved_model: str | None = None
    source: Literal["explicit_input", "context_snapshot", "none"]
    candidates: list[str] = Field(default_factory=list)
    reason: str


def _aggregate_purchased_models(rows: list[PurchasedItemRow]) -> list[PurchasedModelSummary]:
    """Aggregate historical order items by model_code while preserving recency order."""
    grouped_names: dict[str, str] = {}
    grouped_skus: dict[str, list[str]] = {}
    grouped_orders: dict[str, set[str]] = {}
    grouped_qty: dict[str, int] = {}

    for row in rows:
        model_code = mask_text(row.product_model_snapshot.strip())
        product_name = mask_text(row.product_name_snapshot.strip())
        sku_id = mask_text(row.sku_id.strip())
        if not model_code:
            continue

        if model_code not in grouped_names:
            grouped_names[model_code] = product_name
            grouped_skus[model_code] = []
            grouped_orders[model_code] = set()
            grouped_qty[model_code] = 0

        if sku_id and sku_id not in grouped_skus[model_code]:
            grouped_skus[model_code].append(sku_id)
        grouped_orders[model_code].add(row.order_id)
        grouped_qty[model_code] += row.quantity

    return [
        PurchasedModelSummary(
            model_code=model_code,
            product_name=grouped_names[model_code],
            sku_ids=grouped_skus[model_code],
            order_count=len(grouped_orders[model_code]),
            total_quantity=grouped_qty[model_code],
        )
        for model_code in grouped_names
    ]


def _render_snapshot_summary(
    *,
    membership_tier: str,
    purchased_models: list[PurchasedModelSummary],
) -> str:
    safe_tier = mask_text(membership_tier.strip()) or "unknown"
    if not purchased_models:
        return f"会员等级：{safe_tier}；历史购买型号：暂无历史订单记录。注：{_SNAPSHOT_DISCLAIMER}"

    model_parts = [
        f"{item.model_code}（{item.product_name}）" if item.product_name else item.model_code
        for item in purchased_models
    ]
    joined_models = "、".join(model_parts)
    return f"会员等级：{safe_tier}；历史购买型号：{joined_models}。注：{_SNAPSHOT_DISCLAIMER}"


def resolve_target_model(
    *,
    explicit_model: str | None,
    snapshot: CustomerContextSnapshot | None,
    category_hint: str | None = None,
    model_categories: Mapping[str, str] | None = None,
) -> ModelDisambiguationResult:
    """Resolve target model with strict precedence: explicit user input > snapshot.

    Rules:
    1. Explicit user input always overrides any historical snapshot models.
    2. If no explicit input is given and snapshot has no candidates -> ``unresolved``.
    3. If snapshot yields exactly 1 candidate -> ``resolved`` from ``context_snapshot``.
    4. If snapshot yields 2+ candidates -> ``clarify_required`` with all candidate codes.
    """
    normalized_explicit = normalize_display_query(explicit_model) if explicit_model else ""
    if normalized_explicit:
        return ModelDisambiguationResult(
            status="resolved",
            resolved_model=normalized_explicit,
            source="explicit_input",
            candidates=[normalized_explicit],
            reason="用户已明确指定目标型号，优先采用用户输入。",
        )

    if snapshot is None or not snapshot.purchased_models:
        return ModelDisambiguationResult(
            status="unresolved",
            resolved_model=None,
            source="none",
            candidates=[],
            reason="用户未指定型号且无历史购买记录，需要补充目标型号。",
        )

    candidates = [item.model_code for item in snapshot.purchased_models]
    if category_hint and model_categories:
        normalized_hint = category_hint.strip().lower()
        filtered = [
            code
            for code in candidates
            if model_categories.get(code, "").strip().lower() == normalized_hint
        ]
        if filtered:
            candidates = filtered

    if len(candidates) == 1:
        return ModelDisambiguationResult(
            status="resolved",
            resolved_model=candidates[0],
            source="context_snapshot",
            candidates=candidates,
            reason="基于本人历史购买快照唯一匹配到目标型号。",
        )

    return ModelDisambiguationResult(
        status="clarify_required",
        resolved_model=None,
        source="context_snapshot",
        candidates=candidates,
        reason="历史购买记录包含多个型号，需先向顾客澄清具体目标型号。",
    )


class ContextSnapshotService:
    """Owner-scoped builder and loader for M2 read-only customer context snapshots."""

    def __init__(self, repository: CustomerContextRepository) -> None:
        self._repository = repository

    async def build_snapshot(self, principal: Principal) -> CustomerContextSnapshot:
        """Build a non-PII read-only snapshot from the authenticated customer's data."""
        if principal.role != "customer":
            raise PermissionError("Only customer principals may load personal context snapshots")

        profile = await self._repository.get_user_profile(user_id=principal.user_id)
        membership_tier = profile.tier if profile is not None else "unknown"

        purchased_rows = await self._repository.list_purchased_items_for_user(
            user_id=principal.user_id,
        )
        purchased_models = _aggregate_purchased_models(purchased_rows)
        summary_text = _render_snapshot_summary(
            membership_tier=membership_tier,
            purchased_models=purchased_models,
        )
        return CustomerContextSnapshot(
            user_id=principal.user_id,
            membership_tier=membership_tier,
            purchased_models=purchased_models,
            has_order_history=bool(purchased_models),
            summary_text=summary_text,
        )

    async def load_or_refresh(
        self,
        principal: Principal,
        *,
        existing_snapshot: str = "",
        force_refresh: bool = False,
    ) -> str:
        """Return ``existing_snapshot`` if already populated, or load/refresh from PG."""
        if principal.role != "customer":
            raise PermissionError("Only customer principals may load personal context snapshots")
        if existing_snapshot.strip() and not force_refresh:
            return existing_snapshot
        snapshot = await self.build_snapshot(principal)
        return snapshot.summary_text
