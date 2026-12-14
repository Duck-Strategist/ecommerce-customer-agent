"""Structured 3C product catalog, comparison, and real-time stock service (SPEC §3.3, §4.1)."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field

from ecommerce_customer_agent.db.models.order import Product, ProductSku
from ecommerce_customer_agent.db.repositories.products import ProductRepository

_WHITESPACE_RE = re.compile(r"\s+")
_SEPARATOR_RE = re.compile(r"[\s\-_/]+")

_CATEGORY_ALIASES: dict[str, str] = {
    "手机": "phone",
    "智能手机": "phone",
    "phone": "phone",
    "耳机": "audio",
    "降噪耳机": "audio",
    "audio": "audio",
    "笔记本": "laptop",
    "笔记本电脑": "laptop",
    "电脑": "laptop",
    "laptop": "laptop",
    "配件": "accessory",
    "保护壳": "accessory",
    "手机壳": "accessory",
    "accessory": "accessory",
}

# Canonical spec registry: spec_key -> (human_label, aligned_unit)
_SPEC_METADATA: dict[str, tuple[str, str | None]] = {
    "chip": ("芯片", None),
    "cpu": ("处理器", None),
    "screen": ("屏幕", None),
    "battery_mah": ("电池容量", "mAh"),
    "battery_hours": ("续航时间", "hours"),
    "charging_w": ("快充功率", "W"),
    "weight_g": ("机身重量", "g"),
    "camera_mp": ("主摄像素", "MP"),
    "ram_gb": ("内存容量", "GB"),
    "ssd_tb": ("固态硬盘", "TB"),
    "anc_db": ("降噪深度", "dB"),
    "bluetooth": ("蓝牙版本", None),
    "material": ("材质", None),
    "magsafe": ("磁吸支持", None),
}

# Unit-conversion aliases to guarantee identical units across compared models.
_SPEC_UNIT_CONVERSIONS: dict[str, tuple[str, Callable[[Any], Any]]] = {
    "battery_ah": ("battery_mah", lambda v: int(Decimal(str(v)) * Decimal("1000"))),
    "weight_kg": ("weight_g", lambda v: int(Decimal(str(v)) * Decimal("1000"))),
    "ssd_gb": ("ssd_tb", lambda v: (Decimal(str(v)) / Decimal("1000")).normalize()),
}


def normalize_display_query(raw: str) -> str:
    """Apply Unicode NFKC normalization and collapse surrounding/internal whitespace."""
    normalized = unicodedata.normalize("NFKC", raw).strip()
    return _WHITESPACE_RE.sub(" ", normalized)


def normalize_match_key(raw: str) -> str:
    """Produce a canonical lowercase alphanumeric key for model/SKU matching."""
    normalized = unicodedata.normalize("NFKC", raw).strip().lower()
    return _SEPARATOR_RE.sub("", normalized)


def _quantize_price(value: Decimal | int | str) -> Decimal:
    return Decimal(str(value)).quantize(Decimal("0.01"))


class ProductSkuDTO(BaseModel):
    """Structured real-time SKU projection with Decimal pricing."""

    sku_id: str
    product_id: str
    variant_name: str
    price: Decimal
    stock_qty: int
    in_stock: bool
    stock_status: Literal["in_stock", "out_of_stock"]
    updated_at: datetime


class ProductDTO(BaseModel):
    """Structured 3C product projection with SKUs and Decimal price bounds."""

    product_id: str
    model_code: str
    name: str
    category: str
    specs: dict[str, Any] = Field(default_factory=dict)
    skus: list[ProductSkuDTO] = Field(default_factory=list)
    min_price: Decimal | None = None
    max_price: Decimal | None = None


_CAPACITY = re.compile(r"(?<!\d)(\d+)\s*([gt])b?(?![a-z])")
_NETWORK_GEN = re.compile(r"(?<![a-z0-9])[345]g(?:手机|版|网络)?(?![a-z0-9])", re.IGNORECASE)
_COLOR = re.compile(r"[黑白银灰红绿紫黄金粉橙棕青]|蓝(?!牙)")
_BUNDLE = re.compile(r"不含线|含线|标准版|裸机|单机")


def _variant_attributes(text: str) -> set[str]:
    normalized = normalize_display_query(text).lower()
    return (
        set(_COLOR.findall(normalized))
        | set(_BUNDLE.findall(normalized))
        | {size + unit for size, unit in _CAPACITY.findall(normalized)}
    )


def _resolve_variant(product: ProductDTO, text: str, supplied_ids: set[str]) -> str | None:
    """Require all stated variant attributes, even when an explicit SKU is present."""
    if re.search(r"不要|除了|不是|不想|以外", text):
        return None
    # The product name or customer query may contain a network generation (e.g. 5G) or color.
    normalized_text = normalize_display_query(text)
    normalized_name = normalize_display_query(product.name)
    details = re.sub(re.escape(normalized_name), "", normalized_text, flags=re.IGNORECASE)
    details = _NETWORK_GEN.sub(" ", details)
    requested = _variant_attributes(details)
    matches = [
        sku.sku_id
        for sku in product.skus
        if (not supplied_ids or sku.sku_id.upper() in supplied_ids)
        and requested <= _variant_attributes(sku.variant_name)
    ]
    return matches[0] if len(matches) == 1 else None


class ProductQueryResultDTO(BaseModel):
    """Result of querying the product catalog by normalized model or keyword."""

    status: Literal["exact", "ambiguous", "not_found"]
    normalized_query: str
    product: ProductDTO | None = None
    candidates: list[ProductDTO] = Field(default_factory=list)


class AlignedSpecRowDTO(BaseModel):
    """Single specification row aligned across compared models with explicit unit."""

    spec_key: str
    label: str
    unit: str | None = None
    values: dict[str, Any] = Field(default_factory=dict)


class ProductComparisonDTO(BaseModel):
    """Cross-model comparison result with unit-aligned specs and Decimal price ranges."""

    status: Literal["compared", "not_found", "ambiguous", "insufficient_models"]
    models: list[ProductDTO] = Field(default_factory=list)
    price_ranges: dict[str, dict[str, Decimal | None]] = Field(default_factory=dict)
    spec_rows: list[AlignedSpecRowDTO] = Field(default_factory=list)
    missing_queries: list[str] = Field(default_factory=list)
    ambiguous_queries: dict[str, list[str]] = Field(default_factory=dict)


class SkuStockResultDTO(BaseModel):
    """Real-time SKU stock and price lookup result."""

    status: Literal["in_stock", "out_of_stock", "not_found"]
    sku_id: str
    product_id: str | None = None
    model_code: str | None = None
    product_name: str | None = None
    variant_name: str | None = None
    price: Decimal | None = None
    stock_qty: int | None = None
    in_stock: bool | None = None
    updated_at: datetime | None = None


class CatalogService:
    """Real-time structured product query, cross-model comparison, and stock service."""

    def __init__(self, repository: ProductRepository) -> None:
        self._repository = repository

    @staticmethod
    def _map_sku(sku: ProductSku) -> ProductSkuDTO:
        price = _quantize_price(sku.price)
        in_stock = sku.stock_qty > 0
        return ProductSkuDTO(
            sku_id=sku.sku_id,
            product_id=sku.product_id,
            variant_name=sku.variant_name,
            price=price,
            stock_qty=sku.stock_qty,
            in_stock=in_stock,
            stock_status="in_stock" if in_stock else "out_of_stock",
            updated_at=sku.updated_at,
        )

    @classmethod
    def _map_product(cls, product: Product) -> ProductDTO:
        sorted_skus = sorted(product.skus, key=lambda item: item.sku_id)
        sku_dtos = [cls._map_sku(sku) for sku in sorted_skus]
        prices = [sku.price for sku in sku_dtos]
        return ProductDTO(
            product_id=product.product_id,
            model_code=product.model_code,
            name=product.name,
            category=product.category,
            specs=dict(product.specs or {}),
            skus=sku_dtos,
            min_price=min(prices) if prices else None,
            max_price=max(prices) if prices else None,
        )

    @staticmethod
    def _is_exact_match(product: Product, query_key: str) -> bool:
        if normalize_match_key(product.model_code) == query_key:
            return True
        if normalize_match_key(product.product_id) == query_key:
            return True
        if normalize_match_key(product.name) == query_key:
            return True
        return any(normalize_match_key(sku.sku_id) == query_key for sku in product.skus)

    @staticmethod
    def _is_partial_match(
        product: Product,
        query_display: str,
        query_key: str,
        category_alias: str | None,
    ) -> bool:
        if category_alias is not None and product.category == category_alias:
            return True

        model_key = normalize_match_key(product.model_code)
        name_key = normalize_match_key(product.name)
        if query_key in model_key or query_key in name_key:
            return True

        tokens = [
            normalize_match_key(token)
            for token in query_display.split(" ")
            if normalize_match_key(token)
        ]
        if len(tokens) > 1:
            combined_key = f"{model_key} {name_key} {normalize_match_key(product.category)}"
            if all(token in combined_key for token in tokens):
                return True
        return False

    @staticmethod
    def _canonicalize_specs(raw_specs: dict[str, Any]) -> dict[str, Any]:
        """Normalize spec keys to canonical keys with aligned units."""
        canonical: dict[str, Any] = {}
        for key, value in raw_specs.items():
            if value is None:
                continue
            if key in _SPEC_UNIT_CONVERSIONS:
                target_key, converter = _SPEC_UNIT_CONVERSIONS[key]
                if target_key not in canonical:
                    canonical[target_key] = converter(value)
            else:
                canonical[key] = value
        return canonical

    def _resolve_query_in_products(
        self,
        products: Sequence[Product],
        query: str,
    ) -> ProductQueryResultDTO:
        """Resolve a product query against a pre-fetched product collection."""
        normalized_display = normalize_display_query(query)
        query_key = normalize_match_key(normalized_display)
        if not query_key:
            return ProductQueryResultDTO(
                status="not_found",
                normalized_query="",
                product=None,
                candidates=[],
            )

        exact_matches = [p for p in products if self._is_exact_match(p, query_key)]
        if len(exact_matches) == 1:
            dto = self._map_product(exact_matches[0])
            return ProductQueryResultDTO(
                status="exact",
                normalized_query=normalized_display,
                product=dto,
                candidates=[dto],
            )
        if len(exact_matches) > 1:
            dtos = [self._map_product(p) for p in exact_matches]
            return ProductQueryResultDTO(
                status="ambiguous",
                normalized_query=normalized_display,
                product=None,
                candidates=dtos,
            )

        # Tier 2a: model_code substring match (avoids accessories whose names mention a phone model)
        model_code_matches = [p for p in products if query_key in normalize_match_key(p.model_code)]
        if len(model_code_matches) == 1:
            dto = self._map_product(model_code_matches[0])
            return ProductQueryResultDTO(
                status="exact",
                normalized_query=normalized_display,
                product=dto,
                candidates=[dto],
            )
        if len(model_code_matches) > 1:
            dtos = [self._map_product(p) for p in model_code_matches]
            return ProductQueryResultDTO(
                status="ambiguous",
                normalized_query=normalized_display,
                product=None,
                candidates=dtos,
            )

        # Tier 2b: product name, category alias, or multi-token match
        category_alias = _CATEGORY_ALIASES.get(normalized_display.lower())
        partial_matches = [
            p
            for p in products
            if self._is_partial_match(p, normalized_display, query_key, category_alias)
        ]
        if len(partial_matches) == 1:
            dto = self._map_product(partial_matches[0])
            return ProductQueryResultDTO(
                status="exact",
                normalized_query=normalized_display,
                product=dto,
                candidates=[dto],
            )
        if len(partial_matches) > 1:
            dtos = [self._map_product(p) for p in partial_matches]
            return ProductQueryResultDTO(
                status="ambiguous",
                normalized_query=normalized_display,
                product=None,
                candidates=dtos,
            )

        return ProductQueryResultDTO(
            status="not_found",
            normalized_query=normalized_display,
            product=None,
            candidates=[],
        )

    async def get_product_by_query(self, query: str) -> ProductQueryResultDTO:
        """Resolve a product query into exact, ambiguous, or not_found."""
        normalized_display = normalize_display_query(query)
        if not normalize_match_key(normalized_display):
            return ProductQueryResultDTO(
                status="not_found",
                normalized_query="",
                product=None,
                candidates=[],
            )
        products = await self._repository.list_all_products()
        return self._resolve_query_in_products(products, normalized_display)

    async def resolve_stock_sku(
        self, *, text: str, model: str | None, family: str | None, supplied_ids: set[str]
    ) -> str | None:
        """Resolve identifiers only. The stock tool must always re-read price and quantity."""
        if len(supplied_ids) > 1 or (not model and not supplied_ids):
            return None
        lookup = await self.get_product_by_query(model or next(iter(supplied_ids)))
        product = lookup.product
        if product is None:
            return None
        code = normalize_match_key(product.model_code)
        if model and code != normalize_match_key(model):
            return None
        if family and not code.startswith(normalize_match_key(family)):
            return None
        return _resolve_variant(product, text, supplied_ids)

    async def compare_products(self, queries: Sequence[str]) -> ProductComparisonDTO:
        """Compare 2+ products by aligning specs under identical units and Decimal prices.

        Missing attributes on any compared model are explicitly represented as ``None``.
        """
        normalized_queries = [normalize_display_query(q) for q in queries]
        non_empty_queries = [q for q in normalized_queries if q]
        products = await self._repository.list_all_products() if non_empty_queries else []

        resolved_models: list[ProductDTO] = []
        seen_product_ids: set[str] = set()
        missing_queries: list[str] = []
        ambiguous_queries: dict[str, list[str]] = {}

        for display in non_empty_queries:
            lookup = self._resolve_query_in_products(products, display)
            if lookup.status == "exact" and lookup.product is not None:
                if lookup.product.product_id not in seen_product_ids:
                    seen_product_ids.add(lookup.product.product_id)
                    resolved_models.append(lookup.product)
            elif lookup.status == "ambiguous":
                ambiguous_queries[display] = [c.model_code for c in lookup.candidates]
            else:
                missing_queries.append(display)

        if ambiguous_queries:
            return ProductComparisonDTO(
                status="ambiguous",
                models=resolved_models,
                missing_queries=missing_queries,
                ambiguous_queries=ambiguous_queries,
            )
        if missing_queries:
            return ProductComparisonDTO(
                status="not_found",
                models=resolved_models,
                missing_queries=missing_queries,
            )
        if len(resolved_models) < 2:
            return ProductComparisonDTO(
                status="insufficient_models",
                models=resolved_models,
            )

        canonical_by_model: dict[str, dict[str, Any]] = {
            model.model_code: self._canonicalize_specs(model.specs) for model in resolved_models
        }
        all_keys: set[str] = set()
        for spec_map in canonical_by_model.values():
            all_keys.update(spec_map.keys())

        known_order = [key for key in _SPEC_METADATA if key in all_keys]
        custom_order = sorted(key for key in all_keys if key not in _SPEC_METADATA)
        ordered_keys = known_order + custom_order

        spec_rows: list[AlignedSpecRowDTO] = []
        for spec_key in ordered_keys:
            label, unit = _SPEC_METADATA.get(spec_key, (spec_key, None))
            values = {
                model.model_code: canonical_by_model[model.model_code].get(spec_key, None)
                for model in resolved_models
            }
            spec_rows.append(
                AlignedSpecRowDTO(
                    spec_key=spec_key,
                    label=label,
                    unit=unit,
                    values=values,
                )
            )

        price_ranges: dict[str, dict[str, Decimal | None]] = {
            model.model_code: {
                "min_price": model.min_price,
                "max_price": model.max_price,
            }
            for model in resolved_models
        }

        return ProductComparisonDTO(
            status="compared",
            models=resolved_models,
            price_ranges=price_ranges,
            spec_rows=spec_rows,
        )

    async def check_sku_stock(self, sku_id: str) -> SkuStockResultDTO:
        """Query real-time SKU stock and price directly from PostgreSQL."""
        normalized_sku = normalize_display_query(sku_id).upper()
        if not normalized_sku:
            return SkuStockResultDTO(status="not_found", sku_id="")

        sku = await self._repository.get_sku_with_product(sku_id=normalized_sku)
        if sku is None:
            return SkuStockResultDTO(status="not_found", sku_id=normalized_sku)

        price = _quantize_price(sku.price)
        in_stock = sku.stock_qty > 0
        product = sku.product
        return SkuStockResultDTO(
            status="in_stock" if in_stock else "out_of_stock",
            sku_id=sku.sku_id,
            product_id=sku.product_id,
            model_code=product.model_code if product is not None else None,
            product_name=product.name if product is not None else None,
            variant_name=sku.variant_name,
            price=price,
            stock_qty=sku.stock_qty,
            in_stock=in_stock,
            updated_at=sku.updated_at,
        )
