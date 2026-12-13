"""Unit tests for M2 PR-01 catalog service, presales tools, and isolated seed fixtures."""

from __future__ import annotations

import io
from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pytest

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.db.m2_catalog_seed import (
    M2_CATALOG_PRODUCTS,
    M2_CATALOG_SKUS,
    M2_PRICE_CHANGE_SCENARIO,
)
from ecommerce_customer_agent.db.models.order import Product, ProductSku
from ecommerce_customer_agent.db.repositories.products import ProductRepository
from ecommerce_customer_agent.db.seed import SEED_ORDERS, SEED_PRODUCTS, SEED_SKUS
from ecommerce_customer_agent.observability.logging import configure_logging
from ecommerce_customer_agent.services.catalog_service import (
    CatalogService,
    normalize_display_query,
    normalize_match_key,
)
from ecommerce_customer_agent.tools.presales import (
    check_sku_stock,
    compare_products,
    get_product_by_query,
)


def _make_sample_catalog() -> tuple[list[Product], dict[str, ProductSku]]:
    now = datetime(2026, 12, 12, 10, 0, 0, tzinfo=UTC)
    products: list[Product] = []
    skus_by_id: dict[str, ProductSku] = {}

    all_seed_products = (*SEED_PRODUCTS, *M2_CATALOG_PRODUCTS)
    all_seed_skus = (*SEED_SKUS, *M2_CATALOG_SKUS)

    prod_map: dict[str, Product] = {}
    for sp in all_seed_products:
        prod = Product(
            product_id=sp.product_id,
            model_code=sp.model_code,
            name=sp.name,
            category=sp.category,
            specs=dict(sp.specs),
            created_at=now,
        )
        prod.skus = []
        prod_map[sp.product_id] = prod
        products.append(prod)

    for ss in all_seed_skus:
        parent = prod_map[ss.product_id]
        sku = ProductSku(
            sku_id=ss.sku_id,
            product_id=ss.product_id,
            variant_name=ss.variant_name,
            price=ss.price,
            stock_qty=ss.stock_qty,
            updated_at=now,
        )
        sku.product = parent
        skus_by_id[ss.sku_id.upper()] = sku

    return products, skus_by_id


class _FakeProductRepository(ProductRepository):
    def __init__(self, *, raise_err: bool = False) -> None:
        self.products, self.skus_by_id = _make_sample_catalog()
        self.raise_err = raise_err
        self.call_count = 0

    async def list_all_products(self) -> list[Product]:
        self.call_count += 1
        if self.raise_err:
            raise RuntimeError(
                "postgresql://eca:super_secret_pwd@db:5432/prod "
                "phone=13812345678 sk-live-secret1234567890 "
                "上海市浦东新区张江高科路108号2栋601室"
            )
        return sorted(self.products, key=lambda p: (p.model_code, p.product_id))

    async def get_product_by_model_code(self, *, model_code: str) -> Product | None:
        self.call_count += 1
        target = model_code.strip().upper()
        return next((p for p in self.products if p.model_code.upper() == target), None)

    async def get_product_by_id(self, *, product_id: str) -> Product | None:
        self.call_count += 1
        return next((p for p in self.products if p.product_id == product_id), None)

    async def list_products_by_model_codes(self, *, model_codes: Sequence[str]) -> list[Product]:
        self.call_count += 1
        targets = {code.strip().upper() for code in model_codes}
        return [p for p in self.products if p.model_code.upper() in targets]

    async def get_sku_with_product(self, *, sku_id: str) -> ProductSku | None:
        self.call_count += 1
        if self.raise_err:
            raise RuntimeError(
                "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJVU0VSLUEifQ.signature123456789 "
                "phone=13900001111"
            )
        return self.skus_by_id.get(sku_id.strip().upper())


def test_m2_catalog_seed_preserves_m1_orders_and_adds_isolated_scenarios() -> None:
    assert [order.order_id for order in SEED_ORDERS] == ["ORD-1001", "ORD-1002", "ORD-2001"]
    assert any(p.model_code == "NOVA-X1-AIR" and p.category == "phone" for p in M2_CATALOG_PRODUCTS)
    assert len(M2_CATALOG_SKUS) == 2
    assert any(s.stock_qty == 0 for s in M2_CATALOG_SKUS)
    assert any(s.stock_qty > 0 for s in M2_CATALOG_SKUS)
    assert M2_PRICE_CHANGE_SCENARIO.sku_id == "SKU-X1-256-BLK"
    assert M2_PRICE_CHANGE_SCENARIO.new_price < M2_PRICE_CHANGE_SCENARIO.original_price


def test_query_normalization_handles_nfkc_case_and_separators() -> None:
    assert normalize_display_query("  ＮＯＶＡ－Ｘ１  Pro  ") == "NOVA-X1 Pro"
    assert normalize_match_key("ＮＯＶＡ－Ｘ１　Pro") == "novax1pro"
    assert normalize_match_key("nova_x1-pro") == "novax1pro"


async def test_get_product_by_query_exact_ambiguous_and_not_found() -> None:
    repo = _FakeProductRepository()
    service = CatalogService(repo)
    principal = Principal(user_id="USER-A", role="customer", scope="demo-store")

    # Exact match with full-width + spaces + lowercase
    exact = await get_product_by_query(
        {"query": "  ｎｏｖａ x1 pro  "},
        principal=principal,
        catalog_service=service,
    )
    assert exact.ok is True
    assert exact.error_code is None
    assert exact.data is not None
    assert exact.data["status"] == "exact"
    assert exact.data["product"]["model_code"] == "NOVA-X1-PRO"
    assert Decimal(exact.data["product"]["min_price"]) == Decimal("4299.00")
    assert Decimal(exact.data["product"]["max_price"]) == Decimal("4999.00")
    assert len(exact.data["product"]["skus"]) == 2

    # Ambiguous match: "Nova X1" matches both NOVA-X1-PRO and NOVA-X1-AIR
    ambiguous = await get_product_by_query(
        {"query": "Nova X1"},
        principal=principal,
        catalog_service=service,
    )
    assert ambiguous.ok is False
    assert ambiguous.error_code == "ambiguous_product_query"
    assert ambiguous.data is not None
    candidate_codes = {c["model_code"] for c in ambiguous.data["candidates"]}
    assert candidate_codes == {"NOVA-X1-PRO", "NOVA-X1-AIR"}

    # Not found
    missing = await get_product_by_query(
        {"query": "QUANTUM-PHONE-99"},
        principal=principal,
        catalog_service=service,
    )
    assert missing.ok is False
    assert missing.error_code == "product_not_found"
    assert missing.data is None


async def test_compare_products_aligns_units_and_leaves_missing_attrs_none() -> None:
    repo = _FakeProductRepository()
    service = CatalogService(repo)
    principal = Principal(user_id="USER-A", role="customer", scope="demo-store")

    result = await compare_products(
        {"queries": ["nova-x1-pro", "NOVA X1 AIR"]},
        principal=principal,
        catalog_service=service,
    )
    assert result.ok is True
    assert result.error_code is None
    assert result.data is not None
    assert result.data["status"] == "compared"

    rows_by_key = {row["spec_key"]: row for row in result.data["spec_rows"]}
    assert rows_by_key["battery_mah"]["unit"] == "mAh"
    assert rows_by_key["battery_mah"]["values"] == {
        "NOVA-X1-PRO": 5500,
        "NOVA-X1-AIR": 5000,
    }
    # NOVA-X1-PRO has no weight_g -> explicitly None, never copied or fabricated
    assert rows_by_key["weight_g"]["unit"] == "g"
    assert rows_by_key["weight_g"]["values"] == {
        "NOVA-X1-PRO": None,
        "NOVA-X1-AIR": 178,
    }

    price_ranges = result.data["price_ranges"]
    assert Decimal(price_ranges["NOVA-X1-PRO"]["min_price"]) == Decimal("4299.00")
    assert Decimal(price_ranges["NOVA-X1-AIR"]["min_price"]) == Decimal("3299.00")
    # Single catalog fetch per compare_products invocation
    assert repo.call_count == 1


async def test_compare_products_converts_compatible_units_to_same_unit() -> None:
    repo = _FakeProductRepository()
    # Add an alternate-unit spec (battery_ah: 5.5 -> battery_mah: 5500) on a test product
    now = datetime(2026, 12, 12, 10, 0, 0, tzinfo=UTC)
    alt_phone = Product(
        product_id="PROD-PHONE-ALT",
        model_code="NOVA-X1-MINI",
        name="星辰 Nova X1 Mini",
        category="phone",
        specs={"battery_ah": 4.8, "weight_kg": 0.165},
        created_at=now,
    )
    alt_phone.skus = [
        ProductSku(
            sku_id="SKU-X1M-256",
            product_id="PROD-PHONE-ALT",
            variant_name="256GB",
            price=Decimal("2999.50"),
            stock_qty=5,
            updated_at=now,
        )
    ]
    repo.products.append(alt_phone)
    service = CatalogService(repo)

    comparison = await service.compare_products(["NOVA-X1-AIR", "NOVA-X1-MINI"])
    assert comparison.status == "compared"
    rows = {row.spec_key: row for row in comparison.spec_rows}
    assert rows["battery_mah"].unit == "mAh"
    assert rows["battery_mah"].values == {"NOVA-X1-AIR": 5000, "NOVA-X1-MINI": 4800}
    assert rows["weight_g"].unit == "g"
    assert rows["weight_g"].values == {"NOVA-X1-AIR": 178, "NOVA-X1-MINI": 165}
    assert comparison.price_ranges["NOVA-X1-MINI"]["min_price"] == Decimal("2999.50")


async def test_compare_products_handles_ambiguous_missing_and_duplicate_models() -> None:
    repo = _FakeProductRepository()
    service = CatalogService(repo)
    principal = Principal(user_id="USER-A", role="customer", scope="demo-store")

    ambiguous = await compare_products(
        {"queries": ["Nova X1", "AERO-BOOK-14"]},
        principal=principal,
        catalog_service=service,
    )
    assert ambiguous.ok is False
    assert ambiguous.error_code == "ambiguous_product_query"

    missing = await compare_products(
        {"queries": ["NOVA-X1-PRO", "NON-EXISTENT-MODEL"]},
        principal=principal,
        catalog_service=service,
    )
    assert missing.ok is False
    assert missing.error_code == "product_not_found"

    duplicate = await compare_products(
        {"queries": ["NOVA-X1-PRO", "nova x1 pro"]},
        principal=principal,
        catalog_service=service,
    )
    assert duplicate.ok is False
    assert duplicate.error_code == "insufficient_models"


async def test_check_sku_stock_distinguishes_in_stock_out_of_stock_missing_and_updates() -> None:
    repo = _FakeProductRepository()
    service = CatalogService(repo)
    principal = Principal(user_id="USER-A", role="customer", scope="demo-store")

    in_stock = await check_sku_stock(
        {"sku_id": "sku-x1a-256-wht"},
        principal=principal,
        catalog_service=service,
    )
    assert in_stock.ok is True
    assert in_stock.data is not None
    assert in_stock.data["status"] == "in_stock"
    assert in_stock.data["in_stock"] is True
    assert in_stock.data["stock_qty"] == 25
    assert Decimal(in_stock.data["price"]) == Decimal("3299.00")

    out_of_stock = await check_sku_stock(
        {"sku_id": "SKU-X1A-512-GRN"},
        principal=principal,
        catalog_service=service,
    )
    assert out_of_stock.ok is True
    assert out_of_stock.data is not None
    assert out_of_stock.data["status"] == "out_of_stock"
    assert out_of_stock.data["in_stock"] is False
    assert out_of_stock.data["stock_qty"] == 0

    missing = await check_sku_stock(
        {"sku_id": "SKU-DOES-NOT-EXIST"},
        principal=principal,
        catalog_service=service,
    )
    assert missing.ok is False
    assert missing.error_code == "sku_not_found"
    assert missing.data is None

    # Real-time update: mutating underlying SKU price and stock is reflected immediately
    repo.skus_by_id["SKU-X1A-256-WHT"].price = Decimal("3099.00")
    repo.skus_by_id["SKU-X1A-256-WHT"].stock_qty = 0
    refreshed = await check_sku_stock(
        {"sku_id": "SKU-X1A-256-WHT"},
        principal=principal,
        catalog_service=service,
    )
    assert refreshed.ok is True
    assert refreshed.data is not None
    assert refreshed.data["status"] == "out_of_stock"
    assert Decimal(refreshed.data["price"]) == Decimal("3099.00")


@pytest.mark.parametrize(
    ("tool_fn", "base_args"),
    [
        (get_product_by_query, {"query": "NOVA-X1-PRO"}),
        (compare_products, {"queries": ["NOVA-X1-PRO", "NOVA-X1-AIR"]}),
        (check_sku_stock, {"sku_id": "SKU-X1-256-BLK"}),
    ],
)
@pytest.mark.parametrize(
    "forged_field",
    [
        {"user_id": "USER-B"},
        {"role": "reviewer"},
        {"scope": "admin"},
        {"principal": {"user_id": "USER-B"}},
        {"thread_id": "THREAD-OTHER"},
        {"conversation_id": "CONV-OTHER"},
    ],
)
async def test_presales_tools_reject_forged_identity_before_service_execution(
    tool_fn: Any,
    base_args: dict[str, Any],
    forged_field: dict[str, Any],
) -> None:
    repo = _FakeProductRepository()
    service = CatalogService(repo)
    principal = Principal(user_id="USER-A", role="customer", scope="demo-store")

    result = await tool_fn(
        {**base_args, **forged_field},
        principal=principal,
        catalog_service=service,
    )

    assert result.ok is False
    assert result.error_code == "forged_identity_argument"
    assert result.data is None
    assert repo.call_count == 0


@pytest.mark.parametrize(
    ("tool_fn", "args_with_extra"),
    [
        (get_product_by_query, {"query": "NOVA-X1-PRO", "unexpected": True}),
        (compare_products, {"queries": ["NOVA-X1-PRO", "NOVA-X1-AIR"], "extra": 1}),
        (check_sku_stock, {"sku_id": "SKU-X1-256-BLK", "bypass_cache": True}),
    ],
)
async def test_presales_tools_reject_extra_arguments_and_reviewer_role_before_service(
    tool_fn: Any,
    args_with_extra: dict[str, Any],
) -> None:
    repo = _FakeProductRepository()
    service = CatalogService(repo)
    customer = Principal(user_id="USER-A", role="customer", scope="demo-store")
    reviewer = Principal(user_id="REV-01", role="reviewer", scope="demo-store")

    extra_result = await tool_fn(args_with_extra, principal=customer, catalog_service=service)
    assert extra_result.ok is False
    assert extra_result.error_code == "invalid_arguments"
    assert repo.call_count == 0

    clean_args = {k: v for k, v in args_with_extra.items() if k in {"query", "queries", "sku_id"}}
    role_result = await tool_fn(clean_args, principal=reviewer, catalog_service=service)
    assert role_result.ok is False
    assert role_result.error_code == "forbidden_role"
    assert repo.call_count == 0


async def test_presales_tools_mask_pii_on_normal_and_exception_paths() -> None:
    principal = Principal(user_id="USER-A", role="customer", scope="demo-store")

    # Normal path: query containing phone number & API key is masked in summary
    normal_repo = _FakeProductRepository()
    normal_service = CatalogService(normal_repo)
    not_found = await get_product_by_query(
        {"query": "手机 13812345678 sk-live-secret1234567890"},
        principal=principal,
        catalog_service=normal_service,
    )
    assert not_found.ok is False
    assert "13812345678" not in not_found.summary
    assert "sk-live-secret1234567890" not in not_found.summary
    assert "138****5678" in not_found.summary

    # Exception path: raw exception details and logs never leak secrets/PII
    log_buffer = io.StringIO()
    configure_logging("INFO", stream=log_buffer)
    failing_repo = _FakeProductRepository(raise_err=True)
    failing_service = CatalogService(failing_repo)

    err_product = await get_product_by_query(
        {"query": "NOVA-X1-PRO"},
        principal=principal,
        catalog_service=failing_service,
    )
    err_stock = await check_sku_stock(
        {"sku_id": "SKU-X1-256-BLK"},
        principal=principal,
        catalog_service=failing_service,
    )

    assert err_product.ok is False
    assert err_product.error_code == "service_unavailable"
    assert err_stock.ok is False
    assert err_stock.error_code == "service_unavailable"

    combined_output = err_product.summary + err_stock.summary + log_buffer.getvalue()
    assert "super_secret_pwd" not in combined_output
    assert "13812345678" not in combined_output
    assert "13900001111" not in combined_output
    assert "sk-live-secret1234567890" not in combined_output
    assert "张江高科路108号2栋601室" not in combined_output
    assert "signature123456789" not in combined_output
    assert "Traceback" not in err_product.summary
    assert "Traceback" not in err_stock.summary
