"""Strongly isolated presales catalog tools (SPEC §3.3, §4.1, §8.1)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.observability.masking import mask_text, mask_value
from ecommerce_customer_agent.services.catalog_service import CatalogService
from ecommerce_customer_agent.tools.schemas import ToolResult

logger = get_logger(__name__)

_FORBIDDEN_IDENTITY_KEYS: frozenset[str] = frozenset(
    {
        "user_id",
        "role",
        "scope",
        "principal",
        "thread_id",
        "conversation_id",
        "actor_id",
        "actor_type",
    }
)


class GetProductByQueryInput(BaseModel):
    """Strict model-facing input schema for ``get_product_by_query``."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=128,
        description="Product model code, product name, SKU, or category keyword to search.",
    )

    @field_validator("query")
    @classmethod
    def _must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be blank")
        return stripped


class CompareProductsInput(BaseModel):
    """Strict model-facing input schema for ``compare_products``."""

    model_config = ConfigDict(extra="forbid")

    queries: list[str] = Field(
        min_length=2,
        max_length=5,
        description="List of 2 to 5 product model codes or names to compare side by side.",
    )

    @field_validator("queries")
    @classmethod
    def _validate_queries(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in values:
            stripped = item.strip()
            if not stripped or len(stripped) > 128:
                raise ValueError("each model query must be 1..128 non-blank characters")
            cleaned.append(stripped)
        return cleaned


class CheckSkuStockInput(BaseModel):
    """Strict model-facing input schema for ``check_sku_stock``."""

    model_config = ConfigDict(extra="forbid")

    sku_id: str = Field(
        min_length=1,
        max_length=64,
        description="Target SKU identifier for real-time stock and price lookup.",
    )

    @field_validator("sku_id")
    @classmethod
    def _must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("sku_id must not be blank")
        return stripped


def _precheck_tool_call(
    *,
    tool_name: str,
    raw_arguments: Any,
    principal: Principal,
) -> ToolResult | None:
    """Enforce role and forged-identity rejection BEFORE any service logic executes."""
    if principal.role != "customer":
        logger.warning(
            "presales_tool_rejected_role",
            tool_name=tool_name,
            actor_id=principal.user_id,
            actor_role=principal.role,
        )
        return ToolResult(
            ok=False,
            error_code="forbidden_role",
            summary="当前身份无权调用售前商品查询工具。",
            data=None,
        )

    if not isinstance(raw_arguments, dict):
        return ToolResult(
            ok=False,
            error_code="invalid_arguments",
            summary="工具入参格式无效，请提供合法的参数对象。",
            data=None,
        )

    forged_keys = _FORBIDDEN_IDENTITY_KEYS.intersection(raw_arguments.keys())
    if forged_keys:
        logger.warning(
            "presales_tool_rejected_forged_identity",
            tool_name=tool_name,
            actor_id=principal.user_id,
            forged_fields=sorted(forged_keys),
        )
        return ToolResult(
            ok=False,
            error_code="forged_identity_argument",
            summary="工具入参包含禁止的身份或会话控制字段，已拒绝执行。",
            data=None,
        )

    return None


def _sanitize_tool_result(result: ToolResult) -> ToolResult:
    """Ensure tool summaries and structured payloads pass through unified PII masking."""
    sanitized_data = mask_value(result.data) if result.data is not None else None
    return ToolResult(
        ok=result.ok,
        error_code=result.error_code,
        summary=mask_text(result.summary),
        data=sanitized_data,
    )


async def get_product_by_query(
    raw_arguments: dict[str, Any],
    *,
    principal: Principal,
    catalog_service: CatalogService,
) -> ToolResult:
    """Search the real-time 3C product catalog by model code, name, SKU, or category.

    Args:
        raw_arguments: LLM-emitted arguments. Must only contain ``query``.
        principal: Server-verified caller identity injected via trusted context.
        catalog_service: Real-time PostgreSQL catalog service.

    Returns:
        Structured ``ToolResult`` distinguishing exact match, ambiguous candidates,
        and not-found states, with Decimal prices serialized cleanly.
    """
    rejected = _precheck_tool_call(
        tool_name="get_product_by_query",
        raw_arguments=raw_arguments,
        principal=principal,
    )
    if rejected is not None:
        return rejected

    try:
        parsed = GetProductByQueryInput.model_validate(raw_arguments)
    except ValidationError:
        return ToolResult(
            ok=False,
            error_code="invalid_arguments",
            summary="商品查询参数格式无效，请提供有效的型号或商品名称。",
            data=None,
        )

    try:
        lookup = await catalog_service.get_product_by_query(parsed.query)
    except Exception as exc:
        logger.exception(
            "tool_get_product_by_query_unexpected_error",
            actor_id=principal.user_id,
            query=mask_text(parsed.query),
            error_type=type(exc).__name__,
        )
        return ToolResult(
            ok=False,
            error_code="service_unavailable",
            summary="商品查询服务暂时不可用，请稍后重试。",
            data=None,
        )

    if lookup.status == "not_found":
        return _sanitize_tool_result(
            ToolResult(
                ok=False,
                error_code="product_not_found",
                summary=f"未在商品目录中查询到与「{lookup.normalized_query}」匹配的商品。",
                data=None,
            )
        )

    if lookup.status == "ambiguous":
        candidate_codes = "、".join(c.model_code for c in lookup.candidates)
        return _sanitize_tool_result(
            ToolResult(
                ok=False,
                error_code="ambiguous_product_query",
                summary=f"查询「{lookup.normalized_query}」匹配到多个型号：{candidate_codes}，请明确具体型号。",
                data=lookup.model_dump(mode="json"),
            )
        )

    assert lookup.product is not None
    product = lookup.product
    if product.min_price is not None and product.max_price is not None:
        if product.min_price == product.max_price:
            price_desc = f"{product.min_price:.2f} 元"
        else:
            price_desc = f"{product.min_price:.2f} - {product.max_price:.2f} 元"
    else:
        price_desc = "暂无报价"

    return _sanitize_tool_result(
        ToolResult(
            ok=True,
            error_code=None,
            summary=(
                f"已查询到商品 {product.model_code}（{product.name}），"
                f"共 {len(product.skus)} 个 SKU，目录价：{price_desc}。"
            ),
            data=lookup.model_dump(mode="json"),
        )
    )


async def compare_products(
    raw_arguments: dict[str, Any],
    *,
    principal: Principal,
    catalog_service: CatalogService,
) -> ToolResult:
    """Compare two or more 3C products with aligned spec units and Decimal prices.

    Args:
        raw_arguments: LLM-emitted arguments. Must only contain ``queries`` (2..5 items).
        principal: Server-verified caller identity injected via trusted context.
        catalog_service: Real-time PostgreSQL catalog service.

    Returns:
        Structured ``ToolResult`` containing aligned comparison rows with explicit
        ``None`` for missing attributes, or a clear error for ambiguous/missing models.
    """
    rejected = _precheck_tool_call(
        tool_name="compare_products",
        raw_arguments=raw_arguments,
        principal=principal,
    )
    if rejected is not None:
        return rejected

    try:
        parsed = CompareProductsInput.model_validate(raw_arguments)
    except ValidationError:
        return ToolResult(
            ok=False,
            error_code="invalid_arguments",
            summary="商品对比参数格式无效，请提供 2 至 5 个有效的型号或商品名称。",
            data=None,
        )

    try:
        comparison = await catalog_service.compare_products(parsed.queries)
    except Exception as exc:
        logger.exception(
            "tool_compare_products_unexpected_error",
            actor_id=principal.user_id,
            queries=[mask_text(q) for q in parsed.queries],
            error_type=type(exc).__name__,
        )
        return ToolResult(
            ok=False,
            error_code="service_unavailable",
            summary="商品对比服务暂时不可用，请稍后重试。",
            data=None,
        )

    if comparison.status == "ambiguous":
        ambiguous_desc = "；".join(
            f"{query} -> {', '.join(codes)}"
            for query, codes in comparison.ambiguous_queries.items()
        )
        return _sanitize_tool_result(
            ToolResult(
                ok=False,
                error_code="ambiguous_product_query",
                summary=f"存在多个候选型号，请先明确后再对比：{ambiguous_desc}。",
                data=comparison.model_dump(mode="json"),
            )
        )

    if comparison.status == "not_found":
        missing_desc = "、".join(comparison.missing_queries)
        return _sanitize_tool_result(
            ToolResult(
                ok=False,
                error_code="product_not_found",
                summary=f"以下型号未在商品目录中找到，无法完成对比：{missing_desc}。",
                data=comparison.model_dump(mode="json"),
            )
        )

    if comparison.status == "insufficient_models":
        return _sanitize_tool_result(
            ToolResult(
                ok=False,
                error_code="insufficient_models",
                summary="至少需要两个不同型号的商品才能进行参数对比。",
                data=comparison.model_dump(mode="json"),
            )
        )

    model_codes = " vs ".join(model.model_code for model in comparison.models)
    return _sanitize_tool_result(
        ToolResult(
            ok=True,
            error_code=None,
            summary=(
                f"已完成 {model_codes} 的参数对比，"
                f"共对齐 {len(comparison.spec_rows)} 项规格属性（缺失项已显式留空）。"
            ),
            data=comparison.model_dump(mode="json"),
        )
    )


async def check_sku_stock(
    raw_arguments: dict[str, Any],
    *,
    principal: Principal,
    catalog_service: CatalogService,
) -> ToolResult:
    """Query real-time SKU inventory and current catalog price from PostgreSQL.

    Args:
        raw_arguments: LLM-emitted arguments. Must only contain ``sku_id``.
        principal: Server-verified caller identity injected via trusted context.
        catalog_service: Real-time PostgreSQL catalog service.

    Returns:
        Structured ``ToolResult`` distinguishing in-stock, out-of-stock (``stock_qty == 0``),
        and missing SKU.
    """
    rejected = _precheck_tool_call(
        tool_name="check_sku_stock",
        raw_arguments=raw_arguments,
        principal=principal,
    )
    if rejected is not None:
        return rejected

    try:
        parsed = CheckSkuStockInput.model_validate(raw_arguments)
    except ValidationError:
        return ToolResult(
            ok=False,
            error_code="invalid_arguments",
            summary="库存查询参数格式无效，请提供有效的 SKU 编号。",
            data=None,
        )

    try:
        stock = await catalog_service.check_sku_stock(parsed.sku_id)
    except Exception as exc:
        logger.exception(
            "tool_check_sku_stock_unexpected_error",
            actor_id=principal.user_id,
            sku_id=mask_text(parsed.sku_id),
            error_type=type(exc).__name__,
        )
        return ToolResult(
            ok=False,
            error_code="service_unavailable",
            summary="库存查询服务暂时不可用，请稍后重试。",
            data=None,
        )

    if stock.status == "not_found":
        return _sanitize_tool_result(
            ToolResult(
                ok=False,
                error_code="sku_not_found",
                summary=f"未查询到 SKU {stock.sku_id}，请核对商品规格编号。",
                data=None,
            )
        )

    assert stock.price is not None
    assert stock.stock_qty is not None
    if stock.status == "out_of_stock":
        return _sanitize_tool_result(
            ToolResult(
                ok=True,
                error_code=None,
                summary=(
                    f"SKU {stock.sku_id}（{stock.variant_name}）当前无货（实时库存：0），"
                    f"当前目录价：{stock.price:.2f} 元。"
                ),
                data=stock.model_dump(mode="json"),
            )
        )

    return _sanitize_tool_result(
        ToolResult(
            ok=True,
            error_code=None,
            summary=(
                f"SKU {stock.sku_id}（{stock.variant_name}）当前有货"
                f"（实时库存：{stock.stock_qty}），当前目录价：{stock.price:.2f} 元。"
            ),
            data=stock.model_dump(mode="json"),
        )
    )
