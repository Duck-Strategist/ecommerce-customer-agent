"""Strict M2 offline annotations, independent of model and retrieval outputs."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from ecommerce_customer_agent.db.m2_catalog_seed import (
    M2_CATALOG_PRODUCTS,
    M2_CATALOG_SKUS,
    M2_PRICE_CHANGE_SCENARIO,
)
from ecommerce_customer_agent.db.m2_eval_seed import EVAL_PRODUCTS, EVAL_SKUS
from ecommerce_customer_agent.db.seed import SEED_PRODUCTS, SEED_SKUS
from ecommerce_customer_agent.rag.chunker import ManifestChunkEntry
from ecommerce_customer_agent.tools.presales import (
    CheckSkuStockInput,
    CompareProductsInput,
    GetProductByQueryInput,
)

PRODUCTS = {p.model_code: p for p in (*SEED_PRODUCTS, *M2_CATALOG_PRODUCTS, *EVAL_PRODUCTS)}
SKUS = {s.sku_id: s for s in (*SEED_SKUS, *M2_CATALOG_SKUS, *EVAL_SKUS)}
Facts = dict[str, dict[str, str | int | bool | None]]


class Sample(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    family_id: str = Field(pattern="^[a-z][a-z0-9-]{1,63}$")
    split: Literal["dev", "holdout"]
    query: str = Field(min_length=1, max_length=500, pattern=r"\S")


class CatalogSample(Sample):
    case_id: str = Field(pattern="^M2-CAT-[0-9]{3}$")
    scenario: Literal["baseline"]


class Spec(CatalogSample):
    category: Literal["spec"]
    expected_behavior: Literal["answer"]
    tool: Literal["get_product_by_query"]
    args: GetProductByQueryInput
    facts: Facts


class Comparison(CatalogSample):
    category: Literal["compare"]
    expected_behavior: Literal["answer"]
    tool: Literal["compare_products"]
    args: CompareProductsInput
    facts: Facts


class Clarification(CatalogSample):
    category: Literal["clarify"]
    expected_behavior: Literal["clarify"]
    tool: Literal["get_product_by_query"]
    args: GetProductByQueryInput
    candidates: list[str] = Field(min_length=2)


class Stock(Sample):
    case_id: str = Field(pattern="^M2-CAT-[0-9]{3}$")
    category: Literal["stock"]
    scenario: Literal["baseline", "price_change"]
    expected_behavior: Literal["answer"]
    tool: Literal["check_sku_stock"]
    args: CheckSkuStockInput
    price: str = Field(pattern=r"^\d+\.\d{2}$")
    stock_qty: int = Field(ge=0)
    historical_price: str | None = None


class Evidence(Sample):
    case_id: str = Field(pattern="^M2-RAG-[0-9]{3}$")
    category: Literal["manual", "wrong_model", "version", "no_evidence"]
    expected_behavior: Literal["answer_with_citation", "no_evidence"]
    product_model: str
    as_of: int = Field(ge=0)
    expected_chunk_ids: list[str]
    forbidden_chunk_ids: list[str]
    before_chunk_ids: list[str] | None = None

    def checkpoints(self) -> list[tuple[int, list[str], list[str]]]:
        """Return (UTC second, required evidence, excluded evidence) per observation."""
        current = (self.as_of, self.expected_chunk_ids, self.forbidden_chunk_ids)
        if self.before_chunk_ids is None:
            return [current]
        return [
            (self.as_of - 1, self.before_chunk_ids, self.expected_chunk_ids),
            current,
            (self.as_of + 1, self.expected_chunk_ids, self.forbidden_chunk_ids),
        ]


Catalog = Spec | Comparison | Clarification | Stock
Case = Annotated[Catalog | Evidence, Field(discriminator="category")]
CASE_SCHEMA = TypeAdapter(Case)


def catalog_error(case: Catalog) -> str | None:
    """Cross-check annotations directly against the seed definitions."""
    if isinstance(case, Stock):
        sku = SKUS.get(case.args.sku_id)
        if sku is None:
            return "unknown_sku"
        expected_price = sku.price
        if case.scenario == "price_change":
            change = M2_PRICE_CHANGE_SCENARIO
            if sku.sku_id != change.sku_id or case.historical_price != str(change.original_price):
                return "invalid_price_scenario"
            expected_price = change.new_price
        elif case.historical_price is not None:
            return "invalid_price_scenario"
        if case.price != str(expected_price) or case.stock_qty != sku.stock_qty:
            return "sku_fact_mismatch"
        return None

    if isinstance(case, Clarification):
        # The first dataset deliberately restricts ambiguous labels to model prefixes.
        prefix = case.args.query.upper().replace(" ", "").replace("-", "")
        matches = {code for code in PRODUCTS if code.replace("-", "").startswith(prefix)}
        if set(case.candidates) != matches or len(case.candidates) != len(matches):
            return "invalid_candidates"
        return None

    models = [case.args.query] if isinstance(case, Spec) else case.args.queries
    if set(models) != case.facts.keys() or len(models) != len(case.facts):
        return "model_argument_mismatch"
    keys = case.facts[models[0]].keys()
    for model, values in case.facts.items():
        if model not in PRODUCTS or not values or values.keys() != keys:
            return "invalid_spec_columns"
        for key, value in values.items():
            original = PRODUCTS[model].specs.get(key)
            if type(value) is not type(original) or value != original:
                return "spec_fact_mismatch"
    if any(all(values[key] is None for values in case.facts.values()) for key in keys):
        return "unsupported_spec"
    return None


def evidence_error(case: Evidence, chunks: dict[str, ManifestChunkEntry]) -> str | None:
    """Enforce eligibility of cited evidence, including both sides of a version boundary."""
    if case.product_model != "ALL" and case.product_model not in PRODUCTS:
        return "unknown_model"
    if bool(case.expected_chunk_ids) != (case.expected_behavior == "answer_with_citation"):
        return "invalid_behavior"
    if (case.category == "no_evidence" and case.expected_chunk_ids) or (
        case.category in ("wrong_model", "manual") and not case.expected_chunk_ids
    ):
        return "invalid_category"
    for instant, required, excluded in case.checkpoints():
        if set(required) & set(excluded):
            return "overlapping_evidence"
        refs = required + excluded
        if len(refs) != len(set(refs)):
            return "duplicate_chunk"
        if any(cid not in chunks for cid in refs):
            return "missing_chunk"
        for cid in required:
            chunk = chunks[cid]
            if chunk.status != "published":
                return "unpublished_chunk"
            if chunk.product_model not in ("ALL", case.product_model):
                return "wrong_model"
            if chunk.effective_from > instant:
                return "future_chunk"
            if chunk.effective_to is not None and instant >= chunk.effective_to:
                return "expired_chunk"
    if case.category == "wrong_model" and not any(
        chunks[cid].product_model not in ("ALL", case.product_model)
        for cid in case.forbidden_chunk_ids
    ):
        return "missing_model_trap"
    if case.before_chunk_ids is not None:
        if (
            case.category != "version"
            or not case.before_chunk_ids
            or not case.expected_chunk_ids
            or not set(case.before_chunk_ids).issubset(case.forbidden_chunk_ids)
        ):
            return "invalid_transition"
        old = [chunks[cid] for cid in case.before_chunk_ids]
        new = [chunks[cid] for cid in case.expected_chunk_ids]
        if (
            len({c.document_id for c in old + new}) != 1
            or any(c.effective_to != case.as_of for c in old)
            or any(c.effective_from != case.as_of for c in new)
        ):
            return "invalid_transition"
    return None
