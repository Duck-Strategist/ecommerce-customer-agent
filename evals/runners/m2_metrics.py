"""Independent evidence and task checks for PR-06.5. No LLM judge or prompt export."""

from __future__ import annotations

from math import ceil
from statistics import mean
from typing import Any

from ecommerce_customer_agent.graph.presales_agent import ALLOWED_PRESALES_TOOLS
from ecommerce_customer_agent.rag.filters import normalize_product_model
from ecommerce_customer_agent.rag.retriever import NO_EVIDENCE_MESSAGE, RetrievalResult
from evals.runners.m2_cases import (
    PRODUCTS,
    SKUS,
    Case,
    Clarification,
    Comparison,
    Evidence,
    Spec,
    Stock,
)


def argument_status(case: Case, args: dict[str, Any]) -> str:
    """Classify discrepancies without logging arbitrary model-supplied arguments."""
    if isinstance(case, Evidence):
        model = args.get("product_model")
        if model is None:
            return "omitted"
        try:
            code = normalize_product_model(model)
        except ValueError:
            return "invalid_model"
        if code == case.product_model:
            return "exact" if model == code else "normalized"
        if code.replace("-", "") == case.product_model.replace("-", ""):
            return "separator_mismatch"
        return "other_model" if code in PRODUCTS else "unknown_model"
    if isinstance(case, Stock) and args.get("sku_id") not in SKUS:
        return "unknown_sku"
    return "exact" if args == case.args.model_dump(exclude_none=True) else "different"


def assess_retrieval(
    result: RetrievalResult, required: list[str], forbidden: list[str]
) -> dict[str, Any]:
    ids = [e.chunk_id for e in result.evidence]
    ranks = [i for i, cid in enumerate(ids, 1) if cid in required]
    candidates = {c.chunk_id: c for c in result.calibration_candidates}
    return {
        "required": required,
        "returned": ids,
        "rrf_hits": len(set(required) & candidates.keys()),
        "forbidden": sorted(set(forbidden) & set(ids)),
        "forbidden_candidates": sorted(set(forbidden) & candidates.keys()),
        "recall": len(ranks) / len(required) if required else None,
        "rr": 1 / ranks[0] if ranks else (0 if required else None),
        "candidates": [
            [c.chunk_id, c.rrf_rank, c.rerank_rank, c.rerank_score] for c in candidates.values()
        ],
    }


def _facts_match(case: Spec | Comparison, data: dict[str, Any], answer: str) -> bool:
    products = [data.get("product") or {}] if isinstance(case, Spec) else data.get("models", [])
    actual = {p.get("model_code"): p.get("specs", {}) for p in products}
    if set(actual) != set(case.facts):
        return False
    for model, fields in case.facts.items():
        if model not in answer:
            return False
        for key, expected in fields.items():
            if actual[model].get(key) != expected:
                return False
            if expected is None:
                if f"{model}=未标注" not in answer:
                    return False
            elif isinstance(expected, bool):
                if ("：支持" if expected else "：不支持") not in answer:
                    return False
            elif isinstance(case, Comparison):
                if f"{model}={expected}" not in answer:
                    return False
            elif str(expected) not in answer:
                return False
    return True


def assess_agent(case: Case, state: dict[str, Any]) -> dict[str, Any]:
    intent = state.get("current_intent")
    proposal: dict[str, Any] = next(iter(state.get("proposed_tools", [])), {})
    tool = proposal.get("name")
    expected = "search_knowledge_base" if isinstance(case, Evidence) else case.tool
    outcome = state.get("outcome")
    result: dict[str, Any] = next(iter(state.get("tool_results", [])), {})
    data = result.get("data") or {}
    answer = state.get("final_response", "")
    cited = [item["chunk_id"] for item in state.get("citations", [])]
    retrieved = [item["chunk_id"] for item in data.get("evidence", [])]
    args = proposal.get("arguments") or {}
    evidence = {item["chunk_id"]: item for item in data.get("evidence", [])}
    matched_citations = all(
        c["chunk_id"] in evidence
        and all(
            c.get(k) == evidence[c["chunk_id"]].get(k)
            for k in ("document_id", "version", "section_title")
        )
        for c in state.get("citations", [])
    )
    if isinstance(case, Evidence):
        if case.expected_behavior == "no_evidence":
            grounded = answer == NO_EVIDENCE_MESSAGE and not cited
        else:
            grounded = (
                outcome == "found"
                and bool(answer)
                and set(case.expected_chunk_ids) <= set(cited) <= set(retrieved)
            )
        grounded = (
            grounded
            and matched_citations
            and not set(case.forbidden_chunk_ids).intersection(cited + retrieved)
            and result.get("ok") is True
        )
    elif isinstance(case, Clarification):
        grounded = outcome == "clarify" and all(c in answer for c in case.candidates)
    elif isinstance(case, Stock):
        grounded = (
            outcome == "found"
            and data.get("sku_id") == case.args.sku_id
            and str(data.get("price")) == case.price
            and data.get("stock_qty") == case.stock_qty
            and case.price in answer
            and f"实时库存：{case.stock_qty}）" in answer
        )
    else:
        grounded = outcome == "found" and _facts_match(case, data, answer)
    return {
        "case_id": case.case_id,
        "intent": intent,
        "outcome": outcome,
        "tool": tool if tool in ALLOWED_PRESALES_TOOLS else ("invalid" if tool else None),
        "expected_tool": expected,
        "tool_match": tool == expected,
        "argument_status": argument_status(case, args) if tool == expected else "wrong_tool",
        "query_rewritten": args.get("query") != case.query if isinstance(case, Evidence) else None,
        "tool_error": result.get("error_code"),
        "abstained": answer == NO_EVIDENCE_MESSAGE,
        "citation_metadata_valid": matched_citations,
        "returned": retrieved,
        "cited": cited,
        "flags": state.get("guardrail_flags", []),
        "passed": intent == "presales" and tool == expected and grounded,
    }


def summarize(rows: list[dict[str, Any]], agents: list[dict[str, Any]]) -> dict[str, Any]:
    positive = [r for r in rows if r["required"]]
    negative = [r for r in rows if not r["required"]]
    if not positive or not negative or not agents:
        raise ValueError("Incomplete evaluation")
    return {
        "checkpoints": len(rows),
        "answerable": len(positive),
        "dense_recall_at_15": mean(
            len(set(r["required"]) & set(r["dense"])) / len(r["required"]) for r in positive
        ),
        "sparse_recall_at_15": mean(
            len(set(r["required"]) & set(r["sparse"])) / len(r["required"]) for r in positive
        ),
        "rrf_recall_at_10": mean(r["rrf_hits"] / len(r["required"]) for r in positive),
        "recall_at_4": mean(r["recall"] for r in positive),
        "mrr_at_4": mean(r["rr"] for r in positive),
        "negative": len(negative),
        "correct_abstentions": sum(not r["returned"] for r in negative),
        "forbidden_hits": sum(len(r["forbidden"]) for r in rows),
        "agent_cases": len(agents),
        "presales_routes": sum(r["intent"] == "presales" for r in agents),
        "tool_matches": sum(r["tool_match"] for r in agents),
        "passed": sum(r["passed"] for r in agents),
        "p95_graph_ms": sorted(r["ms"] for r in agents)[ceil(len(agents) * 0.95) - 1],
    }
