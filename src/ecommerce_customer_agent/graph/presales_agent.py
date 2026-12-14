"""Strongly isolated Presales & Knowledge RAG subgraph nodes (SPEC §3, §4.2, §6.1)."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ValidationError
from sqlalchemy.exc import SQLAlchemyError

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.graph.llm import (
    STOCK_TERMS,
    AgentLLMClient,
    PresalesToolProposal,
    _extract_ambiguous_family,
    _extract_explicit_models,
    _is_knowledge_question,
    _is_policy_question,
    explicit_sku_ids,
)
from ecommerce_customer_agent.graph.state import MAX_TURN_HOPS, AgentState
from ecommerce_customer_agent.observability.masking import REDACTED, mask_value
from ecommerce_customer_agent.prompts import load_prompts
from ecommerce_customer_agent.rag.retriever import (
    NO_EVIDENCE_MESSAGE,
    HybridKnowledgeRetriever,
)
from ecommerce_customer_agent.services.catalog_service import CatalogService
from ecommerce_customer_agent.services.context_snapshot import ContextSnapshotService
from ecommerce_customer_agent.tools.knowledge import SearchKnowledgeBaseInput, search_knowledge_base
from ecommerce_customer_agent.tools.presales import (
    CheckSkuStockInput,
    GetProductByQueryInput,
    check_sku_stock,
    compare_products,
    get_product_by_query,
)

_SINGLE_PRODUCT_INPUTS: dict[str, type[BaseModel]] = {
    "get_product_by_query": GetProductByQueryInput,
    "check_sku_stock": CheckSkuStockInput,
    "search_knowledge_base": SearchKnowledgeBaseInput,
}
_SPEC_TERMS = ("规格", "参数", "材质", "材料", "磁吸", "芯片", "蓝牙版本", "重量", "内存", "容量")


async def _ground_proposal(
    proposal: PresalesToolProposal, text: str, catalog: CatalogService
) -> PresalesToolProposal:
    """Bind single-product proposals to the current turn before calling a read tool."""
    schema = _SINGLE_PRODUCT_INPUTS.get(proposal.tool_name or "")
    args = proposal.arguments or {}
    if schema is not None:
        try:
            schema.model_validate(args)
        except ValidationError:
            # Never turn forged identity/filters or malformed input into a valid call.
            # The original tool emits its normal structured rejection.
            return proposal
    elif proposal.tool_name is not None or args:
        return proposal

    models = _extract_explicit_models(text)
    if len(models) > 1:
        if proposal.tool_name == "check_sku_stock":
            return PresalesToolProposal(
                None, None, load_prompts().safe_fallbacks["presales_clarify_sku"]
            )
        return proposal
    model = models[0] if models else None
    family = None if model else _extract_ambiguous_family(text)
    supplied = explicit_sku_ids(text)
    if family and not supplied:
        # Do not let the LLM or purchase history fill in a missing model suffix.
        return PresalesToolProposal("get_product_by_query", {"query": family})
    if (
        _is_policy_question(text.lower())
        and not model
        and proposal.tool_name == "search_knowledge_base"
    ):
        return PresalesToolProposal("search_knowledge_base", {"query": args["query"]})

    technical = _is_knowledge_question(text, text.lower())
    stock = any(term in text for term in STOCK_TERMS)
    if proposal.tool_name == "check_sku_stock" or (stock and not technical):
        clarify = PresalesToolProposal(
            None, None, load_prompts().safe_fallbacks["presales_clarify_sku"]
        )
        if not model and not supplied:
            return clarify if proposal.tool_name == "check_sku_stock" else proposal
        sku = await catalog.resolve_stock_sku(
            text=text, model=model, family=family, supplied_ids=supplied
        )
        if sku:
            return PresalesToolProposal("check_sku_stock", {"sku_id": sku})
        return clarify

    if model:
        if proposal.tool_name == "search_knowledge_base":
            if technical or not any(term in text for term in _SPEC_TERMS):
                return PresalesToolProposal(
                    "search_knowledge_base", {"query": args["query"], "product_model": model}
                )
        elif technical:
            return proposal
        return PresalesToolProposal("get_product_by_query", {"query": model})
    return proposal


CATALOG_SERVICE_CONFIG_KEY = "catalog_service"
CONTEXT_SNAPSHOT_SERVICE_CONFIG_KEY = "context_snapshot_service"
KNOWLEDGE_RETRIEVER_CONFIG_KEY = "knowledge_retriever"
AS_OF_CONFIG_KEY = "as_of"

ALLOWED_PRESALES_TOOLS: frozenset[str] = frozenset(
    {
        "get_product_by_query",
        "compare_products",
        "check_sku_stock",
        "search_knowledge_base",
    }
)

_FORBIDDEN_PROPOSED_KEYS: frozenset[str] = frozenset(
    {
        "user_id",
        "role",
        "scope",
        "principal",
        "thread_id",
        "conversation_id",
        "actor_id",
        "actor_type",
        "as_of",
        "filter",
        "filters",
        "status",
        "effective_from",
        "effective_to",
        "doc_type",
        "policy_only",
        "collection_name",
        "rerank_score_threshold",
        "threshold",
        "top_k",
    }
)


def sanitize_presales_proposed_args(raw_args: dict[str, Any]) -> dict[str, Any]:
    """Mask PII and redact forbidden identity/filter override keys before storing in state."""
    sanitized: dict[str, Any] = {}
    for k, v in raw_args.items():
        if k in _FORBIDDEN_PROPOSED_KEYS:
            sanitized[k] = REDACTED
        else:
            sanitized[k] = mask_value(v, key_hint=k)
    return sanitized


def resolve_presales_deps(
    config: RunnableConfig,
    *,
    default_catalog_service: CatalogService | None = None,
    default_context_snapshot_service: ContextSnapshotService | None = None,
    default_knowledge_retriever: HybridKnowledgeRetriever | None = None,
) -> tuple[
    CatalogService | None,
    ContextSnapshotService | None,
    HybridKnowledgeRetriever | None,
]:
    """Resolve optional presales & RAG runtime dependencies from RunnableConfig."""
    configurable = config.get("configurable", {})
    catalog_service = configurable.get(CATALOG_SERVICE_CONFIG_KEY) or default_catalog_service
    snapshot_service = (
        configurable.get(CONTEXT_SNAPSHOT_SERVICE_CONFIG_KEY) or default_context_snapshot_service
    )
    knowledge_retriever = (
        configurable.get(KNOWLEDGE_RETRIEVER_CONFIG_KEY) or default_knowledge_retriever
    )
    return catalog_service, snapshot_service, knowledge_retriever


def resolve_turn_as_of(config: RunnableConfig) -> int:
    """Fix a single UTC epoch second for both retrieval and citation verification."""
    configurable = config.get("configurable", {})
    raw_as_of = configurable.get(AS_OF_CONFIG_KEY)
    if isinstance(raw_as_of, int) and not isinstance(raw_as_of, bool) and raw_as_of > 0:
        return raw_as_of
    return int(time.time())


async def run_presales_agent_node(
    state: AgentState,
    config: RunnableConfig,
    *,
    principal: Principal,
    llm: AgentLLMClient,
    catalog_service: CatalogService | None,
    knowledge_retriever: HybridKnowledgeRetriever | None,
) -> dict[str, Any]:
    """Execute one strictly isolated presales catalog or knowledge retrieval tool call.

    Retrieved knowledge chunks are treated strictly as untrusted data and NEVER looped back
    to trigger additional tool calls.
    """
    prompts = load_prompts()
    hops = int(state.get("turn_guard_counter", 0)) + 1
    if hops > MAX_TURN_HOPS:
        return {
            "turn_guard_counter": hops,
            "outcome": "max_hops_exceeded",
            "final_response": prompts.safe_fallbacks["max_hops_exceeded"],
            "guardrail_flags": [*state.get("guardrail_flags", []), "max_hops_exceeded"],
            "citations": [],
        }

    turn_as_of = resolve_turn_as_of(config)
    masked_input = str(state.get("turn_input_text", ""))
    rolling_summary = str(state.get("rolling_summary", ""))
    user_context_snapshot = str(state.get("user_context_snapshot", ""))

    proposal = await llm.plan_presales_query(
        masked_input=masked_input,
        rolling_summary=rolling_summary,
        user_context_snapshot=user_context_snapshot,
    )

    if principal.role == "customer" and catalog_service is not None:
        try:
            proposal = await _ground_proposal(proposal, masked_input, catalog_service)
        except SQLAlchemyError:
            return {
                "turn_guard_counter": hops,
                "outcome": "no_result",
                "final_response": prompts.safe_fallbacks["catalog_unavailable"],
                "citations": [],
            }

    if proposal.tool_name is None:
        return {
            "turn_guard_counter": hops,
            "outcome": "clarify",
            "final_response": proposal.clarify_message
            or prompts.safe_fallbacks["presales_clarify_model"],
            "citations": [],
        }

    # Strict tool isolation: Presales Sub-Agent can ONLY call the 4 read-only presales tools.
    if proposal.tool_name not in ALLOWED_PRESALES_TOOLS:
        return {
            "turn_guard_counter": hops,
            "proposed_tools": [
                {
                    "name": proposal.tool_name,
                    "arguments": mask_value(proposal.arguments),
                }
            ],
            "outcome": "invalid_tool_args",
            "final_response": prompts.safe_fallbacks["presales_tool_invalid_args"],
            "guardrail_flags": [*state.get("guardrail_flags", []), "disallowed_tool"],
            "guardrailed": True,
            "citations": [],
        }

    raw_args = proposal.arguments if isinstance(proposal.arguments, dict) else {}
    proposed_entry = {
        "name": proposal.tool_name,
        "arguments": sanitize_presales_proposed_args(raw_args),
    }

    if proposal.tool_name == "search_knowledge_base":
        if knowledge_retriever is None:
            return {
                "turn_guard_counter": hops,
                "proposed_tools": [proposed_entry],
                "outcome": "disabled_feature",
                "final_response": prompts.safe_fallbacks["knowledge_unavailable"],
                "citations": [],
            }

        policy_only = _is_policy_question(masked_input.lower()) and not raw_args.get(
            "product_model"
        )
        tool_res = await search_knowledge_base(
            raw_args,
            principal=principal,
            retriever=knowledge_retriever,
            as_of=turn_as_of,
            policy_only=policy_only,
        )
        tool_res_dump = tool_res.model_dump(mode="json")

        if tool_res.ok and tool_res.error_code == "no_evidence":
            return {
                "turn_guard_counter": hops,
                "proposed_tools": [proposed_entry],
                "tool_results": [tool_res_dump],
                "outcome": "no_result",
                "final_response": NO_EVIDENCE_MESSAGE,
                "citations": [],
            }

        if tool_res.ok and tool_res.data is not None:
            evidence_items = list(tool_res.data.get("evidence") or [])
            return {
                "turn_guard_counter": hops,
                "proposed_tools": [proposed_entry],
                "tool_results": [tool_res_dump],
                "tool_facts": [
                    {
                        "_presales_tool": "search_knowledge_base",
                        "as_of": turn_as_of,
                        "payload": tool_res.data,
                    }
                ],
                "citations": evidence_items,
                "outcome": "found",
            }

        if tool_res.error_code in (
            "forged_identity_argument",
            "forged_filter_argument",
            "invalid_arguments",
            "forbidden_role",
        ):
            return {
                "turn_guard_counter": hops,
                "proposed_tools": [proposed_entry],
                "tool_results": [tool_res_dump],
                "outcome": "invalid_tool_args",
                "final_response": prompts.safe_fallbacks["presales_tool_invalid_args"],
                "guardrail_flags": [*state.get("guardrail_flags", []), str(tool_res.error_code)],
                "guardrailed": True,
                "citations": [],
            }

        return {
            "turn_guard_counter": hops,
            "proposed_tools": [proposed_entry],
            "tool_results": [tool_res_dump],
            "outcome": "no_result",
            "final_response": prompts.safe_fallbacks["knowledge_unavailable"],
            "citations": [],
        }

    # Catalog tools: get_product_by_query, compare_products, check_sku_stock
    if catalog_service is None:
        return {
            "turn_guard_counter": hops,
            "proposed_tools": [proposed_entry],
            "outcome": "disabled_feature",
            "final_response": prompts.safe_fallbacks["feature_disabled_m1"],
            "citations": [],
        }

    if proposal.tool_name == "compare_products":
        tool_res = await compare_products(
            raw_args,
            principal=principal,
            catalog_service=catalog_service,
        )
    elif proposal.tool_name == "check_sku_stock":
        tool_res = await check_sku_stock(
            raw_args,
            principal=principal,
            catalog_service=catalog_service,
        )
    else:
        tool_res = await get_product_by_query(
            raw_args,
            principal=principal,
            catalog_service=catalog_service,
        )
    tool_res_dump = tool_res.model_dump(mode="json")

    if tool_res.ok and tool_res.data is not None:
        return {
            "turn_guard_counter": hops,
            "proposed_tools": [proposed_entry],
            "tool_results": [tool_res_dump],
            "tool_facts": [
                {
                    "_presales_tool": proposal.tool_name,
                    "payload": tool_res.data,
                }
            ],
            "citations": [],
            "outcome": "found",
        }

    if tool_res.error_code == "ambiguous_product_query":
        return {
            "turn_guard_counter": hops,
            "proposed_tools": [proposed_entry],
            "tool_results": [tool_res_dump],
            "outcome": "clarify",
            "final_response": tool_res.summary,
            "citations": [],
        }

    if tool_res.error_code in ("product_not_found", "sku_not_found", "insufficient_models"):
        fallback_key = (
            "sku_not_found" if tool_res.error_code == "sku_not_found" else "product_not_found"
        )
        return {
            "turn_guard_counter": hops,
            "proposed_tools": [proposed_entry],
            "tool_results": [tool_res_dump],
            "outcome": "no_result",
            "final_response": tool_res.summary or prompts.safe_fallbacks[fallback_key],
            "citations": [],
        }

    if tool_res.error_code in (
        "forged_identity_argument",
        "invalid_arguments",
        "forbidden_role",
    ):
        return {
            "turn_guard_counter": hops,
            "proposed_tools": [proposed_entry],
            "tool_results": [tool_res_dump],
            "outcome": "invalid_tool_args",
            "final_response": prompts.safe_fallbacks["presales_tool_invalid_args"],
            "guardrail_flags": [*state.get("guardrail_flags", []), str(tool_res.error_code)],
            "guardrailed": True,
            "citations": [],
        }

    return {
        "turn_guard_counter": hops,
        "proposed_tools": [proposed_entry],
        "tool_results": [tool_res_dump],
        "outcome": "no_result",
        "final_response": prompts.safe_fallbacks["product_not_found"],
        "citations": [],
    }


async def run_compose_presales_node(
    state: AgentState,
    *,
    llm: AgentLLMClient,
) -> dict[str, Any]:
    """Compose a grounded presales catalog or knowledge draft for output guardrail verification."""
    hops = int(state.get("turn_guard_counter", 0)) + 1
    facts = state.get("tool_facts", [])
    if not facts:
        return {"turn_guard_counter": hops, "llm_draft": ""}

    fact_entry = facts[0]
    tool_name = str(fact_entry.get("_presales_tool", "get_product_by_query"))
    payload = fact_entry.get("payload")
    if not isinstance(payload, dict):
        return {"turn_guard_counter": hops, "llm_draft": ""}

    draft = await llm.compose_presales_response(
        masked_input=str(state.get("turn_input_text", "")),
        tool_name=tool_name,
        tool_facts=payload,
    )
    return {"turn_guard_counter": hops, "llm_draft": draft}


__all__ = [
    "ALLOWED_PRESALES_TOOLS",
    "AS_OF_CONFIG_KEY",
    "CATALOG_SERVICE_CONFIG_KEY",
    "CONTEXT_SNAPSHOT_SERVICE_CONFIG_KEY",
    "KNOWLEDGE_RETRIEVER_CONFIG_KEY",
    "resolve_presales_deps",
    "resolve_turn_as_of",
    "run_compose_presales_node",
    "run_presales_agent_node",
    "sanitize_presales_proposed_args",
]
