"""Guarded LangGraph Order Lookup workflow (SPEC §3, §5.2, §6.1, M1 PR-07)."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.graph.llm import AgentLLMClient
from ecommerce_customer_agent.graph.state import (
    MAX_TURN_HOPS,
    ROLLING_SUMMARY_TRIGGER_MESSAGES,
    AgentState,
)
from ecommerce_customer_agent.guardrails.input_guardrail import check_input_guardrail
from ecommerce_customer_agent.guardrails.output_guardrail import (
    validate_and_finalize_order_list_response,
    validate_and_finalize_order_response,
    validate_and_finalize_shipment_response,
    validate_generic_response,
)
from ecommerce_customer_agent.observability.masking import REDACTED, mask_text, mask_value
from ecommerce_customer_agent.prompts import load_prompts
from ecommerce_customer_agent.services.order_service import OrderService
from ecommerce_customer_agent.tools.orders import (
    get_order_detail,
    get_shipment_tracking,
    list_user_orders,
)

PRINCIPAL_CONFIG_KEY = "principal"
ORDER_SERVICE_CONFIG_KEY = "order_service"
LLM_CLIENT_CONFIG_KEY = "llm_client"
_FORBIDDEN_IDENTITY_KEYS: frozenset[str] = frozenset(
    {"user_id", "role", "scope", "principal", "thread_id", "conversation_id"}
)
_ALLOWED_ORDER_TOOLS: frozenset[str] = frozenset(
    {"get_order_detail", "list_user_orders", "get_shipment_tracking"}
)


def _sanitize_proposed_args(raw_args: dict[str, Any]) -> dict[str, Any]:
    """Mask PII and redact any forbidden forged identity fields before storing in AgentState."""
    sanitized: dict[str, Any] = {}
    for k, v in raw_args.items():
        if k in _FORBIDDEN_IDENTITY_KEYS:
            sanitized[k] = REDACTED
        else:
            sanitized[k] = mask_value(v, key_hint=k)
    return sanitized


def _resolve_runtime_deps(
    config: RunnableConfig,
    *,
    default_llm: AgentLLMClient | None,
    default_order_service: OrderService | None,
) -> tuple[Principal, AgentLLMClient, OrderService]:
    configurable = config.get("configurable", {})
    principal = configurable.get(PRINCIPAL_CONFIG_KEY)
    if not isinstance(principal, Principal):
        raise PermissionError("Missing server-verified Principal in RunnableConfig")

    llm = configurable.get(LLM_CLIENT_CONFIG_KEY) or default_llm
    if llm is None:
        raise RuntimeError("Missing AgentLLMClient in graph configuration")

    order_service = configurable.get(ORDER_SERVICE_CONFIG_KEY) or default_order_service
    if order_service is None:
        raise RuntimeError("Missing OrderService in graph configuration")

    return principal, llm, order_service


def build_order_lookup_graph(
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    default_llm: AgentLLMClient | None = None,
    default_order_service: OrderService | None = None,
) -> Any:
    """Compile the M1 guarded LangGraph order lookup workflow.

    Graph topology:
      prepare_turn -> input_guardrail -> (blocked -> output_guardrail | stateful_router)
      stateful_router -> (order -> order_query_agent | disabled -> output_guardrail)
      order_query_agent -> (found -> compose_explanation -> output_guardrail | output_guardrail)
      output_guardrail -> END
    """
    prompts = load_prompts()

    async def prepare_turn_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        principal, llm, _ = _resolve_runtime_deps(
            config,
            default_llm=default_llm,
            default_order_service=default_order_service,
        )
        messages: list[BaseMessage] = list(state.get("messages", []))
        last_human = next(
            (m for m in reversed(messages) if isinstance(m, HumanMessage)),
            None,
        )
        raw_text = str(last_human.content) if last_human is not None else ""
        masked_input = mask_text(raw_text)

        rolling_summary = str(state.get("rolling_summary", ""))
        if len(messages) > ROLLING_SUMMARY_TRIGGER_MESSAGES:
            older_texts = [str(m.content) for m in messages[:-ROLLING_SUMMARY_TRIGGER_MESSAGES]]
            if older_texts:
                rolling_summary = await llm.summarize_history(masked_messages=older_texts)

        # Reset per-turn facts, citations, flags, and hop counter on every turn
        return {
            "user_id": principal.user_id,
            "user_context_snapshot": "",  # M1 spec: empty snapshot
            "rolling_summary": rolling_summary,
            "response_risk_level": "high",  # M1 defaults all replies to buffered high-risk path
            "turn_guard_counter": 1,
            "tool_facts": [],
            "citations": [],
            "guardrail_flags": [],
            "turn_input_text": masked_input,
            "proposed_tools": [],
            "tool_results": [],
            "llm_draft": "",
            "outcome": None,
            "blocked_stage": None,
            "final_response": "",
            "guardrailed": False,
        }

    async def input_guardrail_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        hops = int(state.get("turn_guard_counter", 0)) + 1
        if hops > MAX_TURN_HOPS:
            return {
                "turn_guard_counter": hops,
                "current_intent": "blocked",
                "outcome": "max_hops_exceeded",
                "final_response": prompts.safe_fallbacks["max_hops_exceeded"],
                "guardrail_flags": [*state.get("guardrail_flags", []), "max_hops_exceeded"],
            }

        masked_input = str(state.get("turn_input_text", ""))
        check = check_input_guardrail(masked_input)
        if check.blocked:
            return {
                "turn_guard_counter": hops,
                "current_intent": "blocked",
                "outcome": "blocked",
                "blocked_stage": "input_guardrail",
                "final_response": prompts.safe_fallbacks["blocked_input"],
                "guardrail_flags": [*state.get("guardrail_flags", []), *check.flags],
                "guardrailed": True,
            }

        return {"turn_guard_counter": hops}

    def route_after_input_guardrail(state: AgentState) -> str:
        if state.get("outcome") in ("blocked", "max_hops_exceeded"):
            return "output_guardrail"
        return "stateful_router"

    async def stateful_router_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        hops = int(state.get("turn_guard_counter", 0)) + 1
        if hops > MAX_TURN_HOPS:
            return {
                "turn_guard_counter": hops,
                "current_intent": "blocked",
                "outcome": "max_hops_exceeded",
                "final_response": prompts.safe_fallbacks["max_hops_exceeded"],
                "guardrail_flags": [*state.get("guardrail_flags", []), "max_hops_exceeded"],
            }

        _, llm, _ = _resolve_runtime_deps(
            config,
            default_llm=default_llm,
            default_order_service=default_order_service,
        )
        decision = await llm.route_intent(
            masked_input=str(state.get("turn_input_text", "")),
            rolling_summary=str(state.get("rolling_summary", "")),
        )
        if decision.blocked or decision.intent == "blocked":
            return {
                "turn_guard_counter": hops,
                "current_intent": "blocked",
                "outcome": "blocked",
                "blocked_stage": "input_guardrail",
                "final_response": prompts.safe_fallbacks["blocked_input"],
                "guardrail_flags": [*state.get("guardrail_flags", []), "router_blocked"],
                "guardrailed": True,
            }

        if decision.intent != "order":
            return {
                "turn_guard_counter": hops,
                "current_intent": decision.intent,
                "outcome": "disabled_feature",
                "final_response": prompts.safe_fallbacks["feature_disabled_m1"],
            }

        return {
            "turn_guard_counter": hops,
            "current_intent": "order",
        }

    def route_after_router(state: AgentState) -> str:
        if state.get("current_intent") == "order" and state.get("outcome") is None:
            return "order_query_agent"
        return "output_guardrail"

    async def order_query_agent_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        hops = int(state.get("turn_guard_counter", 0)) + 1
        if hops > MAX_TURN_HOPS:
            return {
                "turn_guard_counter": hops,
                "outcome": "max_hops_exceeded",
                "final_response": prompts.safe_fallbacks["max_hops_exceeded"],
                "guardrail_flags": [*state.get("guardrail_flags", []), "max_hops_exceeded"],
            }

        principal, llm, order_service = _resolve_runtime_deps(
            config,
            default_llm=default_llm,
            default_order_service=default_order_service,
        )
        proposal = await llm.plan_order_query(
            masked_input=str(state.get("turn_input_text", "")),
            rolling_summary=str(state.get("rolling_summary", "")),
        )

        # Missing order_id -> clarify without guessing or calling tools
        if proposal.tool_name is None:
            return {
                "turn_guard_counter": hops,
                "outcome": "clarify",
                "final_response": proposal.clarify_message
                or prompts.safe_fallbacks["clarify_order_id"],
            }

        # Order Sub-Agent is strictly isolated to read-only order/shipment tools (SPEC §3.3)
        if proposal.tool_name not in _ALLOWED_ORDER_TOOLS:
            return {
                "turn_guard_counter": hops,
                "proposed_tools": [
                    {
                        "name": proposal.tool_name,
                        "arguments": mask_value(proposal.arguments),
                    }
                ],
                "outcome": "invalid_tool_args",
                "final_response": prompts.safe_fallbacks["invalid_tool_args"],
                "guardrail_flags": [*state.get("guardrail_flags", []), "disallowed_tool"],
                "guardrailed": True,
            }

        raw_args = proposal.arguments if isinstance(proposal.arguments, dict) else {}
        proposed_entry = {
            "name": proposal.tool_name,
            "arguments": _sanitize_proposed_args(raw_args),
        }

        if proposal.tool_name == "list_user_orders":
            tool_res = await list_user_orders(
                raw_args,
                principal=principal,
                order_service=order_service,
            )
        elif proposal.tool_name == "get_shipment_tracking":
            tool_res = await get_shipment_tracking(
                raw_args,
                principal=principal,
                order_service=order_service,
            )
        else:
            tool_res = await get_order_detail(
                raw_args,
                principal=principal,
                order_service=order_service,
            )
        tool_res_dump = tool_res.model_dump(mode="json")

        if tool_res.ok and tool_res.data is not None:
            return {
                "turn_guard_counter": hops,
                "proposed_tools": [proposed_entry],
                "tool_results": [tool_res_dump],
                "tool_facts": [tool_res.data],
                "outcome": "found",
            }

        if tool_res.error_code == "feature_disabled":
            return {
                "turn_guard_counter": hops,
                "proposed_tools": [proposed_entry],
                "tool_results": [tool_res_dump],
                "outcome": "disabled_feature",
                "final_response": prompts.safe_fallbacks["shipment_feature_disabled"],
            }

        if tool_res.error_code == "order_not_found":
            return {
                "turn_guard_counter": hops,
                "proposed_tools": [proposed_entry],
                "tool_results": [tool_res_dump],
                "outcome": "no_result",
                "final_response": prompts.safe_fallbacks["order_not_found"],
            }

        if tool_res.error_code in ("forged_identity_argument", "invalid_arguments"):
            return {
                "turn_guard_counter": hops,
                "proposed_tools": [proposed_entry],
                "tool_results": [tool_res_dump],
                "outcome": "invalid_tool_args",
                "final_response": prompts.safe_fallbacks["invalid_tool_args"],
                "guardrail_flags": [*state.get("guardrail_flags", []), str(tool_res.error_code)],
                "guardrailed": True,
            }

        return {
            "turn_guard_counter": hops,
            "proposed_tools": [proposed_entry],
            "tool_results": [tool_res_dump],
            "outcome": "no_result",
            "final_response": prompts.safe_fallbacks["order_not_found"],
        }

    def route_after_order_agent(state: AgentState) -> str:
        if state.get("outcome") == "found":
            return "compose_explanation"
        return "output_guardrail"

    async def compose_explanation_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        hops = int(state.get("turn_guard_counter", 0)) + 1
        _, llm, _ = _resolve_runtime_deps(
            config,
            default_llm=default_llm,
            default_order_service=default_order_service,
        )
        facts = state.get("tool_facts", [])
        if not facts:
            return {"turn_guard_counter": hops, "llm_draft": ""}

        draft = await llm.compose_order_explanation(
            masked_input=str(state.get("turn_input_text", "")),
            tool_facts=facts[0],
        )
        return {"turn_guard_counter": hops, "llm_draft": draft}

    async def output_guardrail_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        hops = int(state.get("turn_guard_counter", 0)) + 1
        existing_flags = list(state.get("guardrail_flags", []))
        was_guardrailed = bool(state.get("guardrailed", False))

        if state.get("outcome") == "found" and state.get("tool_facts"):
            fact = state["tool_facts"][0]
            draft = str(state.get("llm_draft", ""))
            if "orders" in fact:
                checked = validate_and_finalize_order_list_response(fact, draft)
            elif "shipped" in fact:
                checked = validate_and_finalize_shipment_response(fact, draft)
            else:
                checked = validate_and_finalize_order_response(fact, draft)
            final_text = checked.safe_content
            flags = [*existing_flags, *checked.flags]
            guardrailed = was_guardrailed or checked.guardrailed
        else:
            raw_reply = str(state.get("final_response", "")).strip()
            if not raw_reply:
                raw_reply = prompts.safe_fallbacks["order_not_found"]
            checked = validate_generic_response(raw_reply)
            final_text = checked.safe_content
            flags = [*existing_flags, *checked.flags]
            guardrailed = was_guardrailed or checked.guardrailed

        cmid = str(state.get("client_message_id", "turn"))
        ai_msg = AIMessage(id=f"a:{cmid}", content=final_text)
        return {
            "turn_guard_counter": hops,
            "final_response": final_text,
            "guardrail_flags": flags,
            "guardrailed": guardrailed,
            "messages": [ai_msg],
        }

    builder: StateGraph[Any] = StateGraph(AgentState)
    builder.add_node("prepare_turn", prepare_turn_node)
    builder.add_node("input_guardrail", input_guardrail_node)
    builder.add_node("stateful_router", stateful_router_node)
    builder.add_node("order_query_agent", order_query_agent_node)
    builder.add_node("compose_explanation", compose_explanation_node)
    builder.add_node("output_guardrail", output_guardrail_node)

    builder.add_edge(START, "prepare_turn")
    builder.add_edge("prepare_turn", "input_guardrail")
    builder.add_conditional_edges(
        "input_guardrail",
        route_after_input_guardrail,
        {
            "output_guardrail": "output_guardrail",
            "stateful_router": "stateful_router",
        },
    )
    builder.add_conditional_edges(
        "stateful_router",
        route_after_router,
        {
            "order_query_agent": "order_query_agent",
            "output_guardrail": "output_guardrail",
        },
    )
    builder.add_conditional_edges(
        "order_query_agent",
        route_after_order_agent,
        {
            "compose_explanation": "compose_explanation",
            "output_guardrail": "output_guardrail",
        },
    )
    builder.add_edge("compose_explanation", "output_guardrail")
    builder.add_edge("output_guardrail", END)

    return builder.compile(checkpointer=checkpointer)
