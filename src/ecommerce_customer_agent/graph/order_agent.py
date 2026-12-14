"""Guarded LangGraph Order Lookup workflow (SPEC §3, §5.2, §6.1, M1 PR-07)."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.graph.checkpointer import THREAD_LEASE_CONFIG_KEY
from ecommerce_customer_agent.graph.focus import (
    FLOW_STEP_AWAITING_CONFIRMATION,
    FLOW_TYPE_ADDRESS_CHANGE,
    advance_idle_suspended_flows,
    build_transient_turn_reset,
    is_explicit_continue,
    normalize_flow,
    normalize_suspended_flows,
    pop_suspended_flow_lifo,
    suspend_active_flow,
)
from ecommerce_customer_agent.graph.llm import AgentLLMClient
from ecommerce_customer_agent.graph.presales_agent import (
    AS_OF_CONFIG_KEY,
    CATALOG_SERVICE_CONFIG_KEY,
    CONTEXT_SNAPSHOT_SERVICE_CONFIG_KEY,
    KNOWLEDGE_RETRIEVER_CONFIG_KEY,
    resolve_presales_deps,
    resolve_turn_as_of,
    run_compose_presales_node,
    run_presales_agent_node,
)
from ecommerce_customer_agent.graph.state import (
    MAX_TURN_HOPS,
    ROLLING_SUMMARY_TRIGGER_MESSAGES,
    AgentState,
)
from ecommerce_customer_agent.guardrails.input_guardrail import check_input_guardrail
from ecommerce_customer_agent.guardrails.output_guardrail import (
    validate_and_finalize_catalog_response,
    validate_and_finalize_knowledge_response,
    validate_and_finalize_order_list_response,
    validate_and_finalize_order_response,
    validate_and_finalize_shipment_response,
    validate_generic_response,
)
from ecommerce_customer_agent.observability.masking import REDACTED, mask_text, mask_value
from ecommerce_customer_agent.prompts import load_prompts
from ecommerce_customer_agent.rag.retriever import HybridKnowledgeRetriever
from ecommerce_customer_agent.services.address_change import (
    ADDRESS_PLACEHOLDER,
    AddressChangeExecutionService,
    AddressChangePreparationService,
    AddressIntakeResult,
    build_confirmation_summary_marker,
)
from ecommerce_customer_agent.services.catalog_service import CatalogService
from ecommerce_customer_agent.services.context_snapshot import ContextSnapshotService
from ecommerce_customer_agent.services.order_service import OrderService
from ecommerce_customer_agent.services.thread_lease import LeaseLostError, ThreadLease
from ecommerce_customer_agent.tools.address_change import (
    execute_address_change,
    prepare_address_change_confirmation,
)
from ecommerce_customer_agent.tools.orders import (
    get_order_detail,
    get_shipment_tracking,
    list_user_orders,
)

PRINCIPAL_CONFIG_KEY = "principal"
ORDER_SERVICE_CONFIG_KEY = "order_service"
LLM_CLIENT_CONFIG_KEY = "llm_client"
ADDRESS_INTAKE_CONFIG_KEY = "address_intake"
ADDRESS_PREP_SERVICE_CONFIG_KEY = "address_prep_service"
ADDRESS_EXEC_SERVICE_CONFIG_KEY = "address_exec_service"
LAST_CONFIRMATION_SUMMARY_ID_CONFIG_KEY = "last_confirmation_summary_id"
TRACE_ID_CONFIG_KEY = "trace_id"

_FORBIDDEN_IDENTITY_KEYS: frozenset[str] = frozenset(
    {"user_id", "role", "scope", "principal", "thread_id", "conversation_id"}
)
_ALLOWED_ORDER_TOOLS: frozenset[str] = frozenset(
    {
        "get_order_detail",
        "list_user_orders",
        "get_shipment_tracking",
        "prepare_address_change_confirmation",
    }
)
_ORDER_ID_RE = re.compile(r"\b(ORD-[A-Za-z0-9_-]{1,32})\b", re.IGNORECASE)
_TOPIC_SWITCH_BLOCKER_KEYWORDS: tuple[str, ...] = (
    "物流",
    "快递",
    "运单",
    "轨迹",
    "到哪",
    "派送",
    "退款",
    "退货",
    "换货",
    "售后",
    "参数",
    "对比",
    "比较",
    "库存",
    "有货",
    "缺货",
    "报价",
    "多少钱",
    "报错",
    "故障",
    "怎么",
    "为什么",
    "政策",
    "人工",
    "投诉",
    "？",
    "?",
    "吗",
)
_ADDRESS_CHANGE_REQUEST_KEYWORDS: tuple[str, ...] = (
    "改地址",
    "修改地址",
    "改收货地址",
    "修改收货地址",
    "换地址",
    "更换地址",
    "换收货地址",
    "改址",
    "变更地址",
    "改一下地址",
    "把地址改",
    "收货地址改",
    "地址改为",
    "地址改成",
    "地址换成",
    ADDRESS_PLACEHOLDER,
)
_STRIP_PUNCT_RE = re.compile(r"[\s,，。!！;；、.~～\"'“”‘’]+")
_EXPLICIT_DECLINE_RE = re.compile(
    r"^(?:好的|好|我|先|还是|算了|抱歉|不好意思)*"
    r"(?:取消(?:修改|改址|改地址|变更|确认)?|"
    r"不改了|不要改了|不用改了|不修改了|暂不修改|放弃(?:修改|改址|改地址)?|"
    r"拒绝(?:修改|改址|改地址)?|不确认|算了)+"
    r"(?:订单\s*ORD-[A-Za-z0-9_-]+|ORD-[A-Za-z0-9_-]+)?$",
    re.IGNORECASE,
)
_EXPLICIT_CONFIRM_RE = re.compile(
    r"^(?:好的|好|是的|是|嗯|对|对的|没错|我|请|麻烦|可以|没问题|就这样|再次|明确|最终|二次)*"
    r"(?:确认|确定|同意)"
    r"(?:修改|改址|改地址|变更|提交|执行|无误|没问题)?"
    r"(?:订单\s*ORD-[A-Za-z0-9_-]+|ORD-[A-Za-z0-9_-]+)?$",
    re.IGNORECASE,
)


def is_explicit_decline(text: str, intake: AddressIntakeResult | None = None) -> bool:
    """Deterministically detect explicit customer cancel/decline intent (server-side only)."""
    if intake is not None and intake.status in ("parsed", "incomplete", "ambiguous"):
        return False
    normalized = unicodedata.normalize("NFKC", text).strip()
    if not normalized:
        return False
    lowered = normalized.lower()
    if any(k in lowered for k in _TOPIC_SWITCH_BLOCKER_KEYWORDS):
        return False
    compact = _STRIP_PUNCT_RE.sub("", normalized)
    return bool(_EXPLICIT_DECLINE_RE.fullmatch(compact))


def is_explicit_confirmation(text: str, intake: AddressIntakeResult | None = None) -> bool:
    """Deterministically detect explicit customer confirmation intent (server-side only).

    Rejects declines, messages containing new/modified address parameters, and
    messages mixed with shipment/presales/policy questions.
    """
    if intake is not None and intake.status in ("parsed", "incomplete", "ambiguous"):
        return False
    if is_explicit_decline(text, intake):
        return False
    normalized = unicodedata.normalize("NFKC", text).strip()
    if not normalized:
        return False
    lowered = normalized.lower()
    if any(k in lowered for k in _TOPIC_SWITCH_BLOCKER_KEYWORDS):
        return False
    compact = _STRIP_PUNCT_RE.sub("", normalized)
    return bool(_EXPLICIT_CONFIRM_RE.fullmatch(compact))


def is_address_change_request(text: str, intake: AddressIntakeResult | None = None) -> bool:
    """Deterministically detect whether this turn requests an address change or parameter update."""
    if is_explicit_decline(text, intake):
        return False
    if intake is not None and intake.status in ("parsed", "incomplete", "ambiguous"):
        return True
    normalized = unicodedata.normalize("NFKC", text).strip()
    lowered = normalized.lower()
    return any(k in normalized or k in lowered for k in _ADDRESS_CHANGE_REQUEST_KEYWORDS)


def _extract_order_id_from_text(text: str) -> str | None:
    match = _ORDER_ID_RE.search(text)
    return match.group(1).upper() if match else None


def _sanitize_proposed_args(raw_args: dict[str, Any]) -> dict[str, Any]:
    """Mask PII and redact any forbidden forged identity fields before storing in AgentState."""
    sanitized: dict[str, Any] = {}
    for k, v in raw_args.items():
        if k in _FORBIDDEN_IDENTITY_KEYS:
            sanitized[k] = REDACTED
        else:
            sanitized[k] = mask_value(v, key_hint=k)
    return sanitized


def _resolve_principal_and_llm(
    config: RunnableConfig,
    *,
    default_llm: AgentLLMClient | None,
) -> tuple[Principal, AgentLLMClient]:
    configurable = config.get("configurable", {})
    principal = configurable.get(PRINCIPAL_CONFIG_KEY)
    if not isinstance(principal, Principal):
        raise PermissionError("Missing server-verified Principal in RunnableConfig")

    llm = configurable.get(LLM_CLIENT_CONFIG_KEY) or default_llm
    if llm is None:
        raise RuntimeError("Missing AgentLLMClient in graph configuration")

    return principal, llm


def _resolve_runtime_deps(
    config: RunnableConfig,
    *,
    default_llm: AgentLLMClient | None,
    default_order_service: OrderService | None,
) -> tuple[Principal, AgentLLMClient, OrderService]:
    principal, llm = _resolve_principal_and_llm(config, default_llm=default_llm)
    configurable = config.get("configurable", {})
    order_service = configurable.get(ORDER_SERVICE_CONFIG_KEY) or default_order_service
    if order_service is None:
        raise RuntimeError("Missing OrderService in graph configuration")

    return principal, llm, order_service


def _resolve_address_deps(
    config: RunnableConfig,
    *,
    default_prep_service: AddressChangePreparationService | None,
    default_exec_service: AddressChangeExecutionService | None,
) -> tuple[
    AddressIntakeResult | None,
    AddressChangePreparationService | None,
    AddressChangeExecutionService | None,
    ThreadLease | None,
    str | None,
    str,
]:
    configurable = config.get("configurable", {})
    raw_intake = configurable.get(ADDRESS_INTAKE_CONFIG_KEY)
    intake = raw_intake if isinstance(raw_intake, AddressIntakeResult) else None
    prep_service = configurable.get(ADDRESS_PREP_SERVICE_CONFIG_KEY) or default_prep_service
    exec_service = configurable.get(ADDRESS_EXEC_SERVICE_CONFIG_KEY) or default_exec_service
    raw_lease = configurable.get(THREAD_LEASE_CONFIG_KEY)
    lease = raw_lease if isinstance(raw_lease, ThreadLease) else None
    raw_last_summary = configurable.get(LAST_CONFIRMATION_SUMMARY_ID_CONFIG_KEY)
    last_summary_id = (
        raw_last_summary.strip()
        if isinstance(raw_last_summary, str) and raw_last_summary.strip()
        else None
    )
    trace_id = str(configurable.get(TRACE_ID_CONFIG_KEY) or "graph-turn")
    return intake, prep_service, exec_service, lease, last_summary_id, trace_id


def build_order_lookup_graph(
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    default_llm: AgentLLMClient | None = None,
    default_order_service: OrderService | None = None,
    default_catalog_service: CatalogService | None = None,
    default_context_snapshot_service: ContextSnapshotService | None = None,
    default_knowledge_retriever: HybridKnowledgeRetriever | None = None,
    default_address_prep_service: AddressChangePreparationService | None = None,
    default_address_exec_service: AddressChangeExecutionService | None = None,
) -> Any:
    """Compile the guarded LangGraph workflow for order lookup and presales/RAG chat.

    Graph topology (both order and presales paths stay within MAX_TURN_HOPS = 6):
      prepare_turn -> input_guardrail -> (blocked -> output_guardrail | stateful_router)
      stateful_router -> (order | presales | disabled -> output_guardrail)
      order_query_agent -> (found -> compose_explanation -> output_guardrail | output_guardrail)
      presales_agent -> (found -> compose_presales_explanation -> output_guardrail | out)
      output_guardrail -> END
    """
    prompts = load_prompts()

    async def prepare_turn_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        principal, llm = _resolve_principal_and_llm(config, default_llm=default_llm)
        _, snapshot_service, _ = resolve_presales_deps(
            config,
            default_catalog_service=default_catalog_service,
            default_context_snapshot_service=default_context_snapshot_service,
            default_knowledge_retriever=default_knowledge_retriever,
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

        # Load read-only customer context snapshot on demand when configured and empty
        existing_snapshot = str(state.get("user_context_snapshot", ""))
        user_context_snapshot = existing_snapshot
        if snapshot_service is not None and not existing_snapshot.strip():
            user_context_snapshot = await snapshot_service.load_or_refresh(
                principal,
                existing_snapshot=existing_snapshot,
            )

        # Reset per-turn facts, citations, flags, and hop counter on every turn
        # while normalizing active/suspended flows for backward compatibility.
        return {
            "user_id": principal.user_id,
            "user_context_snapshot": user_context_snapshot,
            "rolling_summary": rolling_summary,
            "response_risk_level": "high",  # Buffered high-risk path by default
            "turn_guard_counter": 1,
            "turn_input_text": masked_input,
            "active_flow": normalize_flow(state.get("active_flow")),
            "suspended_flows": normalize_suspended_flows(state.get("suspended_flows")),
            **build_transient_turn_reset(),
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

        principal, llm = _resolve_principal_and_llm(config, default_llm=default_llm)
        catalog_service, _, knowledge_retriever = resolve_presales_deps(
            config,
            default_catalog_service=default_catalog_service,
            default_context_snapshot_service=default_context_snapshot_service,
            default_knowledge_retriever=default_knowledge_retriever,
        )
        intake, prep_service, exec_service, _lease, last_summary_id, _trace_id = (
            _resolve_address_deps(
                config,
                default_prep_service=default_address_prep_service,
                default_exec_service=default_address_exec_service,
            )
        )
        turn_input = str(state.get("turn_input_text", ""))
        active_flow = normalize_flow(state.get("active_flow"))
        suspended_flows = normalize_suspended_flows(state.get("suspended_flows"))
        has_active_addr_flow = (
            active_flow is not None and active_flow.get("flow_type") == FLOW_TYPE_ADDRESS_CHANGE
        )

        # Deterministic server-side routing for active address-change confirmation/continue/decline
        if exec_service is not None and is_explicit_continue(turn_input) and suspended_flows:
            restored, remaining = pop_suspended_flow_lifo(suspended_flows)
            if restored is not None and restored.get("flow_type") == FLOW_TYPE_ADDRESS_CHANGE:
                return {
                    "turn_guard_counter": hops,
                    "current_intent": "order",
                    "active_flow": restored,
                    "suspended_flows": remaining,
                }

        if exec_service is not None and (
            is_explicit_confirmation(turn_input, intake) or is_explicit_decline(turn_input, intake)
        ):
            has_pending_in_db = (
                has_active_addr_flow
                or last_summary_id is not None
                or any(f.get("flow_type") == FLOW_TYPE_ADDRESS_CHANGE for f in suspended_flows)
            )
            if not has_pending_in_db:
                conv_id = str(state.get("conversation_id", ""))
                if conv_id:
                    pending_rows = await exec_service.list_pending_confirmations(
                        principal=principal,
                        conversation_id=conv_id,
                        action_type="address_change",
                    )
                    has_pending_in_db = bool(pending_rows)
            if has_pending_in_db:
                return {
                    "turn_guard_counter": hops,
                    "current_intent": "order",
                }
        if prep_service is not None and is_address_change_request(turn_input, intake):
            return {
                "turn_guard_counter": hops,
                "current_intent": "order",
            }

        decision = await llm.route_intent(
            masked_input=turn_input,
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

        # Handle focus suspension / idle aging on topic switches (SPEC §3.2)
        focus_update: dict[str, Any] = {}
        explicit_order_id = _extract_order_id_from_text(turn_input)
        is_same_domain_order_switch = (
            decision.intent == "order"
            and active_flow is not None
            and explicit_order_id is not None
            and active_flow.get("order_id") is not None
            and explicit_order_id != active_flow.get("order_id")
        )
        if active_flow is not None and (
            decision.intent == "presales" or is_same_domain_order_switch
        ):
            transition = suspend_active_flow(
                active_flow,
                suspended_flows,
                state.get("guardrail_flags", []),
            )
            focus_update = {
                "active_flow": transition.active_flow,
                "suspended_flows": transition.suspended_flows,
                "guardrail_flags": transition.guardrail_flags,
            }
        elif active_flow is None and suspended_flows and decision.intent in ("presales", "order"):
            kept_flows, _released = advance_idle_suspended_flows(suspended_flows)
            focus_update = {"suspended_flows": kept_flows}

        if decision.intent == "presales":
            if catalog_service is None and knowledge_retriever is None:
                return {
                    "turn_guard_counter": hops,
                    "current_intent": "presales",
                    "outcome": "disabled_feature",
                    "final_response": prompts.safe_fallbacks["feature_disabled_m1"],
                    **focus_update,
                }
            return {
                "turn_guard_counter": hops,
                "current_intent": "presales",
                **focus_update,
            }

        if decision.intent != "order":
            return {
                "turn_guard_counter": hops,
                "current_intent": decision.intent,
                "outcome": "disabled_feature",
                "final_response": prompts.safe_fallbacks["feature_disabled_m1"],
                **focus_update,
            }

        return {
            "turn_guard_counter": hops,
            "current_intent": "order",
            **focus_update,
        }

    def route_after_router(state: AgentState) -> str:
        if state.get("outcome") is None:
            if state.get("current_intent") == "order":
                return "order_query_agent"
            if state.get("current_intent") == "presales":
                return "presales_agent"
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
        intake, prep_service, exec_service, lease, last_summary_id, trace_id = (
            _resolve_address_deps(
                config,
                default_prep_service=default_address_prep_service,
                default_exec_service=default_address_exec_service,
            )
        )
        turn_input = str(state.get("turn_input_text", ""))
        conversation_id = str(state.get("conversation_id", ""))
        thread_id = str(state.get("thread_id", ""))
        client_message_id = str(state.get("client_message_id", ""))

        # Server-controlled Flow 1: Explicit customer confirmation or continue (topic-switch guard)
        is_continue_turn = is_explicit_continue(turn_input)
        if exec_service is not None and (
            is_explicit_confirmation(turn_input, intake) or is_continue_turn
        ):
            if lease is None:
                raise LeaseLostError(thread_id, "missing_lease_for_address_confirmation")
            pending_rows = await exec_service.list_pending_confirmations(
                principal=principal,
                conversation_id=conversation_id,
                action_type="address_change",
            )
            explicit_order_id = _extract_order_id_from_text(turn_input)
            if explicit_order_id is not None:
                matching = [row for row in pending_rows if row.order_id == explicit_order_id]
            else:
                matching = pending_rows

            if len(matching) > 1:
                active_matching = [row for row in matching if not row.is_expired]
                if active_matching:
                    matching = active_matching

            if not matching:
                return {
                    "turn_guard_counter": hops,
                    "active_flow": None if not pending_rows else state.get("active_flow"),
                    "outcome": "clarify",
                    "final_response": prompts.safe_fallbacks["no_pending_address_confirmation"],
                }

            if len(matching) > 1:
                return {
                    "turn_guard_counter": hops,
                    "outcome": "clarify",
                    "final_response": prompts.safe_fallbacks[
                        "ambiguous_pending_address_confirmation"
                    ],
                }

            pending = matching[0]
            # Topic-switch protection: immediately preceding assistant turn MUST have
            # displayed THIS exact confirmation's masked summary; "continue" ALWAYS reprompts.
            if is_continue_turn or last_summary_id != pending.confirmation_id:
                if pending.is_expired:
                    await exec_service.expire_pending_confirmation(
                        principal=principal,
                        conversation_id=conversation_id,
                        confirmation_id=pending.confirmation_id,
                        lease=lease,
                        trace_id=trace_id,
                    )
                    return {
                        "turn_guard_counter": hops,
                        "active_flow": None,
                        "outcome": "clarify",
                        "final_response": (
                            f"订单 {pending.order_id} 的收货地址修改确认"
                            f"（确认编号：{pending.confirmation_id}）已过期，"
                            "订单地址未变更，请重新提供新地址并确认。"
                        ),
                    }
                reprompt_marker = build_confirmation_summary_marker(
                    confirmation_id=pending.confirmation_id,
                    action_id=pending.action_id,
                    order_id=pending.order_id,
                    reprompted=True,
                )
                reprompt_text = mask_text(
                    "检测到此前对话已切换其他话题，为确保操作安全，"
                    f"请再次核对订单 {pending.order_id} "
                    f"的收货地址修改确认（确认编号：{pending.confirmation_id}），"
                    f"原地址：{pending.original_address_masked}，"
                    f"拟修改为：{pending.new_address_masked}。"
                    "如确认修改，请再次明确回复“确认”或回复“取消”。"
                )
                return {
                    "turn_guard_counter": hops,
                    "active_flow": {
                        "flow_type": FLOW_TYPE_ADDRESS_CHANGE,
                        "action_type": "address_change",
                        "step": FLOW_STEP_AWAITING_CONFIRMATION,
                        "turns_idle": 0,
                        "confirmation_id": pending.confirmation_id,
                        "action_id": pending.action_id,
                        "order_id": pending.order_id,
                        "original_address_masked": pending.original_address_masked,
                        "new_address_masked": pending.new_address_masked,
                        "expires_at": pending.expires_at.isoformat(),
                    },
                    "tool_results": [reprompt_marker],
                    "outcome": "clarify",
                    "final_response": reprompt_text,
                }

            # All server-side checks passed -> set server_verified_confirmation=True and execute
            exec_args: dict[str, Any] = {"confirmation_id": pending.confirmation_id}
            exec_res = await execute_address_change(
                exec_args,
                principal=principal,
                conversation_id=conversation_id,
                consumed_client_message_id=client_message_id,
                lease=lease,
                trace_id=trace_id,
                server_verified_confirmation=True,
                service=exec_service,
            )
            if exec_res.error_code == "lease_lost":
                raise LeaseLostError(thread_id, "execute_address_change_lease_lost")
            exec_res_dump = exec_res.model_dump(mode="json")
            return {
                "turn_guard_counter": hops,
                "active_flow": None,
                "proposed_tools": [
                    {
                        "name": "execute_address_change",
                        "arguments": _sanitize_proposed_args(exec_args),
                    }
                ],
                "tool_results": [exec_res_dump],
                "outcome": "clarify",
                "final_response": exec_res.summary,
            }

        # Server-controlled Flow 2: Explicit customer cancel / decline
        if exec_service is not None and is_explicit_decline(turn_input, intake):
            if lease is None:
                raise LeaseLostError(thread_id, "missing_lease_for_address_decline")
            pending_rows = await exec_service.list_pending_confirmations(
                principal=principal,
                conversation_id=conversation_id,
                action_type="address_change",
            )
            explicit_order_id = _extract_order_id_from_text(turn_input)
            target_conf_id: str | None = None
            active_pending = [row for row in pending_rows if not row.is_expired]
            candidates_decl = active_pending if active_pending else pending_rows
            if explicit_order_id is not None:
                matched_decl = [row for row in candidates_decl if row.order_id == explicit_order_id]
                if len(matched_decl) == 1:
                    target_conf_id = matched_decl[0].confirmation_id
            elif len(candidates_decl) == 1:
                target_conf_id = candidates_decl[0].confirmation_id

            decline_dto = await exec_service.decline_address_change_confirmation(
                principal=principal,
                conversation_id=conversation_id,
                consumed_client_message_id=client_message_id,
                lease=lease,
                trace_id=trace_id,
                confirmation_id=target_conf_id,
            )
            clear_flow = decline_dto.ok or decline_dto.error_code in (
                "confirmation_not_found",
                "confirmation_expired",
                "confirmation_invalidated",
                "confirmation_declined",
                "confirmation_confirmed",
            )
            return {
                "turn_guard_counter": hops,
                "active_flow": None if clear_flow else state.get("active_flow"),
                "tool_results": [decline_dto.model_dump(mode="json")],
                "outcome": "clarify",
                "final_response": decline_dto.summary,
            }

        # Server-controlled Flow 3: Address change request / parameter update preparation
        if prep_service is not None and is_address_change_request(turn_input, intake):
            if lease is None:
                raise LeaseLostError(thread_id, "missing_lease_for_address_prepare")
            proposal = await llm.plan_order_query(
                masked_input=turn_input,
                rolling_summary=str(state.get("rolling_summary", "")),
            )
            # Never allow model to execute_address_change directly (server-verified only)
            if proposal.tool_name == "execute_address_change":
                forged_args = proposal.arguments if isinstance(proposal.arguments, dict) else {}
                rejected = (
                    await execute_address_change(
                        forged_args,
                        principal=principal,
                        conversation_id=conversation_id,
                        consumed_client_message_id=client_message_id,
                        lease=lease,
                        trace_id=trace_id,
                        server_verified_confirmation=False,
                        service=exec_service,
                    )
                    if exec_service is not None
                    else None
                )
                return {
                    "turn_guard_counter": hops,
                    "proposed_tools": [
                        {
                            "name": "execute_address_change",
                            "arguments": _sanitize_proposed_args(forged_args),
                        }
                    ],
                    "tool_results": [rejected.model_dump(mode="json")] if rejected else [],
                    "outcome": "invalid_tool_args",
                    "final_response": prompts.safe_fallbacks["invalid_tool_args"],
                    "guardrail_flags": [
                        *state.get("guardrail_flags", []),
                        "unverified_confirmation",
                    ],
                    "guardrailed": True,
                }

            prep_args: dict[str, Any] | None = None
            if proposal.tool_name == "prepare_address_change_confirmation":
                prep_args = proposal.arguments if isinstance(proposal.arguments, dict) else {}
            elif proposal.tool_name is None:
                # Parameter change on a unique active pending confirmation (e.g. between Turn 3 & 4)
                if (
                    intake is not None
                    and intake.status in ("parsed", "incomplete", "ambiguous")
                    and exec_service is not None
                ):
                    pending_rows = await exec_service.list_pending_confirmations(
                        principal=principal,
                        conversation_id=conversation_id,
                        action_type="address_change",
                    )
                    active_pending = [row for row in pending_rows if not row.is_expired]
                    if len(active_pending) == 1 and active_pending[0].order_id:
                        prep_args = {"order_id": active_pending[0].order_id}
                    elif not active_pending and len(pending_rows) == 1 and pending_rows[0].order_id:
                        prep_args = {"order_id": pending_rows[0].order_id}
                if prep_args is None:
                    return {
                        "turn_guard_counter": hops,
                        "outcome": "clarify",
                        "final_response": proposal.clarify_message
                        or prompts.safe_fallbacks["clarify_address_change_order_id"],
                    }
            else:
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

            effective_intake = intake or AddressIntakeResult(
                status="no_address",
                safe_outbound_text=turn_input,
                missing_fields=["province", "city", "district", "detail"],
                clarification_message=(
                    "未识别到新的收货地址，请提供包含省、市、区/县及详细街道门牌的完整新地址。"
                ),
            )
            prep_proposed_entry = {
                "name": "prepare_address_change_confirmation",
                "arguments": _sanitize_proposed_args(prep_args),
            }
            prep_res = await prepare_address_change_confirmation(
                prep_args,
                principal=principal,
                conversation_id=conversation_id,
                source_client_message_id=client_message_id,
                lease=lease,
                intake=effective_intake,
                trace_id=trace_id,
                service=prep_service,
            )
            if prep_res.error_code == "lease_lost":
                raise LeaseLostError(thread_id, "prepare_address_change_lease_lost")
            prep_res_dump = prep_res.model_dump(mode="json")

            if prep_res.ok and prep_res.data is not None:
                conf_id = str(prep_res.data["confirmation_id"])
                act_id = str(prep_res.data["action_id"])
                ord_id = str(prep_res.data["order_id"])
                summary_marker = build_confirmation_summary_marker(
                    confirmation_id=conf_id,
                    action_id=act_id,
                    order_id=ord_id,
                    reprompted=False,
                )
                return {
                    "turn_guard_counter": hops,
                    "active_flow": {
                        "flow_type": FLOW_TYPE_ADDRESS_CHANGE,
                        "action_type": "address_change",
                        "step": FLOW_STEP_AWAITING_CONFIRMATION,
                        "turns_idle": 0,
                        "confirmation_id": conf_id,
                        "action_id": act_id,
                        "order_id": ord_id,
                        "original_address_masked": prep_res.data.get("original_address_masked"),
                        "new_address_masked": prep_res.data.get("new_address_masked"),
                        "expires_at": prep_res.data.get("expires_at"),
                    },
                    "proposed_tools": [prep_proposed_entry],
                    "tool_results": [prep_res_dump, summary_marker],
                    "outcome": "clarify",
                    "final_response": prep_res.summary,
                }

            if prep_res.error_code == "order_not_found":
                return {
                    "turn_guard_counter": hops,
                    "proposed_tools": [prep_proposed_entry],
                    "tool_results": [prep_res_dump],
                    "outcome": "no_result",
                    "final_response": prompts.safe_fallbacks["order_not_found"],
                }

            if prep_res.error_code in (
                "forged_identity_argument",
                "forbidden_restricted_argument",
                "invalid_arguments",
            ):
                return {
                    "turn_guard_counter": hops,
                    "proposed_tools": [prep_proposed_entry],
                    "tool_results": [prep_res_dump],
                    "outcome": "invalid_tool_args",
                    "final_response": prompts.safe_fallbacks["invalid_tool_args"],
                    "guardrail_flags": [
                        *state.get("guardrail_flags", []),
                        str(prep_res.error_code),
                    ],
                    "guardrailed": True,
                }

            return {
                "turn_guard_counter": hops,
                "proposed_tools": [prep_proposed_entry],
                "tool_results": [prep_res_dump],
                "outcome": "clarify",
                "final_response": prep_res.summary,
            }

        proposal = await llm.plan_order_query(
            masked_input=turn_input,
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

        # Order Sub-Agent read-only branch is strictly isolated to order/shipment tools (SPEC §3.3)
        if proposal.tool_name not in {
            "get_order_detail",
            "list_user_orders",
            "get_shipment_tracking",
        }:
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

    async def presales_agent_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        principal, llm = _resolve_principal_and_llm(config, default_llm=default_llm)
        catalog_service, _, knowledge_retriever = resolve_presales_deps(
            config,
            default_catalog_service=default_catalog_service,
            default_context_snapshot_service=default_context_snapshot_service,
            default_knowledge_retriever=default_knowledge_retriever,
        )
        return await run_presales_agent_node(
            state,
            config,
            principal=principal,
            llm=llm,
            catalog_service=catalog_service,
            knowledge_retriever=knowledge_retriever,
        )

    def route_after_presales_agent(state: AgentState) -> str:
        if state.get("outcome") == "found":
            return "compose_presales_explanation"
        return "output_guardrail"

    async def compose_presales_explanation_node(
        state: AgentState, config: RunnableConfig
    ) -> dict[str, Any]:
        _, llm = _resolve_principal_and_llm(config, default_llm=default_llm)
        return await run_compose_presales_node(state, llm=llm)

    async def output_guardrail_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        hops = int(state.get("turn_guard_counter", 0)) + 1
        existing_flags = list(state.get("guardrail_flags", []))
        was_guardrailed = bool(state.get("guardrailed", False))
        public_citations: list[dict[str, Any]] = []

        if state.get("outcome") == "found" and state.get("tool_facts"):
            fact = state["tool_facts"][0]
            draft = str(state.get("llm_draft", ""))
            if "_presales_tool" in fact:
                presales_tool = str(fact["_presales_tool"])
                raw_payload = fact.get("payload")
                payload: dict[str, Any] = raw_payload if isinstance(raw_payload, dict) else {}
                if presales_tool == "search_knowledge_base":
                    turn_as_of = int(fact.get("as_of") or resolve_turn_as_of(config))
                    checked = validate_and_finalize_knowledge_response(
                        payload,
                        draft,
                        turn_as_of=turn_as_of,
                    )
                    public_citations = list(checked.citations)
                else:
                    checked = validate_and_finalize_catalog_response(
                        presales_tool,
                        payload,
                        draft,
                    )
            elif "orders" in fact:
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
            "citations": public_citations,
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
    builder.add_node("presales_agent", presales_agent_node)
    builder.add_node("compose_presales_explanation", compose_presales_explanation_node)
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
            "presales_agent": "presales_agent",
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
    builder.add_conditional_edges(
        "presales_agent",
        route_after_presales_agent,
        {
            "compose_presales_explanation": "compose_presales_explanation",
            "output_guardrail": "output_guardrail",
        },
    )
    builder.add_edge("compose_presales_explanation", "output_guardrail")
    builder.add_edge("output_guardrail", END)

    return builder.compile(checkpointer=checkpointer)


__all__ = [
    "ADDRESS_EXEC_SERVICE_CONFIG_KEY",
    "ADDRESS_INTAKE_CONFIG_KEY",
    "ADDRESS_PREP_SERVICE_CONFIG_KEY",
    "AS_OF_CONFIG_KEY",
    "CATALOG_SERVICE_CONFIG_KEY",
    "CONTEXT_SNAPSHOT_SERVICE_CONFIG_KEY",
    "KNOWLEDGE_RETRIEVER_CONFIG_KEY",
    "LAST_CONFIRMATION_SUMMARY_ID_CONFIG_KEY",
    "LLM_CLIENT_CONFIG_KEY",
    "ORDER_SERVICE_CONFIG_KEY",
    "PRINCIPAL_CONFIG_KEY",
    "TRACE_ID_CONFIG_KEY",
    "build_order_lookup_graph",
    "is_address_change_request",
    "is_explicit_confirmation",
    "is_explicit_decline",
]
