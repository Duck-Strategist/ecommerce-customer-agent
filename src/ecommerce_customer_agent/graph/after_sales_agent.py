"""Three-node HITL after-sales approval graph, interrupt probe, and readiness helper (PR-06).

Six-hop longest-path budget (SPEC §3.2, M3_PLAN PR-06):
  1. entry_and_guardrail (turn prep + input guardrail combined -> hop 1)
  2. stateful_router (-> hop 2)
  3. create_approval_node (-> hop 3)
  4. wait_approval_node (pure interrupt, 0 side effects, no redundant hop increment)
  5. revalidate_and_execute_node (-> hop 4)
  6. output_guardrail (-> hop 5 <= MAX_TURN_HOPS = 6)
"""

from __future__ import annotations

import uuid
from typing import Any, cast

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from sqlalchemy import CursorResult, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ecommerce_customer_agent.graph.approval_nodes import (
    create_approval_node,
    revalidate_and_execute_node,
    wait_approval_node,
)
from ecommerce_customer_agent.graph.focus import (
    build_transient_turn_reset,
    normalize_flow,
    normalize_suspended_flows,
)
from ecommerce_customer_agent.graph.state import MAX_TURN_HOPS, AgentState
from ecommerce_customer_agent.guardrails.input_guardrail import check_input_guardrail
from ecommerce_customer_agent.observability.masking import mask_text
from ecommerce_customer_agent.services.conversation_service import derive_turn_idempotency_key
from ecommerce_customer_agent.services.thread_lease import ThreadLease, assert_lease_held_in_tx

DEFAULT_GRAPH_RECURSION_LIMIT = 12


def _route_after_entry(state: AgentState) -> str:
    if state.get("outcome") in ("blocked", "max_hops_exceeded"):
        return "output_guardrail"
    return "stateful_router"


def _route_after_router(state: AgentState) -> str:
    if state.get("outcome") is not None:
        return "output_guardrail"
    if state.get("current_intent") == "after_sales":
        return "create_approval_node"
    return "output_guardrail"


def _route_after_create_approval(state: AgentState) -> str:
    if state.get("pending_interrupt") is not None and state.get("approval_context") is not None:
        return "wait_approval_node"
    return "output_guardrail"


def build_after_sales_approval_graph(*, checkpointer: Any | None = None) -> Any:
    """Compile the 3-node HITL after-sales approval graph staying within MAX_TURN_HOPS = 6."""

    async def entry_and_guardrail_node(state: AgentState) -> dict[str, Any]:
        messages: list[BaseMessage] = list(state.get("messages", []))
        last_human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        masked_input = mask_text(str(last_human.content) if last_human is not None else "")
        reset = build_transient_turn_reset()
        base_update: dict[str, Any] = {
            **reset,
            "turn_guard_counter": 1,
            "turn_input_text": masked_input,
            "response_risk_level": "high",
            "active_flow": normalize_flow(state.get("active_flow")),
            "suspended_flows": normalize_suspended_flows(state.get("suspended_flows")),
        }
        check = check_input_guardrail(masked_input)
        if check.blocked:
            return {
                **base_update,
                "current_intent": "blocked",
                "outcome": "blocked",
                "blocked_stage": "input_guardrail",
                "final_response": "检测到异常或越权请求，已拒绝执行。",
                "guardrail_flags": list(check.flags),
                "guardrailed": True,
            }
        return base_update

    async def stateful_router_node(state: AgentState) -> dict[str, Any]:
        hops = int(state.get("turn_guard_counter", 0)) + 1
        if hops > MAX_TURN_HOPS:
            return {
                "turn_guard_counter": hops,
                "current_intent": "blocked",
                "outcome": "max_hops_exceeded",
                "final_response": "当前处理步骤已达上限，请稍后重试。",
                "guardrail_flags": [*state.get("guardrail_flags", []), "max_hops_exceeded"],
            }
        active_flow = normalize_flow(state.get("active_flow"))
        if active_flow is not None and active_flow.get("flow_type") == "after_sales":
            return {
                "turn_guard_counter": hops,
                "current_intent": "after_sales",
            }
        return {
            "turn_guard_counter": hops,
            "current_intent": "after_sales",
            "outcome": "clarify",
            "final_response": "请先选择需要办理售后的订单明细并完成确认。",
        }

    async def output_guardrail_node(state: AgentState) -> dict[str, Any]:
        hops = int(state.get("turn_guard_counter", 0)) + 1
        safe_text = mask_text(str(state.get("final_response") or "请求已处理完成。"))
        return {
            "turn_guard_counter": hops,
            "final_response": safe_text,
            "messages": [AIMessage(content=safe_text)],
        }

    builder = StateGraph(AgentState)
    builder.add_node("entry_and_guardrail", entry_and_guardrail_node)
    builder.add_node("stateful_router", stateful_router_node)
    builder.add_node("create_approval_node", create_approval_node)
    builder.add_node("wait_approval_node", wait_approval_node)
    builder.add_node("revalidate_and_execute_node", revalidate_and_execute_node)
    builder.add_node("output_guardrail", output_guardrail_node)

    builder.add_edge(START, "entry_and_guardrail")
    builder.add_conditional_edges(
        "entry_and_guardrail",
        _route_after_entry,
        {
            "stateful_router": "stateful_router",
            "output_guardrail": "output_guardrail",
        },
    )
    builder.add_conditional_edges(
        "stateful_router",
        _route_after_router,
        {
            "create_approval_node": "create_approval_node",
            "output_guardrail": "output_guardrail",
        },
    )
    builder.add_conditional_edges(
        "create_approval_node",
        _route_after_create_approval,
        {
            "wait_approval_node": "wait_approval_node",
            "output_guardrail": "output_guardrail",
        },
    )
    builder.add_edge("wait_approval_node", "revalidate_and_execute_node")
    builder.add_edge("revalidate_and_execute_node", "output_guardrail")
    builder.add_edge("output_guardrail", END)

    return builder.compile(checkpointer=checkpointer)


async def inspect_matching_approval_interrupt(
    graph: Any,
    *,
    thread_id: str,
    expected_approval_id: str | None = None,
    expected_action_id: str | None = None,
) -> dict[str, Any] | None:
    """Probe persisted LangGraph checkpoint interrupts strictly OUTSIDE any DB transaction.

    Returns the matching interrupt payload dict if found, else ``None``.
    """
    cfg: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    snapshot = await graph.aget_state(cfg)
    if snapshot is None:
        return None
    tasks = getattr(snapshot, "tasks", None) or ()
    for task in tasks:
        interrupts = getattr(task, "interrupts", None) or ()
        for intr in interrupts:
            val = getattr(intr, "value", None)
            if not isinstance(val, dict):
                continue
            if val.get("pending_actor") != "reviewer":
                continue
            if expected_approval_id is not None and val.get("approval_id") != expected_approval_id:
                continue
            if expected_action_id is not None and val.get("action_id") != expected_action_id:
                continue
            return dict(val)
    return None


async def probe_thread_has_pending_interrupt(graph: Any, thread_id: str) -> bool:
    """InterruptChecker compatible with ``ChatTurnService`` (runs outside DB transactions)."""
    found = await inspect_matching_approval_interrupt(graph, thread_id=thread_id)
    return found is not None


async def mark_approval_interrupt_ready_and_persist_wait_reply(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    lease: ThreadLease,
    approval_id: str,
    conversation_id: str,
    client_message_id: str,
    waiting_reply_text: str,
    trace_id: str,
) -> bool:
    """Under an active ``ThreadLease``, mark ``interrupt_ready_at`` and complete the wait turn.

    Must ONLY be called AFTER ``inspect_matching_approval_interrupt`` confirms the
    matching interrupt is persisted in ``AsyncPostgresSaver``.
    """
    masked_reply = mask_text(waiting_reply_text)
    assistant_idem = derive_turn_idempotency_key(
        conversation_id=conversation_id,
        client_message_id=client_message_id,
        role="assistant",
    )
    async with session_factory() as session, session.begin():
        await assert_lease_held_in_tx(session, lease)
        res = await session.execute(
            text(
                """
                UPDATE approval_requests
                SET interrupt_ready_at = COALESCE(interrupt_ready_at, clock_timestamp()),
                    updated_at = clock_timestamp()
                WHERE approval_id = :approval_id
                  AND thread_id = :thread_id
                  AND conversation_id = :conversation_id
                """
            ),
            {
                "approval_id": approval_id,
                "thread_id": lease.thread_id,
                "conversation_id": conversation_id,
            },
        )
        if int(cast(CursorResult[Any], res).rowcount or 0) != 1:
            return False

        # Idempotently persist waiting assistant reply & mark originating user turn completed
        await session.execute(
            text(
                """
                INSERT INTO messages (
                    message_id, conversation_id, role, content, risk_level,
                    trace_id, idempotency_key, client_message_id, result_code
                )
                VALUES (
                    :mid, :cid, 'assistant', :content, 'high',
                    :trace_id, :idem, :cmsg, 'awaiting_approval_wait'
                )
                ON CONFLICT (idempotency_key) DO NOTHING
                """
            ),
            {
                "mid": f"msg_{uuid.uuid4().hex[:24]}",
                "cid": conversation_id,
                "content": masked_reply,
                "trace_id": trace_id,
                "idem": assistant_idem,
                "cmsg": client_message_id,
            },
        )
        await session.execute(
            text(
                """
                UPDATE messages
                SET turn_status = 'completed',
                    result_code = 'awaiting_approval_wait'
                WHERE conversation_id = :cid
                  AND client_message_id = :cmsg
                  AND role = 'user'
                """
            ),
            {"cid": conversation_id, "cmsg": client_message_id},
        )
        return True
