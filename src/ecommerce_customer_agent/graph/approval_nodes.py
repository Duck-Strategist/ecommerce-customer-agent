"""Three-node HITL approval isolation nodes for LangGraph (SPEC §3.2, §6.2).

Strict side-effect isolation:
1. ``create_approval_node``: Calls Tx-1 (``AfterSalesSubmissionService``) or reuses
   already-committed results by ``action_id``. Only ``require_review`` writes stable
   ``approval_context`` and ``pending_interrupt``.
2. ``wait_approval_node``: PURE, ZERO SIDE EFFECTS. Reads ONLY ``approval_context``
   and calls ``langgraph.types.interrupt(...)``. Never generates IDs, touches DB,
   calls LLM, writes audit logs, or double-counts hops on replay.
3. ``revalidate_and_execute_node``: Consumes ONLY persisted decision references
   (PR-08 wires real Tx-3; before PR-08 only explicit test stand-in is accepted).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.graph.checkpointer import THREAD_LEASE_CONFIG_KEY
from ecommerce_customer_agent.graph.state import MAX_TURN_HOPS, AgentState
from ecommerce_customer_agent.observability.masking import mask_text, mask_value
from ecommerce_customer_agent.services.after_sales import (
    AfterSalesSubmissionService,
)
from ecommerce_customer_agent.services.thread_lease import LeaseLostError, ThreadLease

AFTER_SALES_SUBMISSION_SERVICE_CONFIG_KEY = "after_sales_submission_service"
REVALIDATE_EXECUTOR_CONFIG_KEY = "revalidate_executor"
TRACE_ID_CONFIG_KEY = "trace_id"
REVIEW_SCOPE_CONFIG_KEY = "review_scope"

RevalidateExecutor = Callable[
    [dict[str, Any], dict[str, Any], RunnableConfig],
    Awaitable[dict[str, Any]],
]


async def create_approval_node(
    state: AgentState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Execute Tx-1 for an explicitly confirmed after-sales action (SPEC §5.2, §6.2)."""
    hops = int(state.get("turn_guard_counter", 0)) + 1
    if hops > MAX_TURN_HOPS:
        return {
            "turn_guard_counter": hops,
            "outcome": "max_hops_exceeded",
            "final_response": "当前处理步骤已达上限，请稍后重试或联系客服。",
            "guardrail_flags": [*state.get("guardrail_flags", []), "max_hops_exceeded"],
        }

    configurable = config.get("configurable", {})
    principal = configurable.get("principal")
    if not isinstance(principal, Principal):
        raise PermissionError("Missing server-verified Principal in RunnableConfig")
    lease = configurable.get(THREAD_LEASE_CONFIG_KEY)
    if not isinstance(lease, ThreadLease):
        raise LeaseLostError(str(state.get("thread_id", "")), "missing_thread_lease")
    service = configurable.get(AFTER_SALES_SUBMISSION_SERVICE_CONFIG_KEY)
    if not isinstance(service, AfterSalesSubmissionService):
        raise RuntimeError("Missing AfterSalesSubmissionService in graph configuration")

    active_flow = state.get("active_flow") or {}
    confirmation_id = str(active_flow.get("confirmation_id") or "")
    conversation_id = str(state.get("conversation_id", ""))
    client_message_id = str(state.get("client_message_id", ""))
    trace_id = str(configurable.get(TRACE_ID_CONFIG_KEY) or f"tr_{client_message_id}")
    review_scope = configurable.get(REVIEW_SCOPE_CONFIG_KEY)

    if not confirmation_id:
        return {
            "turn_guard_counter": hops,
            "approval_context": None,
            "pending_interrupt": None,
            "outcome": "clarify",
            "final_response": "未找到待确认的售后操作，请先重新发起售后预检并确认。",
        }

    res = await service.submit_confirmed_after_sales(
        principal=principal,
        conversation_id=conversation_id,
        confirmation_id=confirmation_id,
        consumed_client_message_id=client_message_id,
        lease=lease,
        trace_id=trace_id,
        review_scope=str(review_scope) if review_scope else None,
    )

    fact = mask_value(res.model_dump(mode="json"))

    if res.ok and res.decision == "require_review" and res.approval_id and res.action_id:
        approval_context: dict[str, Any] = {
            "approval_id": res.approval_id,
            "action_id": res.action_id,
            "ticket_id": res.ticket_id,
            "assessment_id": res.assessment_id,
            "pending_actor": "reviewer",
            "review_scope": res.review_scope,
            "order_id": res.order_id,
            "order_item_id": res.order_item_id,
            "ticket_type": res.ticket_type,
            "refund_amount": res.refund_amount,
            "risk_reasons": list(res.hit_rules),
            "expires_at": (
                res.approval_expires_at.isoformat() if res.approval_expires_at else None
            ),
        }
        pending_interrupt: dict[str, Any] = {
            "approval_id": res.approval_id,
            "action_id": res.action_id,
            "pending_actor": "reviewer",
        }
        return {
            "turn_guard_counter": hops,
            "active_flow": None,
            "approval_context": approval_context,
            "pending_interrupt": pending_interrupt,
            "tool_facts": [*state.get("tool_facts", []), fact],
            "final_response": mask_text(res.summary),
        }

    # Auto-approve, reject, reconfirmation_required, conflict, or error -> go straight to output
    return {
        "turn_guard_counter": hops,
        "active_flow": None if res.ok or res.reconfirmation_required else state.get("active_flow"),
        "approval_context": None,
        "pending_interrupt": None,
        "tool_facts": [*state.get("tool_facts", []), fact],
        "outcome": "found" if res.ok else "clarify",
        "final_response": mask_text(res.summary),
    }


def wait_approval_node(state: AgentState) -> dict[str, Any]:
    """Pure, side-effect-free reviewer interrupt node (SPEC §6.2).

    MUST NOT generate IDs, write to PostgreSQL, call LLMs, emit audit logs,
    or increment ``turn_guard_counter`` on replay.
    """
    ctx = state.get("approval_context")
    if not isinstance(ctx, dict) or not ctx.get("approval_id") or not ctx.get("action_id"):
        raise RuntimeError("wait_approval_node entered without persisted approval_context")

    interrupt_payload = {
        "approval_id": str(ctx["approval_id"]),
        "action_id": str(ctx["action_id"]),
        "ticket_id": ctx.get("ticket_id"),
        "pending_actor": "reviewer",
        "review_scope": ctx.get("review_scope"),
        "expires_at": ctx.get("expires_at"),
    }
    resume_value = interrupt(interrupt_payload)

    if not isinstance(resume_value, dict) or resume_value.get("approval_id") != ctx["approval_id"]:
        raise ValueError("Resume payload approval_id does not match persisted approval_context")

    # Pass ONLY the validated persisted-decision reference forward (never caller amounts/user_id)
    sanitized_ref = {
        "approval_id": str(ctx["approval_id"]),
        "action_id": str(ctx["action_id"]),
        "decision_ref": str(resume_value.get("decision_ref", "")),
    }
    return {
        "approval_context": {**ctx, "resume_reference": sanitized_ref},
    }


async def revalidate_and_execute_node(
    state: AgentState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Consume persisted approval decision reference and advance to output (Tx-3 wired in PR-08)."""
    hops = int(state.get("turn_guard_counter", 0)) + 1
    if hops > MAX_TURN_HOPS:
        return {
            "turn_guard_counter": hops,
            "outcome": "max_hops_exceeded",
            "final_response": "审批恢复步骤超出预算，已停止执行并等待核查。",
            "guardrail_flags": [*state.get("guardrail_flags", []), "max_hops_exceeded"],
        }

    ctx = state.get("approval_context")
    if not isinstance(ctx, dict) or not ctx.get("approval_id"):
        raise RuntimeError("revalidate_and_execute_node missing approval_context")

    resume_ref = ctx.get("resume_reference")
    if not isinstance(resume_ref, dict) or resume_ref.get("approval_id") != ctx["approval_id"]:
        raise ValueError("Missing or mismatched resume_reference for approval revalidation")

    configurable = config.get("configurable", {})
    executor = configurable.get(REVALIDATE_EXECUTOR_CONFIG_KEY)
    if not callable(executor):
        raise RuntimeError(
            "Production approval resume is disabled until PR-08 Tx-3 is wired; "
            "inject revalidate_executor only in isolated PR-06 test graphs."
        )

    exec_outcome: dict[str, Any] = await executor(ctx, resume_ref, config)
    summary = mask_text(str(exec_outcome.get("summary") or "审批结果已处理完成。"))
    fact = mask_value(exec_outcome)
    return {
        "turn_guard_counter": hops,
        "approval_context": None,
        "pending_interrupt": None,
        "tool_facts": [*state.get("tool_facts", []), fact],
        "outcome": "found",
        "final_response": summary,
    }
