"""LangGraph AgentState definition aligned with SPEC §3.1 (M1 scope)."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

IntentType = Literal["presales", "order", "after_sales", "handoff", "chitchat", "blocked"]
ResponseRiskLevel = Literal["low", "high"]
OutcomeType = Literal[
    "found",
    "no_result",
    "invalid_tool_args",
    "clarify",
    "blocked",
    "disabled_feature",
    "max_hops_exceeded",
]

MAX_TURN_HOPS = 6
ROLLING_SUMMARY_TRIGGER_MESSAGES = 24  # 12 turns = 24 messages (SPEC §5.2)


class AgentState(TypedDict, total=False):
    """Persistent & per-turn LangGraph state (SPEC §3.1)."""

    # Core SPEC §3.1 fields
    messages: Annotated[list[BaseMessage], add_messages]
    user_id: str
    conversation_id: str
    thread_id: str
    client_message_id: str
    user_context_snapshot: str  # Empty string in M1
    rolling_summary: str
    current_intent: IntentType
    response_risk_level: ResponseRiskLevel
    active_flow: dict[str, Any] | None
    suspended_flows: list[dict[str, Any]]
    approval_context: dict[str, Any] | None
    pending_interrupt: dict[str, Any] | None
    turn_guard_counter: int
    tool_facts: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    guardrail_flags: list[str]

    # Per-turn transient execution fields (reset on every new turn)
    turn_input_text: str
    proposed_tools: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    llm_draft: str
    outcome: OutcomeType | None
    blocked_stage: str | None
    final_response: str
    guardrailed: bool
