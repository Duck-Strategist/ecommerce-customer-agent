"""Unit tests for shared Conversation Focus stack & confirmation readiness (SPEC §3.2, §5.3)."""

from __future__ import annotations

from ecommerce_customer_agent.graph.focus import (
    FLOW_STEP_AWAITING_CONFIRMATION,
    FLOW_TYPE_ADDRESS_CHANGE,
    FLOW_TYPE_AFTER_SALES,
    FOCUS_OVERFLOW_FLAG,
    LEGACY_ADDRESS_FLOW_TYPE,
    MAX_SUSPENDED_FLOWS,
    PendingCandidateRef,
    advance_idle_suspended_flows,
    build_recovery_prompt_suffix,
    build_transient_turn_reset,
    evaluate_confirmation_readiness,
    extract_confirmation_summary_marker,
    is_explicit_continue,
    normalize_flow,
    pop_suspended_flow_lifo,
    suspend_active_flow,
)
from ecommerce_customer_agent.services.address_change import build_confirmation_summary_marker
from ecommerce_customer_agent.services.after_sales import (
    AFTER_SALES_ACTION_TYPE,
    build_after_sales_confirmation_summary_marker,
)


def _as_flow(order_id: str, item_id: str, conf_id: str) -> dict[str, object]:
    return {
        "flow_type": FLOW_TYPE_AFTER_SALES,
        "action_type": AFTER_SALES_ACTION_TYPE,
        "order_id": order_id,
        "order_item_id": item_id,
        "confirmation_id": conf_id,
        "step": FLOW_STEP_AWAITING_CONFIRMATION,
        "turns_idle": 0,
    }


def test_legacy_address_checkpoint_normalization() -> None:
    legacy = {
        "flow_type": LEGACY_ADDRESS_FLOW_TYPE,
        "order_id": "ORD-1001",
        "confirmation_id": "conf_old_1",
        "action_id": "act_old_1",
    }
    norm = normalize_flow(legacy)
    assert norm is not None
    assert norm["flow_type"] == FLOW_TYPE_ADDRESS_CHANGE
    assert norm["action_type"] == "address_change"
    assert norm["step"] == FLOW_STEP_AWAITING_CONFIRMATION
    assert norm["turns_idle"] == 0
    assert norm["order_id"] == "ORD-1001"


def test_suspend_dedupe_depth_3_fifo_overflow_and_lifo_restore() -> None:
    f1 = _as_flow("ORD-1", "ITEM-1", "conf_1")
    f2 = _as_flow("ORD-2", "ITEM-2", "conf_2")
    f3 = _as_flow("ORD-3", "ITEM-3", "conf_3")
    f4 = _as_flow("ORD-4", "ITEM-4", "conf_4")

    # Push f1, then re-pushing identical top flow does NOT duplicate
    t1 = suspend_active_flow(f1, [])
    assert len(t1.suspended_flows) == 1
    t1_dup = suspend_active_flow(f1, t1.suspended_flows)
    assert len(t1_dup.suspended_flows) == 1
    assert t1_dup.overflowed is False

    # Push f2, f3 -> depth 3, no overflow
    t2 = suspend_active_flow(f2, t1_dup.suspended_flows)
    t3 = suspend_active_flow(f3, t2.suspended_flows)
    assert len(t3.suspended_flows) == MAX_SUSPENDED_FLOWS
    assert t3.overflowed is False
    assert FOCUS_OVERFLOW_FLAG not in t3.guardrail_flags

    # 4th nested digression -> FIFO evicts f1 and records focus_stack_overflow
    t4 = suspend_active_flow(f4, t3.suspended_flows, t3.guardrail_flags)
    assert t4.overflowed is True
    assert t4.evicted_flow is not None and t4.evicted_flow["order_id"] == "ORD-1"
    assert [f["order_id"] for f in t4.suspended_flows] == ["ORD-2", "ORD-3", "ORD-4"]
    assert FOCUS_OVERFLOW_FLAG in t4.guardrail_flags

    # LIFO restore pops ORD-4 first, then ORD-3
    restored1, rem1 = pop_suspended_flow_lifo(t4.suspended_flows)
    assert restored1 is not None and restored1["order_id"] == "ORD-4"
    restored2, rem2 = pop_suspended_flow_lifo(rem1)
    assert restored2 is not None and restored2["order_id"] == "ORD-3"
    assert [f["order_id"] for f in rem2] == ["ORD-2"]


def test_two_consecutive_idle_turns_release_focus_and_recovery_prompt() -> None:
    f1 = _as_flow("ORD-1", "ITEM-1", "conf_1")
    stack = suspend_active_flow(f1, []).suspended_flows
    assert "售后" in build_recovery_prompt_suffix(stack)

    # Digression turn 1 -> turns_idle becomes 1 (< 2, still kept & nudge active)
    kept1, released1 = advance_idle_suspended_flows(stack)
    assert len(kept1) == 1 and kept1[0]["turns_idle"] == 1
    assert released1 == []
    assert "售后" in build_recovery_prompt_suffix(kept1)

    # Digression turn 2 -> turns_idle reaches 2 -> focus released!
    kept2, released2 = advance_idle_suspended_flows(kept1)
    assert kept2 == []
    assert len(released2) == 1 and released2[0]["order_id"] == "ORD-1"
    assert build_recovery_prompt_suffix(kept2) == ""


def test_confirmation_readiness_guards_topic_switch_ambiguity_and_approval_gate() -> None:
    c1 = PendingCandidateRef(
        confirmation_id="conf_as_1",
        action_id="act_as_1",
        action_type=AFTER_SALES_ACTION_TYPE,
        order_id="ORD-1002",
        order_item_id="ITEM-1002-1",
    )
    c2 = PendingCandidateRef(
        confirmation_id="conf_as_2",
        action_id="act_as_2",
        action_type=AFTER_SALES_ACTION_TYPE,
        order_id="ORD-1002",
        order_item_id="ITEM-1002-2",
    )

    # 1. Approval gate ALWAYS takes precedence
    gated = evaluate_confirmation_readiness(
        user_action="confirm",
        pending_candidates=[c1],
        last_summary_confirmation_id="conf_as_1",
        last_summary_action_type=AFTER_SALES_ACTION_TYPE,
        conversation_awaiting_approval=True,
    )
    assert gated.action == "blocked_by_approval"

    # 2. "继续" NEVER executes — only reprompts summary
    assert is_explicit_continue("继续") is True
    cont = evaluate_confirmation_readiness(
        user_action="continue",
        pending_candidates=[c1],
        last_summary_confirmation_id="conf_as_1",
        last_summary_action_type=AFTER_SALES_ACTION_TYPE,
        suspended_flows=[_as_flow("ORD-1002", "ITEM-1002-1", "conf_as_1")],
    )
    assert cont.action == "reprompt_summary"
    assert cont.restored_from_suspended is True

    # 3. Bare "确认" after topic switch (last summary != c1) -> reprompt, NOT execute
    after_switch = evaluate_confirmation_readiness(
        user_action="confirm",
        pending_candidates=[c1],
        last_summary_confirmation_id=None,
        last_summary_action_type=None,
        suspended_flows=[_as_flow("ORD-1002", "ITEM-1002-1", "conf_as_1")],
    )
    assert after_switch.action == "reprompt_summary"

    # 4. Multiple candidates without unique target -> ambiguous (even on confirm or decline)
    amb_confirm = evaluate_confirmation_readiness(
        user_action="confirm",
        pending_candidates=[c1, c2],
        last_summary_confirmation_id=None,
        last_summary_action_type=None,
    )
    assert amb_confirm.action == "ambiguous_candidates"

    amb_decline = evaluate_confirmation_readiness(
        user_action="decline",
        pending_candidates=[c1, c2],
        last_summary_confirmation_id=None,
        last_summary_action_type=None,
    )
    assert amb_decline.action == "ambiguous_candidates"

    # 5. Unique decline succeeds
    ok_decline = evaluate_confirmation_readiness(
        user_action="decline",
        pending_candidates=[c1],
        last_summary_confirmation_id=None,
        last_summary_action_type=None,
    )
    assert ok_decline.action == "decline"
    assert ok_decline.candidate == c1

    # 6. Params changed or expired -> reprepare_required / expired
    drifted = evaluate_confirmation_readiness(
        user_action="confirm",
        pending_candidates=[
            PendingCandidateRef(
                "conf_as_1", "act_as_1", AFTER_SALES_ACTION_TYPE, params_changed=True
            )
        ],
        last_summary_confirmation_id="conf_as_1",
        last_summary_action_type=AFTER_SALES_ACTION_TYPE,
    )
    assert drifted.action == "reprepare_required"

    # 7. Exact summary match on active flow -> execute!
    ready = evaluate_confirmation_readiness(
        user_action="confirm",
        pending_candidates=[c1],
        last_summary_confirmation_id="conf_as_1",
        last_summary_action_type=AFTER_SALES_ACTION_TYPE,
        active_flow=_as_flow("ORD-1002", "ITEM-1002-1", "conf_as_1"),
    )
    assert ready.action == "execute"
    assert ready.candidate == c1


def test_summary_marker_extraction_and_transient_turn_reset() -> None:
    as_marker = build_after_sales_confirmation_summary_marker(
        confirmation_id="conf_as_9",
        action_id="act_as_9",
        order_id="ORD-1002",
        order_item_id="ITEM-1002-1",
        ticket_type="return_refund",
    )
    assert extract_confirmation_summary_marker({"tools": [as_marker]}) == (
        "conf_as_9",
        AFTER_SALES_ACTION_TYPE,
    )

    addr_marker = build_confirmation_summary_marker(
        confirmation_id="conf_addr_9",
        action_id="act_addr_9",
        order_id="ORD-1001",
    )
    assert extract_confirmation_summary_marker({"tools": [addr_marker]}) == (
        "conf_addr_9",
        "address_change",
    )

    reset = build_transient_turn_reset()
    assert reset["citations"] == []
    assert reset["tool_facts"] == []
    assert reset["proposed_tools"] == []
    assert reset["llm_draft"] == ""
