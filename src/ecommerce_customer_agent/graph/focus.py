"""Shared Conversation Focus stack and confirmation readiness guards (SPEC §3.1-§3.2, §5.3).

Unifies multi-turn topic switching across ``order_address_change`` (with backward
compatibility for M2 ``address_change_confirmation`` checkpoints) and ``after_sales``.

Key invariants:
- Conversation Focus (``active_flow`` / ``suspended_flows``) is strictly decoupled
  from Business Workflow rows in PostgreSQL. Eviction or timeout NEVER cancels or
  deletes persisted tickets, confirmations, or approvals.
- Max suspended depth is 3; a 4th nested digression evicts the oldest entry (FIFO)
  and records ``focus_stack_overflow`` in ``guardrail_flags``.
- Recovery is LIFO and NEVER executes directly: replying "继续" or bare "确认"
  after a topic switch restores focus and redisplays the latest summary first.
- Explicit decline only applies to a uniquely identified unconfirmed action.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ecommerce_customer_agent.services.address_change import (
    CONFIRMATION_SUMMARY_MARKER_KIND,
)
from ecommerce_customer_agent.services.after_sales import (
    AFTER_SALES_ACTION_TYPE,
    AFTER_SALES_CONFIRMATION_SUMMARY_MARKER_KIND,
)

MAX_SUSPENDED_FLOWS = 3
MAX_IDLE_TURNS_BEFORE_RELEASE = 2

LEGACY_ADDRESS_FLOW_TYPE = "address_change_confirmation"
FLOW_TYPE_ADDRESS_CHANGE = "order_address_change"
FLOW_TYPE_AFTER_SALES = "after_sales"
FLOW_STEP_AWAITING_CONFIRMATION = "awaiting_customer_confirmation"
FOCUS_OVERFLOW_FLAG = "focus_stack_overflow"

_STRIP_PUNCT_RE = re.compile(r"[\s,，。！!？?、；;：:\"'“”‘’()（）]+")
_EXPLICIT_CONTINUE_RE = re.compile(
    r"^(?:继续|继续刚才的|继续办理|回到刚才|接着办|接着刚才的|继续售后|继续改地址|continue|resume)$",
    re.IGNORECASE,
)


def normalize_flow(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalize a focus dict, preserving backward compatibility with M2 checkpoints."""
    if not isinstance(raw, dict) or not raw:
        return None
    flow_type = str(raw.get("flow_type", "")).strip()
    if not flow_type:
        return None

    normalized = dict(raw)
    if flow_type == LEGACY_ADDRESS_FLOW_TYPE:
        normalized["flow_type"] = FLOW_TYPE_ADDRESS_CHANGE
        normalized.setdefault("action_type", "address_change")
        normalized.setdefault("step", FLOW_STEP_AWAITING_CONFIRMATION)
    elif flow_type == FLOW_TYPE_ADDRESS_CHANGE:
        normalized.setdefault("action_type", "address_change")
        normalized.setdefault("step", FLOW_STEP_AWAITING_CONFIRMATION)
    elif flow_type == FLOW_TYPE_AFTER_SALES:
        normalized.setdefault("action_type", AFTER_SALES_ACTION_TYPE)
        normalized.setdefault("step", FLOW_STEP_AWAITING_CONFIRMATION)

    normalized.setdefault("order_id", None)
    normalized.setdefault("order_item_id", None)
    normalized.setdefault("ticket_id", None)
    normalized.setdefault("confirmation_id", None)
    normalized.setdefault("action_id", None)
    normalized["turns_idle"] = max(0, int(normalized.get("turns_idle", 0)))
    return normalized


def normalize_suspended_flows(raw_stack: Any) -> list[dict[str, Any]]:
    """Normalize a list of suspended focus dicts from checkpoint state."""
    if not isinstance(raw_stack, list):
        return []
    result: list[dict[str, Any]] = []
    for item in raw_stack:
        norm = normalize_flow(item)
        if norm is not None:
            result.append(norm)
    return result


def flow_identity_key(
    flow: dict[str, Any],
) -> tuple[str, str | None, str | None, str | None, str | None]:
    """Canonical identity tuple comparing flow domain, order, item, ticket, and action."""
    norm = normalize_flow(flow) or {}
    return (
        str(norm.get("flow_type") or ""),
        str(norm["order_id"]) if norm.get("order_id") else None,
        str(norm["order_item_id"]) if norm.get("order_item_id") else None,
        str(norm["ticket_id"]) if norm.get("ticket_id") else None,
        str(norm["action_type"]) if norm.get("action_type") else None,
    )


def flows_match(flow_a: dict[str, Any] | None, flow_b: dict[str, Any] | None) -> bool:
    """Return True iff both flows refer to the exact same domain/order/item/ticket/action."""
    if flow_a is None or flow_b is None:
        return False
    return flow_identity_key(flow_a) == flow_identity_key(flow_b)


def build_transient_turn_reset() -> dict[str, Any]:
    """Return clean per-turn transient state fields (SPEC §3.1).

    Ensures manual citations, tool facts, proposed tools, and drafts from an
    interjected turn are cleared before the next turn executes.
    """
    return {
        "tool_facts": [],
        "citations": [],
        "guardrail_flags": [],
        "proposed_tools": [],
        "tool_results": [],
        "llm_draft": "",
        "outcome": None,
        "blocked_stage": None,
        "final_response": "",
        "guardrailed": False,
    }


@dataclass(frozen=True, slots=True)
class FocusTransition:
    """Immutable result of a focus stack state transition."""

    active_flow: dict[str, Any] | None
    suspended_flows: list[dict[str, Any]]
    guardrail_flags: list[str]
    overflowed: bool = False
    evicted_flow: dict[str, Any] | None = None
    released_flows: tuple[dict[str, Any], ...] = ()


def suspend_active_flow(
    active_flow: dict[str, Any] | None,
    suspended_flows: Sequence[dict[str, Any]] | None,
    guardrail_flags: Sequence[str] | None = None,
) -> FocusTransition:
    """Push ``active_flow`` onto ``suspended_flows`` with dedupe and depth-3 FIFO eviction."""
    norm_active = normalize_flow(active_flow)
    stack = normalize_suspended_flows(list(suspended_flows or []))
    flags = list(guardrail_flags or [])

    if norm_active is None:
        return FocusTransition(
            active_flow=None,
            suspended_flows=stack,
            guardrail_flags=flags,
        )

    entry = {**norm_active, "turns_idle": 0}
    if stack and flows_match(stack[-1], entry):
        # Top of stack is the same flow: update in place without duplicate push
        stack[-1] = entry
        return FocusTransition(
            active_flow=None,
            suspended_flows=stack,
            guardrail_flags=flags,
        )

    stack.append(entry)
    overflowed = False
    evicted: dict[str, Any] | None = None
    if len(stack) > MAX_SUSPENDED_FLOWS:
        overflowed = True
        evicted = stack.pop(0)  # FIFO eviction of earliest suspended flow
        if FOCUS_OVERFLOW_FLAG not in flags:
            flags.append(FOCUS_OVERFLOW_FLAG)

    return FocusTransition(
        active_flow=None,
        suspended_flows=stack,
        guardrail_flags=flags,
        overflowed=overflowed,
        evicted_flow=evicted,
    )


def advance_idle_suspended_flows(
    suspended_flows: Sequence[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Increment ``turns_idle`` on suspended flows and release those idle for >= 2 turns.

    Releases ONLY conversation focus; never mutates persisted DB business records.
    """
    stack = normalize_suspended_flows(list(suspended_flows or []))
    kept: list[dict[str, Any]] = []
    released: list[dict[str, Any]] = []
    for flow in stack:
        updated = {**flow, "turns_idle": int(flow.get("turns_idle", 0)) + 1}
        if updated["turns_idle"] >= MAX_IDLE_TURNS_BEFORE_RELEASE:
            released.append(updated)
        else:
            kept.append(updated)
    return kept, released


def pop_suspended_flow_lifo(
    suspended_flows: Sequence[dict[str, Any]] | None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Pop the top suspended flow (LIFO) and reset its ``turns_idle`` counter."""
    stack = normalize_suspended_flows(list(suspended_flows or []))
    if not stack:
        return None, []
    restored = {**stack.pop(), "turns_idle": 0}
    return restored, stack


def build_recovery_prompt_suffix(suspended_flows: Sequence[dict[str, Any]] | None) -> str:
    """Return a gentle recovery nudge if the top suspended flow has ``turns_idle < 2``."""
    stack = normalize_suspended_flows(list(suspended_flows or []))
    if not stack:
        return ""
    top = stack[-1]
    if int(top.get("turns_idle", 0)) >= MAX_IDLE_TURNS_BEFORE_RELEASE:
        return ""
    if top.get("flow_type") == FLOW_TYPE_AFTER_SALES:
        return "需要继续刚才的售后办理吗？"
    if top.get("flow_type") == FLOW_TYPE_ADDRESS_CHANGE:
        return "需要继续刚才的收货地址修改办理吗？"
    return "需要继续刚才未完成的办理吗？"


def is_explicit_continue(text: str) -> bool:
    """Detect whether the customer explicitly asked to resume a suspended flow."""
    normalized = unicodedata.normalize("NFKC", text).strip()
    if not normalized:
        return False
    compact = _STRIP_PUNCT_RE.sub("", normalized)
    return bool(_EXPLICIT_CONTINUE_RE.fullmatch(compact))


def extract_confirmation_summary_marker(tool_summary: Any) -> tuple[str | None, str | None]:
    """Extract ``(confirmation_id, action_type)`` from an assistant message's ``tool_summary``.

    Supports both M2 ``address_change_confirmation_summary`` and M3
    ``after_sales_confirmation_summary`` markers.
    """
    if not isinstance(tool_summary, dict):
        return None, None

    def _from_item(item: Any) -> tuple[str | None, str | None]:
        if not isinstance(item, dict):
            return None, None
        kind = item.get("kind")
        if kind not in (
            CONFIRMATION_SUMMARY_MARKER_KIND,
            AFTER_SALES_CONFIRMATION_SUMMARY_MARKER_KIND,
        ):
            return None, None
        cid = item.get("confirmation_id")
        atype = item.get("action_type")
        if isinstance(cid, str) and cid.strip():
            resolved_type = (
                atype.strip()
                if isinstance(atype, str) and atype.strip()
                else (
                    "address_change"
                    if kind == CONFIRMATION_SUMMARY_MARKER_KIND
                    else AFTER_SALES_ACTION_TYPE
                )
            )
            return cid.strip(), resolved_type
        return None, None

    tools = tool_summary.get("tools")
    if isinstance(tools, list):
        for item in reversed(tools):
            cid, atype = _from_item(item)
            if cid is not None:
                return cid, atype
    return _from_item(tool_summary)


@dataclass(frozen=True, slots=True)
class PendingCandidateRef:
    """Sanitized reference to a pending ``user_confirmations`` candidate."""

    confirmation_id: str
    action_id: str
    action_type: str
    order_id: str | None = None
    order_item_id: str | None = None
    is_expired: bool = False
    params_changed: bool = False


ConfirmationReadinessAction = Literal[
    "blocked_by_approval",
    "execute",
    "reprompt_summary",
    "reprepare_required",
    "expired",
    "decline",
    "ambiguous_candidates",
    "no_pending_confirmation",
]


@dataclass(frozen=True, slots=True)
class ConfirmationReadinessDecision:
    """Deterministic decision on whether a turn can execute, reprompt, or decline."""

    action: ConfirmationReadinessAction
    candidate: PendingCandidateRef | None = None
    restored_from_suspended: bool = False


def evaluate_confirmation_readiness(
    *,
    user_action: Literal["confirm", "continue", "decline"],
    pending_candidates: Sequence[PendingCandidateRef],
    last_summary_confirmation_id: str | None,
    last_summary_action_type: str | None,
    active_flow: dict[str, Any] | None = None,
    suspended_flows: Sequence[dict[str, Any]] | None = None,
    explicit_order_id: str | None = None,
    explicit_order_item_id: str | None = None,
    conversation_awaiting_approval: bool = False,
) -> ConfirmationReadinessDecision:
    """Evaluate whether a customer turn may execute, reprompt, reprepare, or decline.

    Enforces SPEC §3.2 & §5.3:
    1. When the conversation is gated on reviewer approval, always block first.
    2. ``continue`` NEVER executes — it only restores focus and redisplays summary.
    3. Bare ``confirm`` after topic switch or with multiple candidates NEVER executes.
    4. Expired or parameter-drifted confirmations require re-preparation, not execution.
    5. ``decline`` only acts on a uniquely identified unconfirmed candidate.
    """
    if conversation_awaiting_approval:
        return ConfirmationReadinessDecision(action="blocked_by_approval")

    norm_active = normalize_flow(active_flow)
    norm_suspended = normalize_suspended_flows(list(suspended_flows or []))
    restored_from_suspended = norm_active is None and bool(norm_suspended)
    target_flow = norm_active or (norm_suspended[-1] if norm_suspended else None)

    candidates = list(pending_candidates)
    if explicit_order_id is not None:
        candidates = [c for c in candidates if c.order_id == explicit_order_id]
    if explicit_order_item_id is not None:
        candidates = [c for c in candidates if c.order_item_id == explicit_order_item_id]

    if len(candidates) > 1 and target_flow is not None:
        target_cid = target_flow.get("confirmation_id")
        target_atype = target_flow.get("action_type")
        if isinstance(target_cid, str) and target_cid:
            narrowed = [c for c in candidates if c.confirmation_id == target_cid]
            if len(narrowed) == 1:
                candidates = narrowed
        elif isinstance(target_atype, str) and target_atype:
            narrowed = [c for c in candidates if c.action_type == target_atype]
            if narrowed:
                candidates = narrowed

    if not candidates:
        return ConfirmationReadinessDecision(action="no_pending_confirmation")

    if len(candidates) > 1:
        active_unexpired = [c for c in candidates if not c.is_expired]
        if len(active_unexpired) == 1:
            candidates = active_unexpired
        else:
            return ConfirmationReadinessDecision(action="ambiguous_candidates")

    candidate = candidates[0]

    if user_action == "decline":
        return ConfirmationReadinessDecision(
            action="decline",
            candidate=candidate,
            restored_from_suspended=restored_from_suspended,
        )

    if candidate.is_expired:
        return ConfirmationReadinessDecision(
            action="expired",
            candidate=candidate,
            restored_from_suspended=restored_from_suspended,
        )

    if candidate.params_changed:
        return ConfirmationReadinessDecision(
            action="reprepare_required",
            candidate=candidate,
            restored_from_suspended=restored_from_suspended,
        )

    if user_action == "continue":
        return ConfirmationReadinessDecision(
            action="reprompt_summary",
            candidate=candidate,
            restored_from_suspended=restored_from_suspended,
        )

    # user_action == "confirm": must match the immediately preceding assistant summary
    summary_matches = (
        not restored_from_suspended
        and last_summary_confirmation_id == candidate.confirmation_id
        and (last_summary_action_type is None or last_summary_action_type == candidate.action_type)
    )
    if not summary_matches:
        return ConfirmationReadinessDecision(
            action="reprompt_summary",
            candidate=candidate,
            restored_from_suspended=restored_from_suspended,
        )

    return ConfirmationReadinessDecision(
        action="execute",
        candidate=candidate,
        restored_from_suspended=False,
    )
