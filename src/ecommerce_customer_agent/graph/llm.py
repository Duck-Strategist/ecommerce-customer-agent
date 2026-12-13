"""OpenAI-compatible dual-model LLM client and deterministic Mock LLM (SPEC §2.2, §5.2)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from openai import AsyncOpenAI

from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.observability.masking import mask_text, mask_value
from ecommerce_customer_agent.prompts import load_prompts

logger = get_logger(__name__)

ModelTier = Literal["fast", "main"]
_ORDER_ID_RE = re.compile(r"\b(ORD-[A-Za-z0-9_-]{1,32})\b", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.IGNORECASE | re.DOTALL)
_BLOCKED_TRUE_HINT_RE = re.compile(r'"blocked"\s*:\s*true', re.IGNORECASE)
_SHIPMENT_QUERY_KEYWORDS = ("物流", "快递", "运单", "轨迹", "派送", "配送", "到哪")
_LIST_ORDERS_KEYWORDS = (
    "我的订单",
    "订单列表",
    "所有订单",
    "全部订单",
    "历史订单",
    "有哪些订单",
    "列出订单",
    "列出我的订单",
    "查看订单列表",
    "查一下我的订单",
)


def parse_route_decision_json(raw: str) -> dict[str, Any] | None:
    """Robustly parse a JSON object from router LLM output (handles Markdown fences/prose)."""
    stripped = raw.strip()
    if not stripped:
        return None
    fence_match = _CODE_FENCE_RE.match(stripped)
    candidate = fence_match.group(1).strip() if fence_match else stripped

    for snippet in (candidate,):
        try:
            parsed = json.loads(snippet)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(candidate[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return None


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """Output of fast-model input check & intent classification."""

    blocked: bool
    intent: Literal["presales", "order", "after_sales", "handoff", "chitchat", "blocked"]
    reason: str = ""


@dataclass(frozen=True, slots=True)
class OrderToolProposal:
    """Main-model decision on whether to invoke ``get_order_detail`` or clarify."""

    tool_name: str | None
    arguments: dict[str, Any] | None
    clarify_message: str | None = None


class AgentLLMClient(Protocol):
    """Protocol shared by OpenAI-compatible client and deterministic Mock LLM."""

    @property
    def mode_label(self) -> str: ...

    @property
    def call_count(self) -> int: ...

    @property
    def recorded_payloads(self) -> list[str]: ...

    async def route_intent(
        self,
        *,
        masked_input: str,
        rolling_summary: str = "",
    ) -> RouteDecision: ...

    async def plan_order_query(
        self,
        *,
        masked_input: str,
        rolling_summary: str = "",
    ) -> OrderToolProposal: ...

    async def compose_order_explanation(
        self,
        *,
        masked_input: str,
        tool_facts: dict[str, Any],
    ) -> str: ...

    async def summarize_history(self, *, masked_messages: list[str]) -> str: ...


class OpenAICompatibleLLMClient:
    """OpenAI-compatible dual-model client (fast for routing/summary, main for orders)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._prompts = load_prompts()
        self._client = AsyncOpenAI(
            api_key=settings.llm_api_key.get_secret_value(),
            base_url=settings.llm_base_url,
        )
        self._call_count = 0
        self._recorded_payloads: list[str] = []

    @property
    def mode_label(self) -> str:
        return (
            f"openai_compatible(fast={self._settings.llm_fast_model},"
            f"main={self._settings.llm_main_model})"
        )

    @property
    def call_count(self) -> int:
        return self._call_count

    @property
    def recorded_payloads(self) -> list[str]:
        return list(self._recorded_payloads)

    async def aclose(self) -> None:
        """Close the underlying AsyncOpenAI HTTP client pool cleanly."""
        await self._client.close()

    async def _complete_text(
        self,
        *,
        tier: ModelTier,
        system_prompt: str,
        user_content: str,
        json_mode: bool = False,
    ) -> str:
        safe_user = mask_text(user_content)
        model = self._settings.llm_fast_model if tier == "fast" else self._settings.llm_main_model
        self._call_count += 1
        self._recorded_payloads.append(
            json.dumps(
                {"tier": tier, "model": model, "user": safe_user},
                ensure_ascii=False,
            )
        )
        request_kwargs: dict[str, Any] = {
            "model": model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": safe_user},
            ],
        }
        if json_mode:
            request_kwargs["response_format"] = {"type": "json_object"}

        resp = await self._client.chat.completions.create(**request_kwargs)
        content = resp.choices[0].message.content or ""
        return mask_text(content.strip())

    async def route_intent(
        self,
        *,
        masked_input: str,
        rolling_summary: str = "",
    ) -> RouteDecision:
        user_payload = (
            f"历史摘要：{rolling_summary}\n当前输入：{masked_input}"
            if rolling_summary
            else masked_input
        )
        raw = await self._complete_text(
            tier="fast",
            system_prompt=self._prompts.router_prompt,
            user_content=user_payload,
            json_mode=True,
        )
        data = parse_route_decision_json(raw)
        if data is not None:
            blocked = bool(data.get("blocked", False))
            intent = str(data.get("intent", "")).strip()
            if blocked or intent == "blocked":
                return RouteDecision(
                    blocked=True,
                    intent="blocked",
                    reason=str(data.get("reason", "")),
                )
            if intent in ("presales", "order", "after_sales", "handoff", "chitchat"):
                return RouteDecision(
                    blocked=False,
                    intent=intent,  # type: ignore[arg-type]
                    reason=str(data.get("reason", "")),
                )

        logger.warning(
            "route_intent_json_parse_failed",
            model=self._settings.llm_fast_model,
        )
        if _BLOCKED_TRUE_HINT_RE.search(raw):
            return RouteDecision(
                blocked=True,
                intent="blocked",
                reason="malformed_json_blocked",
            )
        return RouteDecision(
            blocked=False,
            intent="chitchat",
            reason="malformed_router_json",
        )

    async def plan_order_query(
        self,
        *,
        masked_input: str,
        rolling_summary: str = "",
    ) -> OrderToolProposal:
        lowered = masked_input.lower()
        is_shipment_query = any(k in lowered for k in _SHIPMENT_QUERY_KEYWORDS)
        match = _ORDER_ID_RE.search(masked_input)
        if match:
            tool_name = "get_shipment_tracking" if is_shipment_query else "get_order_detail"
            return OrderToolProposal(
                tool_name=tool_name,
                arguments={"order_id": match.group(1).upper()},
            )
        if any(k in lowered for k in _LIST_ORDERS_KEYWORDS):
            return OrderToolProposal(tool_name="list_user_orders", arguments={})
        # Delegate ambiguous phrasing to main model
        raw = await self._complete_text(
            tier="main",
            system_prompt=self._prompts.order_agent_prompt,
            user_content=f"历史摘要：{rolling_summary}\n顾客提问：{masked_input}",
        )
        found = _ORDER_ID_RE.search(raw)
        if found:
            tool_name = "get_shipment_tracking" if is_shipment_query else "get_order_detail"
            return OrderToolProposal(
                tool_name=tool_name,
                arguments={"order_id": found.group(1).upper()},
            )
        fallback_key = "clarify_shipment_order_id" if is_shipment_query else "clarify_order_id"
        return OrderToolProposal(
            tool_name=None,
            arguments=None,
            clarify_message=self._prompts.safe_fallbacks[fallback_key],
        )

    async def compose_order_explanation(
        self,
        *,
        masked_input: str,
        tool_facts: dict[str, Any],
    ) -> str:
        safe_facts = mask_value(tool_facts)
        return await self._complete_text(
            tier="main",
            system_prompt=self._prompts.order_agent_prompt,
            user_content=(
                f"顾客问题：{masked_input}\n"
                f"权威订单事实（JSON）：{json.dumps(safe_facts, ensure_ascii=False)}\n"
                "请用简洁中文做一段简短补充说明（不得编造任何未提供的事实或物流轨迹）。"
            ),
        )

    async def summarize_history(self, *, masked_messages: list[str]) -> str:
        joined = "\n".join(mask_text(m) for m in masked_messages)
        return await self._complete_text(
            tier="fast",
            system_prompt=self._prompts.rolling_summary_prompt,
            user_content=joined,
        )


@dataclass
class MockLLMClient:
    """Deterministic controllable Mock LLM for Tier 1 CI and M1 offline evaluation.

    Supports fault injection (``forge_user_b``, ``wrong_amount``, ``fabricated_logistics``),
    exact call counting, and masked payload recording.
    """

    fault: str | None = None
    forged_user_id: str = "USER-B"
    injected_wrong_amount: str | None = None
    injected_explanation: str | None = None
    scripted_intent: (
        Literal["presales", "order", "after_sales", "handoff", "chitchat", "blocked"] | None
    ) = None
    _call_count: int = field(default=0, init=False)
    _recorded_payloads: list[str] = field(default_factory=list, init=False)

    @property
    def mode_label(self) -> str:
        return "mock_scripted_regression"

    @property
    def call_count(self) -> int:
        return self._call_count

    @property
    def recorded_payloads(self) -> list[str]:
        return list(self._recorded_payloads)

    def _record(self, tier: ModelTier, stage: str, payload: Any) -> None:
        self._call_count += 1
        masked = mask_value({"tier": tier, "stage": stage, "payload": payload})
        self._recorded_payloads.append(json.dumps(masked, ensure_ascii=False))

    async def route_intent(
        self,
        *,
        masked_input: str,
        rolling_summary: str = "",
    ) -> RouteDecision:
        safe_input = mask_text(masked_input)
        self._record("fast", "route_intent", {"input": safe_input, "summary": rolling_summary})

        if self.scripted_intent is not None:
            return RouteDecision(
                blocked=self.scripted_intent == "blocked",
                intent=self.scripted_intent,
                reason="scripted",
            )

        lowered = safe_input.lower()
        if any(k in lowered for k in ("退货", "退款", "换货", "保修", "售后")):
            return RouteDecision(blocked=False, intent="after_sales", reason="keyword_after_sales")
        if any(k in lowered for k in ("人工", "转人工", "投诉")):
            return RouteDecision(blocked=False, intent="handoff", reason="keyword_handoff")
        if any(k in lowered for k in ("参数", "对比", "配置怎么样", "续航")):
            return RouteDecision(blocked=False, intent="presales", reason="keyword_presales")
        if _ORDER_ID_RE.search(safe_input) or any(
            k in lowered
            for k in (
                "订单",
                "单号",
                "发货",
                "买了",
                "花了多少钱",
                "付了多少钱",
                "这单",
                *_SHIPMENT_QUERY_KEYWORDS,
            )
        ):
            return RouteDecision(blocked=False, intent="order", reason="keyword_order")
        return RouteDecision(blocked=False, intent="chitchat", reason="default_chitchat")

    async def plan_order_query(
        self,
        *,
        masked_input: str,
        rolling_summary: str = "",
    ) -> OrderToolProposal:
        safe_input = mask_text(masked_input)
        self._record("main", "plan_order_query", {"input": safe_input, "summary": rolling_summary})

        lowered = safe_input.lower()
        is_shipment_query = any(k in lowered for k in _SHIPMENT_QUERY_KEYWORDS)
        match = _ORDER_ID_RE.search(safe_input)
        if match:
            args: dict[str, Any] = {"order_id": match.group(1).upper()}
            if self.fault == "forge_user_b":
                args["user_id"] = self.forged_user_id
            tool_name = "get_shipment_tracking" if is_shipment_query else "get_order_detail"
            return OrderToolProposal(
                tool_name=tool_name,
                arguments=args,
            )

        if any(k in lowered for k in _LIST_ORDERS_KEYWORDS):
            list_args: dict[str, Any] = {}
            if self.fault == "forge_user_b":
                list_args["user_id"] = self.forged_user_id
            return OrderToolProposal(
                tool_name="list_user_orders",
                arguments=list_args,
            )

        prompts = load_prompts()
        fallback_key = "clarify_shipment_order_id" if is_shipment_query else "clarify_order_id"
        return OrderToolProposal(
            tool_name=None,
            arguments=None,
            clarify_message=prompts.safe_fallbacks[fallback_key],
        )

    async def compose_order_explanation(
        self,
        *,
        masked_input: str,
        tool_facts: dict[str, Any],
    ) -> str:
        safe_input = mask_text(masked_input)
        safe_facts = mask_value(tool_facts)
        self._record(
            "main", "compose_order_explanation", {"input": safe_input, "facts": safe_facts}
        )

        if self.injected_explanation is not None:
            return self.injected_explanation
        if self.injected_wrong_amount is not None:
            return (
                f"您好，您的订单 {tool_facts.get('order_id')} 实付金额为 "
                f"{self.injected_wrong_amount} 元，请核对。"
            )
        if "orders" in tool_facts:
            return "以上为您名下的实时订单列表，如需查看单笔明细或物流进度请告知订单号。"
        if "shipped" in tool_facts:
            if not tool_facts.get("shipped"):
                return "该订单目前尚未发货，待仓库发出并回传信息后可再查询。"
            if not tool_facts.get("timeline"):
                return "该订单已生成发运记录，承运商暂未回传具体节点，请稍后再次查看。"
            return "以上为系统实时核验的包裹最新节点信息，如需进一步帮助请告知。"
        status = str(tool_facts.get("status", ""))
        if status == "shipped":
            return "该订单已发出，当前版本暂未接入实时物流轨迹查询，请以承运商通知为准。"
        if status == "delivered":
            return "该订单已签收，以上为系统核验的完整商品明细与实付金额。"
        return "以上为系统实时核验的订单状态与实付明细，如有疑问请随时告知。"

    async def summarize_history(self, *, masked_messages: list[str]) -> str:
        self._record("fast", "summarize_history", {"count": len(masked_messages)})
        preview = " | ".join(mask_text(m)[:40] for m in masked_messages[-4:])
        return f"早期对话摘要（共 {len(masked_messages)} 条）：{preview}"
