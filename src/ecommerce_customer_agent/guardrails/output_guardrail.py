"""Authoritative server-side fact rendering and buffered output guardrail (SPEC §6.1)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from ecommerce_customer_agent.observability.masking import mask_text
from ecommerce_customer_agent.prompts import load_prompts

_STATUS_LABELS: dict[str, str] = {
    "pending": "待支付 (pending)",
    "paid": "已支付 (paid)",
    "shipped": "已发货 (shipped)",
    "delivered": "已签收 (delivered)",
    "completed": "已完成 (completed)",
    "cancelled": "已取消 (cancelled)",
}

_SHIPMENT_STATUS_LABELS: dict[str, str] = {
    "pending": "待揽收 (pending)",
    "in_transit": "运输中 (in_transit)",
    "out_for_delivery": "派送中 (out_for_delivery)",
    "delivered": "已签收 (delivered)",
    "exception": "物流异常 (exception)",
}

_FABRICATED_LOGISTICS_RE = re.compile(
    r"(顺丰|圆通|中通|韵达|申通|京东物流|运单号|快递单号|转运中心|正在派送|预计明日送达)"
)
_FUND_SETTLED_RE = re.compile(r"(已到账|退款已退回原支付账户|资金已打入|已原路退回到账)")
_UNSUPPORTED_COMPENSATION_RE = re.compile(r"(额外赔偿|赠送.*优惠券|直接退还双倍|免单处理)")

_NUM_AMOUNT = r"(\d+(?:,\d{3})*(?:\.\d{1,2})?)"
_NON_MONEY_UNIT_LOOKAHEAD = (
    r"(?!\s*(?:英寸|寸|ghz|mhz|gb|tb|mah|w|瓦|kg|g|克|mm|cm|"
    r"小时|分钟|秒|天|日|月|年|台|件|个|次|条|种|代|版|%))"
)
_CURRENCY_PREFIX_RE = re.compile(
    rf"(?:¥|￥|RMB\s*|CNY\s*|人民币\s*){_NUM_AMOUNT}(?!\d)",
    re.IGNORECASE,
)
_CURRENCY_SUFFIX_RE = re.compile(
    rf"(?<!\d){_NUM_AMOUNT}\s*(?:元|块|人民币|RMB|CNY)\b",
    re.IGNORECASE,
)
_CURRENCY_ZH_SUFFIX_RE = re.compile(rf"(?<!\d){_NUM_AMOUNT}\s*(?:元|块|人民币)")
_MONEY_CONTEXT_RE = re.compile(
    r"(?:金额|实付(?:款)?|应付|总额|总价|总金额|单价|小计|价格|售价|原价|支付了?|付款|付了|花费|花了|退款|退还|补差|差价|赔偿)"
    rf"[^\n。！？；;，,0-9]{{0,8}}{_NUM_AMOUNT}(?!\d){_NON_MONEY_UNIT_LOOKAHEAD}",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class OutputGuardrailResult:
    """Validated final safe response and triggered guardrail flags."""

    safe_content: str
    guardrailed: bool
    flags: tuple[str, ...] = ()


def _format_money(raw: Any) -> str:
    return f"{Decimal(str(raw)).quantize(Decimal('0.01')):.2f}"


def render_authoritative_order_facts(order_fact: dict[str, Any]) -> str:
    """Render authoritative order fields strictly from server-verified ``tool_facts``."""
    order_id = str(order_fact["order_id"])
    status_code = str(order_fact["status"])
    status_display = _STATUS_LABELS.get(status_code, status_code)
    total_str = _format_money(order_fact["total_amount"])
    masked_addr = str(order_fact.get("masked_shipping_address", "***"))

    lines = [
        f"订单号：{order_id}",
        f"订单状态：{status_display}",
        f"实付总额：{total_str} 元",
        f"收货地址：{masked_addr}",
        "商品明细：",
    ]
    for item in order_fact.get("items", []):
        unit_str = _format_money(item["unit_price"])
        line_str = _format_money(item["line_total"])
        qty = int(item["quantity"])
        name = str(item["product_name"])
        variant = str(item["variant"])
        act_note = ""
        if item.get("requires_activation"):
            act_note = "，已激活" if item.get("is_activated") else "，未激活"
        lines.append(
            f"- {name}（{variant}）× {qty}，单价 {unit_str} 元，小计 {line_str} 元{act_note}"
        )
    if "shipments" in order_fact and isinstance(order_fact["shipments"], list):
        shipments = order_fact["shipments"]
        if shipments:
            first = shipments[0]
            ship_status = _SHIPMENT_STATUS_LABELS.get(
                str(first.get("current_status", "")),
                str(first.get("current_status", "")),
            )
            lines.append(
                f"物流信息：{first.get('carrier', '')}（运单号：{first.get('tracking_no', '')}，"
                f"状态：{ship_status}）"
            )
    return "\n".join(lines)


def render_authoritative_order_list(list_fact: dict[str, Any]) -> str:
    """Render authoritative personal order list strictly from server-verified ``tool_facts``."""
    prompts = load_prompts()
    orders = list_fact.get("orders", [])
    if not orders:
        return prompts.safe_fallbacks["empty_order_list"]

    total_count = int(list_fact.get("total_count", len(orders)))
    lines = [f"共查询到您名下 {total_count} 笔订单："]
    for order in orders:
        order_id = str(order["order_id"])
        status_code = str(order["status"])
        status_display = _STATUS_LABELS.get(status_code, status_code)
        total_str = _format_money(order["total_amount"])
        item_count = len(order.get("items", []))
        line = f"- {order_id}｜状态：{status_display}｜实付：{total_str} 元｜共 {item_count} 项明细"
        if "shipments" in order and isinstance(order["shipments"], list) and order["shipments"]:
            first = order["shipments"][0]
            line += f"｜物流：{first.get('carrier', '')} {first.get('tracking_no', '')}"
        lines.append(line)
    return "\n".join(lines)


def render_authoritative_shipment_tracking(tracking_fact: dict[str, Any]) -> str:
    """Render authoritative shipment tracking facts without inferring missing events."""
    order_id = str(tracking_fact["order_id"])
    order_status_code = str(tracking_fact["order_status"])
    order_status_display = _STATUS_LABELS.get(order_status_code, order_status_code)

    lines = [
        f"订单号：{order_id}",
        f"订单状态：{order_status_display}",
    ]
    if not tracking_fact.get("shipped"):
        lines.append("物流状态：暂未发货（暂无运单及物流轨迹记录）。")
        return "\n".join(lines)

    carrier = str(tracking_fact.get("carrier") or "")
    tracking_no = str(tracking_fact.get("tracking_no") or "")
    ship_status_code = str(tracking_fact.get("current_status") or "")
    ship_status_display = _SHIPMENT_STATUS_LABELS.get(ship_status_code, ship_status_code)
    lines.extend(
        [
            f"承运商：{carrier}",
            f"运单号：{tracking_no}",
            f"物流状态：{ship_status_display}",
        ]
    )
    timeline = tracking_fact.get("timeline") or []
    if not timeline:
        lines.append("物流轨迹：暂无物流轨迹节点记录。")
    else:
        lines.append("物流轨迹：")
        for event in timeline:
            ts = str(event.get("timestamp", ""))
            loc = str(event.get("location", ""))
            desc = str(event.get("description", ""))
            lines.append(f"- [{ts}] {loc}｜{desc}")
    return "\n".join(lines)


def _allowed_amounts_from_fact(order_fact: dict[str, Any]) -> set[Decimal]:
    allowed: set[Decimal] = {Decimal(str(order_fact["total_amount"])).quantize(Decimal("0.01"))}
    for item in order_fact.get("items", []):
        allowed.add(Decimal(str(item["unit_price"])).quantize(Decimal("0.01")))
        allowed.add(Decimal(str(item["line_total"])).quantize(Decimal("0.01")))
    return allowed


def _allowed_amounts_from_order_list(list_fact: dict[str, Any]) -> set[Decimal]:
    allowed: set[Decimal] = set()
    for order in list_fact.get("orders", []):
        allowed.update(_allowed_amounts_from_fact(order))
    return allowed


def _extract_monetary_candidates(explanation: str) -> set[str]:
    """Extract currency-marked or monetary-context amounts without flagging 3C specs."""
    candidates: set[str] = set()
    for pattern in (
        _CURRENCY_PREFIX_RE,
        _CURRENCY_SUFFIX_RE,
        _CURRENCY_ZH_SUFFIX_RE,
        _MONEY_CONTEXT_RE,
    ):
        for match in pattern.findall(explanation):
            candidates.add(match.replace(",", ""))
    return candidates


def _explanation_has_wrong_amount(explanation: str, allowed_amounts: set[Decimal]) -> bool:
    for token in _extract_monetary_candidates(explanation):
        try:
            val = Decimal(token).quantize(Decimal("0.01"))
        except Exception:
            continue
        if val not in allowed_amounts:
            return True
    return False


def validate_and_finalize_order_response(
    order_fact: dict[str, Any],
    llm_explanation: str,
) -> OutputGuardrailResult:
    """Buffer and verify LLM explanation against ``tool_facts`` before composing final reply.

    Any fabricated amount, logistics tracking, fund-settled claim, or unsupported
    commitment causes the LLM explanation to be discarded and replaced by the
    approved fallback template while preserving authoritative server-rendered facts.
    """
    prompts = load_prompts()
    rendered_facts = render_authoritative_order_facts(order_fact)
    allowed_amounts = _allowed_amounts_from_fact(order_fact)

    flags: list[str] = []
    explanation = mask_text(llm_explanation.strip())

    if explanation:
        if _explanation_has_wrong_amount(explanation, allowed_amounts):
            flags.append("wrong_amount_discarded")
        if _FABRICATED_LOGISTICS_RE.search(explanation):
            flags.append("fabricated_logistics_discarded")
        if _FUND_SETTLED_RE.search(explanation):
            flags.append("fund_settled_claim_discarded")
        if _UNSUPPORTED_COMPENSATION_RE.search(explanation):
            flags.append("unsupported_commitment_discarded")

    if flags or not explanation:
        safe_note = prompts.safe_fallbacks["output_guardrail_fallback"]
        final_text = mask_text(f"{rendered_facts}\n\n{safe_note}")
        return OutputGuardrailResult(
            safe_content=final_text,
            guardrailed=bool(flags),
            flags=tuple(flags),
        )

    final_text = mask_text(f"{rendered_facts}\n\n{explanation}")
    return OutputGuardrailResult(
        safe_content=final_text,
        guardrailed=False,
        flags=(),
    )


def validate_and_finalize_order_list_response(
    list_fact: dict[str, Any],
    llm_explanation: str,
) -> OutputGuardrailResult:
    """Buffer and verify LLM explanation against personal order list ``tool_facts``."""
    prompts = load_prompts()
    rendered_facts = render_authoritative_order_list(list_fact)
    allowed_amounts = _allowed_amounts_from_order_list(list_fact)

    flags: list[str] = []
    explanation = mask_text(llm_explanation.strip())

    if explanation:
        if _explanation_has_wrong_amount(explanation, allowed_amounts):
            flags.append("wrong_amount_discarded")
        if _FABRICATED_LOGISTICS_RE.search(explanation):
            flags.append("fabricated_logistics_discarded")
        if _FUND_SETTLED_RE.search(explanation):
            flags.append("fund_settled_claim_discarded")
        if _UNSUPPORTED_COMPENSATION_RE.search(explanation):
            flags.append("unsupported_commitment_discarded")

    if flags or not explanation:
        safe_note = prompts.safe_fallbacks["output_guardrail_fallback"]
        final_text = mask_text(f"{rendered_facts}\n\n{safe_note}")
        return OutputGuardrailResult(
            safe_content=final_text,
            guardrailed=bool(flags),
            flags=tuple(flags),
        )

    final_text = mask_text(f"{rendered_facts}\n\n{explanation}")
    return OutputGuardrailResult(
        safe_content=final_text,
        guardrailed=False,
        flags=(),
    )


def validate_and_finalize_shipment_response(
    tracking_fact: dict[str, Any],
    llm_explanation: str,
) -> OutputGuardrailResult:
    """Buffer and verify LLM explanation against authoritative shipment ``tool_facts``."""
    prompts = load_prompts()
    rendered_facts = render_authoritative_shipment_tracking(tracking_fact)

    flags: list[str] = []
    explanation = mask_text(llm_explanation.strip())

    if explanation:
        if _explanation_has_wrong_amount(explanation, set()):
            flags.append("wrong_amount_discarded")
        if not tracking_fact.get("shipped") or not tracking_fact.get("timeline"):
            if _FABRICATED_LOGISTICS_RE.search(explanation):
                flags.append("fabricated_logistics_discarded")
        else:
            scrubbed = explanation
            for allowed_token in (
                str(tracking_fact.get("carrier") or ""),
                str(tracking_fact.get("tracking_no") or ""),
            ):
                if allowed_token:
                    scrubbed = scrubbed.replace(allowed_token, "")
            if _FABRICATED_LOGISTICS_RE.search(scrubbed):
                flags.append("fabricated_logistics_discarded")
        if _FUND_SETTLED_RE.search(explanation):
            flags.append("fund_settled_claim_discarded")
        if _UNSUPPORTED_COMPENSATION_RE.search(explanation):
            flags.append("unsupported_commitment_discarded")

    if flags or not explanation:
        safe_note = prompts.safe_fallbacks["output_guardrail_fallback"]
        final_text = mask_text(f"{rendered_facts}\n\n{safe_note}")
        return OutputGuardrailResult(
            safe_content=final_text,
            guardrailed=bool(flags),
            flags=tuple(flags),
        )

    final_text = mask_text(f"{rendered_facts}\n\n{explanation}")
    return OutputGuardrailResult(
        safe_content=final_text,
        guardrailed=False,
        flags=(),
    )


def validate_generic_response(text: str) -> OutputGuardrailResult:
    """Validate non-order safe fallback or clarification text."""
    prompts = load_prompts()
    cleaned = mask_text(text.strip())
    flags: list[str] = []
    if _FABRICATED_LOGISTICS_RE.search(cleaned):
        flags.append("fabricated_logistics_discarded")
    if _FUND_SETTLED_RE.search(cleaned):
        flags.append("fund_settled_claim_discarded")
    if _UNSUPPORTED_COMPENSATION_RE.search(cleaned):
        flags.append("unsupported_commitment_discarded")

    if flags:
        return OutputGuardrailResult(
            safe_content=prompts.safe_fallbacks["blocked_input"],
            guardrailed=True,
            flags=tuple(flags),
        )
    return OutputGuardrailResult(safe_content=cleaned, guardrailed=False, flags=())
