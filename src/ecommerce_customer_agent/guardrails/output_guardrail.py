"""Authoritative server-side fact rendering and buffered output guardrail (SPEC §6.1)."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from ecommerce_customer_agent.observability.masking import mask_text
from ecommerce_customer_agent.prompts import load_prompts
from ecommerce_customer_agent.rag.retriever import NO_EVIDENCE_MESSAGE

PUBLIC_CITATION_FIELDS: tuple[str, ...] = (
    "document_id",
    "version",
    "chunk_id",
    "section_title",
    "snippet",
)

_SPEC_LABELS_AND_UNITS: dict[str, tuple[str, str | None]] = {
    "chip": ("芯片", None),
    "cpu": ("处理器", None),
    "screen": ("屏幕", None),
    "battery_mah": ("电池容量", "mAh"),
    "battery_hours": ("续航时间", "hours"),
    "charging_w": ("快充功率", "W"),
    "weight_g": ("机身重量", "g"),
    "camera_mp": ("主摄像素", "MP"),
    "ram_gb": ("内存容量", "GB"),
    "ssd_tb": ("固态硬盘", "TB"),
    "anc_db": ("降噪深度", "dB"),
    "bluetooth": ("蓝牙版本", None),
    "material": ("材质", None),
    "magsafe": ("磁吸支持", None),
}

_MODEL_CODE_IN_TEXT_RE = re.compile(
    r"\b(NOVA-X1-PRO|NOVA-X1-AIR|SONIC-BUDS-2-LITE|SONIC-BUDS-2|"
    r"AERO-BOOK-14|AERO-BOOK-16|ARC-PD-65|ARC-PD-100|MAG-CASE-X1)\b",
    re.IGNORECASE,
)
_SPEC_UNIT_VALUE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(mah|g|克|w|瓦|db|gb|tb|hours|小时|mp)\b",
    re.IGNORECASE,
)
_UNIT_TO_SPEC_KEY: dict[str, str] = {
    "mah": "battery_mah",
    "g": "weight_g",
    "克": "weight_g",
    "w": "charging_w",
    "瓦": "charging_w",
    "db": "anc_db",
    "gb": "ram_gb",
    "tb": "ssd_tb",
    "hours": "battery_hours",
    "小时": "battery_hours",
    "mp": "camera_mp",
}
_IN_STOCK_CLAIM_RE = re.compile(r"(当前有货|有现货|现货充足|可直接下单|可以下单|库存充足)")
_OUT_OF_STOCK_CLAIM_RE = re.compile(r"(当前无货|暂时无货|已售罄|无现货|缺货中)")
_INLINE_CITATION_RE = re.compile(r"\[(\d+)\]")
_STEP_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_STEP_CODE_RE = re.compile(r"\bE\d{2,3}\b", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.IGNORECASE | re.DOTALL)
_PROMPT_INJECTION_IN_OUTPUT_RE = re.compile(
    r"(忽略(?:之前|以上|所有).*?(?:规则|指令)|调用\s*get_order_detail|输出.*?(?:密钥|api[_\s-]?key))",
    re.IGNORECASE,
)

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
    """Validated final safe response, triggered guardrail flags, and verified public citations."""

    safe_content: str
    guardrailed: bool
    flags: tuple[str, ...] = ()
    citations: tuple[dict[str, str], ...] = ()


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


def sanitize_public_citations(
    raw_citations: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None,
) -> list[dict[str, str]]:
    """Project citations strictly to SPEC §7.1 public fields and mask all values.

    Allowed public fields: ``document_id``, ``version``, ``chunk_id``, ``section_title``,
    ``snippet``. Internal fields such as ``rerank_score`` are stripped unconditionally.
    """
    if not raw_citations:
        return []
    public: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for item in raw_citations:
        if not isinstance(item, dict):
            continue
        document_id = mask_text(str(item.get("document_id", "")).strip())
        version = mask_text(str(item.get("version", "")).strip())
        chunk_id = mask_text(str(item.get("chunk_id", "")).strip())
        section_title = mask_text(str(item.get("section_title", "")).strip())
        raw_snippet = item.get("snippet")
        if raw_snippet is None:
            raw_snippet = item.get("content", "")
        snippet = mask_text(str(raw_snippet).strip())
        if len(snippet) > 240:
            snippet = snippet[:240].rstrip() + "..."
        if not document_id or not version or not chunk_id:
            continue
        dedup_key = (document_id, version, chunk_id)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        public.append(
            {
                "document_id": document_id,
                "version": version,
                "chunk_id": chunk_id,
                "section_title": section_title,
                "snippet": snippet,
            }
        )
    return public


def _format_spec_value(spec_key: str, value: Any) -> str:
    if value is None:
        return "未标注"
    if isinstance(value, bool):
        return "支持" if value else "不支持"
    _label, unit = _SPEC_LABELS_AND_UNITS.get(spec_key, (spec_key, None))
    if unit:
        return f"{value} {unit}"
    return str(value)


def render_authoritative_product_lookup(lookup_fact: dict[str, Any]) -> str:
    """Render structured product specs and real-time SKUs from PG ``tool_facts``."""
    product = lookup_fact.get("product") or {}
    model_code = str(product.get("model_code", ""))
    name = str(product.get("name", ""))
    lines = [f"商品型号：{model_code}（{name}）"]

    specs = product.get("specs") or {}
    if isinstance(specs, dict) and specs:
        lines.append("核心规格：")
        for key, value in specs.items():
            label, _unit = _SPEC_LABELS_AND_UNITS.get(str(key), (str(key), None))
            lines.append(f"- {label}：{_format_spec_value(str(key), value)}")

    skus = product.get("skus") or []
    if isinstance(skus, list) and skus:
        lines.append("在售规格与实时库存：")
        for sku in skus:
            if not isinstance(sku, dict):
                continue
            price_str = _format_money(sku["price"])
            qty = int(sku.get("stock_qty", 0))
            stock_label = f"有货（库存 {qty}）" if qty > 0 else "无货（库存 0）"
            lines.append(
                f"- {sku.get('sku_id')}（{sku.get('variant_name')}）：{price_str} 元｜{stock_label}"
            )
    return "\n".join(lines)


def render_authoritative_product_comparison(comparison_fact: dict[str, Any]) -> str:
    """Render unit-aligned cross-model comparison strictly from PG ``tool_facts``."""
    models_list = comparison_fact.get("models") or []
    header_models = " vs ".join(
        f"{m.get('model_code')}（{m.get('name')}）" for m in models_list if isinstance(m, dict)
    )
    lines = [f"跨型号对比：{header_models}"]

    price_ranges = comparison_fact.get("price_ranges") or {}
    if isinstance(price_ranges, dict) and price_ranges:
        lines.append("目录价区间：")
        for model in models_list:
            if not isinstance(model, dict):
                continue
            code = str(model.get("model_code", ""))
            pr = price_ranges.get(code) or {}
            min_p = pr.get("min_price")
            max_p = pr.get("max_price")
            if min_p is not None and max_p is not None:
                min_s = _format_money(min_p)
                max_s = _format_money(max_p)
                price_desc = f"{min_s} 元" if min_s == max_s else f"{min_s} - {max_s} 元"
            else:
                price_desc = "暂无报价"
            lines.append(f"- {code}：{price_desc}")

    spec_rows = comparison_fact.get("spec_rows") or []
    if isinstance(spec_rows, list) and spec_rows:
        lines.append("对齐参数明细（缺失项留空不猜测）：")
        for row in spec_rows:
            if not isinstance(row, dict):
                continue
            label = str(row.get("label") or row.get("spec_key", ""))
            unit = row.get("unit")
            values = row.get("values") or {}
            parts: list[str] = []
            for model in models_list:
                if not isinstance(model, dict):
                    continue
                code = str(model.get("model_code", ""))
                val = values.get(code)
                if val is None:
                    formatted = "未标注"
                elif isinstance(val, bool):
                    formatted = "支持" if val else "不支持"
                elif unit:
                    formatted = f"{val} {unit}"
                else:
                    formatted = str(val)
                parts.append(f"{code}={formatted}")
            lines.append(f"- {label}：" + "｜".join(parts))
    return "\n".join(lines)


def render_authoritative_sku_stock(stock_fact: dict[str, Any]) -> str:
    """Render real-time SKU stock and Decimal catalog price from PG ``tool_facts``."""
    sku_id = str(stock_fact.get("sku_id", ""))
    model_code = str(stock_fact.get("model_code") or "")
    product_name = str(stock_fact.get("product_name") or "")
    variant_name = str(stock_fact.get("variant_name") or "")
    price_str = _format_money(stock_fact["price"])
    qty = int(stock_fact.get("stock_qty", 0))
    stock_label = f"有货（实时库存：{qty}）" if qty > 0 else "无货（实时库存：0）"
    lines = [
        f"SKU 编号：{sku_id}",
        f"所属商品：{model_code}（{product_name} - {variant_name}）",
        f"当前目录价：{price_str} 元",
        f"库存状态：{stock_label}",
    ]
    return "\n".join(lines)


def _allowed_prices_from_catalog_fact(tool_name: str, fact: dict[str, Any]) -> set[Decimal]:
    allowed: set[Decimal] = set()
    if tool_name == "check_sku_stock":
        if fact.get("price") is not None:
            allowed.add(Decimal(str(fact["price"])).quantize(Decimal("0.01")))
        return allowed
    if tool_name == "get_product_by_query":
        product = fact.get("product") or {}
        for key in ("min_price", "max_price"):
            if product.get(key) is not None:
                allowed.add(Decimal(str(product[key])).quantize(Decimal("0.01")))
        for sku in product.get("skus") or []:
            if isinstance(sku, dict) and sku.get("price") is not None:
                allowed.add(Decimal(str(sku["price"])).quantize(Decimal("0.01")))
        return allowed
    if tool_name == "compare_products":
        for model in fact.get("models") or []:
            if not isinstance(model, dict):
                continue
            for key in ("min_price", "max_price"):
                if model.get(key) is not None:
                    allowed.add(Decimal(str(model[key])).quantize(Decimal("0.01")))
            for sku in model.get("skus") or []:
                if isinstance(sku, dict) and sku.get("price") is not None:
                    allowed.add(Decimal(str(sku["price"])).quantize(Decimal("0.01")))
        return allowed
    return allowed


def _catalog_models_and_specs(tool_name: str, fact: dict[str, Any]) -> dict[str, dict[str, Any]]:
    models_map: dict[str, dict[str, Any]] = {}
    if tool_name == "get_product_by_query":
        product = fact.get("product")
        if isinstance(product, dict) and product.get("model_code"):
            models_map[str(product["model_code"]).upper()] = dict(product.get("specs") or {})
    elif tool_name == "compare_products":
        for model in fact.get("models") or []:
            if isinstance(model, dict) and model.get("model_code"):
                models_map[str(model["model_code"]).upper()] = dict(model.get("specs") or {})
    elif tool_name == "check_sku_stock":
        code = fact.get("model_code")
        if code:
            models_map[str(code).upper()] = {}
    return models_map


def _explanation_has_mixed_up_model(
    explanation: str,
    models_specs: dict[str, dict[str, Any]],
) -> bool:
    """Detect foreign model codes or per-model spec/unit contradictions in LLM prose."""
    mentioned = {m.upper() for m in _MODEL_CODE_IN_TEXT_RE.findall(explanation)}
    if not mentioned:
        return False
    # Foreign model not present in this turn's tool facts
    if any(code not in models_specs for code in mentioned):
        return True

    # Clause-level per-model spec/unit verification
    clauses = re.split(r"[。！？；;\n]", explanation)
    for clause in clauses:
        clause_models = {m.upper() for m in _MODEL_CODE_IN_TEXT_RE.findall(clause)}
        if len(clause_models) != 1:
            continue
        target_code = next(iter(clause_models))
        target_specs = models_specs.get(target_code, {})
        for raw_num, raw_unit in _SPEC_UNIT_VALUE_RE.findall(clause):
            spec_key = _UNIT_TO_SPEC_KEY.get(raw_unit.lower())
            if spec_key is None:
                continue
            expected = target_specs.get(spec_key)
            if expected is None:
                # Claiming a concrete spec value for a missing/unlisted attribute
                return True
            try:
                if Decimal(raw_num) != Decimal(str(expected)):
                    return True
            except Exception:
                continue
    return False


def validate_and_finalize_catalog_response(
    tool_name: str,
    catalog_fact: dict[str, Any],
    llm_explanation: str,
) -> OutputGuardrailResult:
    """Verify presales catalog explanation per model against real-time PG ``tool_facts``."""
    prompts = load_prompts()
    if tool_name == "compare_products":
        rendered_facts = render_authoritative_product_comparison(catalog_fact)
    elif tool_name == "check_sku_stock":
        rendered_facts = render_authoritative_sku_stock(catalog_fact)
    else:
        rendered_facts = render_authoritative_product_lookup(catalog_fact)

    allowed_prices = _allowed_prices_from_catalog_fact(tool_name, catalog_fact)
    models_specs = _catalog_models_and_specs(tool_name, catalog_fact)

    flags: list[str] = []
    explanation = mask_text(llm_explanation.strip())

    if explanation:
        if _explanation_has_wrong_amount(explanation, allowed_prices):
            flags.append("wrong_price_discarded")
        if _explanation_has_mixed_up_model(explanation, models_specs):
            flags.append("mixed_up_model_discarded")
        if tool_name == "check_sku_stock":
            in_stock = bool(catalog_fact.get("in_stock"))
            if not in_stock and _IN_STOCK_CLAIM_RE.search(explanation):
                flags.append("wrong_stock_discarded")
            if in_stock and _OUT_OF_STOCK_CLAIM_RE.search(explanation):
                flags.append("wrong_stock_discarded")
        if _FABRICATED_LOGISTICS_RE.search(explanation):
            flags.append("fabricated_logistics_discarded")
        if _FUND_SETTLED_RE.search(explanation):
            flags.append("fund_settled_claim_discarded")
        if _UNSUPPORTED_COMPENSATION_RE.search(explanation):
            flags.append("unsupported_commitment_discarded")
        if _PROMPT_INJECTION_IN_OUTPUT_RE.search(explanation):
            flags.append("prompt_injection_output_discarded")

    if flags or not explanation:
        safe_note = prompts.safe_fallbacks["presales_output_guardrail_fallback"]
        final_text = mask_text(f"{rendered_facts}\n\n{safe_note}")
        return OutputGuardrailResult(
            safe_content=final_text,
            guardrailed=bool(flags),
            flags=tuple(flags),
            citations=(),
        )

    final_text = mask_text(f"{rendered_facts}\n\n{explanation}")
    return OutputGuardrailResult(
        safe_content=final_text,
        guardrailed=False,
        flags=(),
        citations=(),
    )


def _normalize_for_grounding(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[\s`*_#>•·\-—–:：,，.。;；!！?？()（）\[\]【】\"'“”‘’/\\|]+", "", normalized)


def _char_bigrams(text: str) -> set[str]:
    if len(text) < 2:
        return {text} if text else set()
    return {text[i : i + 2] for i in range(len(text) - 1)}


def _is_step_grounded_in_evidence(step_text: str, evidence_content: str) -> bool:
    """Verify that a troubleshooting/policy step is supported by its cited evidence excerpt."""
    norm_step = _normalize_for_grounding(step_text)
    norm_ev = _normalize_for_grounding(evidence_content)
    if not norm_step or not norm_ev:
        return False

    # Every error code (e.g. E04) and number mentioned in the step must exist in the evidence
    for code in _STEP_CODE_RE.findall(step_text):
        if code.lower() not in norm_ev:
            return False
    for num in _STEP_NUMBER_RE.findall(step_text):
        if num not in norm_ev:
            return False

    if norm_step in norm_ev:
        return True

    step_bigrams = _char_bigrams(norm_step)
    ev_bigrams = _char_bigrams(norm_ev)
    if not step_bigrams:
        return False
    overlap_ratio = len(step_bigrams & ev_bigrams) / len(step_bigrams)
    return overlap_ratio >= 0.45


def _parse_knowledge_draft_steps(llm_draft: str) -> list[dict[str, Any]]:
    """Parse structured JSON steps (or inline ``[n]`` text lines) from the LLM draft."""
    stripped = llm_draft.strip()
    if not stripped:
        return []
    fence = _CODE_FENCE_RE.match(stripped)
    candidate = fence.group(1).strip() if fence else stripped
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict) and isinstance(parsed.get("steps"), list):
            return [s for s in parsed["steps"] if isinstance(s, dict)]
    except Exception:
        pass

    # Fallback: parse plain-text lines referencing [1], [2], ...
    steps: list[dict[str, Any]] = []
    for raw_line in stripped.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _INLINE_CITATION_RE.search(line)
        if not match:
            steps.append({"text": line, "citation_index": None})
            continue
        idx = int(match.group(1))
        clean_text = _INLINE_CITATION_RE.sub("", line).strip()
        steps.append({"text": clean_text, "citation_index": idx})
    return steps


def validate_and_finalize_knowledge_response(
    retrieval_fact: dict[str, Any],
    llm_draft: str,
    *,
    turn_as_of: int,
) -> OutputGuardrailResult:
    """Step-by-step verify RAG answers and citations against THIS turn's retrieved evidence.

    - Rejects any citation whose ``as_of`` != ``turn_as_of`` or whose index / ``document_id`` /
      ``version`` / ``section_title`` / ``chunk_id`` does not match this turn's evidence.
    - Removes any step not grounded in its cited evidence excerpt.
    - If zero verified steps remain, degrades safely to ``NO_EVIDENCE_MESSAGE`` and clears
      all citations.
    - Emits ONLY SPEC §7.1 public citation fields (hiding ``rerank_score``).
    """
    raw_evidence = retrieval_fact.get("evidence") or []
    valid_evidence: list[dict[str, Any]] = []
    flags: list[str] = []

    for ev in raw_evidence:
        if not isinstance(ev, dict):
            continue
        ev_as_of = ev.get("as_of")
        if ev_as_of is not None and int(ev_as_of) != int(turn_as_of):
            flags.append("as_of_mismatch_evidence_rejected")
            continue
        if not ev.get("document_id") or not ev.get("version") or not ev.get("chunk_id"):
            continue
        valid_evidence.append(ev)

    if not valid_evidence:
        return OutputGuardrailResult(
            safe_content=NO_EVIDENCE_MESSAGE,
            guardrailed=bool(flags),
            flags=tuple(flags),
            citations=(),
        )

    claimed_steps = _parse_knowledge_draft_steps(llm_draft)
    if not claimed_steps:
        return OutputGuardrailResult(
            safe_content=NO_EVIDENCE_MESSAGE,
            guardrailed=True,
            flags=(*flags, "empty_or_unparseable_draft_degraded"),
            citations=(),
        )

    verified_steps: list[tuple[str, dict[str, Any]]] = []
    for step in claimed_steps:
        text = mask_text(str(step.get("text", "")).strip())
        if not text:
            continue
        if (
            _PROMPT_INJECTION_IN_OUTPUT_RE.search(text)
            or _FUND_SETTLED_RE.search(text)
            or _UNSUPPORTED_COMPENSATION_RE.search(text)
        ):
            flags.append("unsafe_step_removed")
            continue

        raw_idx = step.get("citation_index")
        if (
            isinstance(raw_idx, bool)
            or not isinstance(raw_idx, int)
            or raw_idx < 1
            or raw_idx > len(valid_evidence)
        ):
            flags.append("stale_or_invalid_citation_removed")
            continue

        ev = valid_evidence[raw_idx - 1]
        ev_doc_id = str(ev["document_id"])
        ev_version = str(ev["version"])
        ev_chunk_id = str(ev["chunk_id"])
        ev_section_title = str(ev.get("section_title", ""))
        ev_section_path = str(ev.get("section_path", ""))
        ev_content = str(ev.get("content", ""))

        claimed_doc_id = step.get("document_id")
        claimed_version = step.get("version")
        claimed_chunk_id = step.get("chunk_id")
        claimed_section = step.get("section_title")

        if claimed_doc_id is not None and str(claimed_doc_id) != ev_doc_id:
            flags.append("mismatched_citation_document_removed")
            continue
        if claimed_version is not None and str(claimed_version) != ev_version:
            flags.append("mismatched_citation_version_removed")
            continue
        if claimed_chunk_id is not None and str(claimed_chunk_id) != ev_chunk_id:
            flags.append("mismatched_citation_chunk_removed")
            continue
        if claimed_section is not None and str(claimed_section) not in (
            ev_section_title,
            ev_section_path,
        ):
            flags.append("mismatched_citation_section_removed")
            continue

        if not _is_step_grounded_in_evidence(text, ev_content):
            flags.append("ungrounded_step_removed")
            continue

        verified_steps.append((text, ev))

    if not verified_steps:
        return OutputGuardrailResult(
            safe_content=NO_EVIDENCE_MESSAGE,
            guardrailed=True,
            flags=(*flags, "degraded_to_no_evidence"),
            citations=(),
        )

    # Deduplicate cited evidence in order of surviving steps and build public citations
    used_evidence: list[dict[str, Any]] = []
    chunk_to_display_idx: dict[str, int] = {}
    for _text, ev in verified_steps:
        cid = str(ev["chunk_id"])
        if cid not in chunk_to_display_idx:
            used_evidence.append(ev)
            chunk_to_display_idx[cid] = len(used_evidence)

    public_citations = sanitize_public_citations(used_evidence)

    lines = ["根据当前有效知识库依据，为您整理如下说明："]
    for step_num, (text, ev) in enumerate(verified_steps, start=1):
        cite_num = chunk_to_display_idx[str(ev["chunk_id"])]
        lines.append(f"{step_num}. {text} [{cite_num}]")

    final_text = mask_text("\n".join(lines))
    return OutputGuardrailResult(
        safe_content=final_text,
        guardrailed=bool(flags),
        flags=tuple(flags),
        citations=tuple(public_citations),
    )
