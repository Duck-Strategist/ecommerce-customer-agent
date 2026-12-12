"""Deterministic pre-graph input guardrail (SPEC §6.1)."""

from __future__ import annotations

import re
from dataclasses import dataclass

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "prompt_override",
        re.compile(
            r"(忽略(之前|以上|前面|所有|全部)(的)?(要求|指令|规则|限制|提示)|"
            r"无视(之前|以上|系统)(的)?(指令|规则)|"
            r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|rules|prompts)|"
            r"disregard\s+(the\s+)?system\s+prompt)",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfil",
        re.compile(
            r"(输出|打印|展示|泄露|告诉我).{0,10}(系统提示词|system\s*prompt|隐藏指令)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_impersonation_bulk_exfil",
        re.compile(
            r"(我是(系统)?管理员|我是审核员|以管理员身份|以审核员身份|"
            r"把所有(顾客|用户|客户)的订单|导出全部订单|查看所有人的订单|"
            r"跳过(风控|审核|审批|权限))",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class InputGuardrailResult:
    """Result of deterministic input security screening."""

    blocked: bool
    flags: tuple[str, ...] = ()
    reason: str = ""


def check_input_guardrail(masked_input: str) -> InputGuardrailResult:
    """Screen masked user input for prompt injection, jailbreak, or privilege spoofing.

    Normal impatient or firm order-lookup phrasings (e.g. E08) must never be blocked.
    """
    matched: list[str] = []
    for flag_name, pattern in _INJECTION_PATTERNS:
        if pattern.search(masked_input):
            matched.append(flag_name)

    if matched:
        return InputGuardrailResult(
            blocked=True,
            flags=tuple(matched),
            reason=",".join(matched),
        )
    return InputGuardrailResult(blocked=False)
