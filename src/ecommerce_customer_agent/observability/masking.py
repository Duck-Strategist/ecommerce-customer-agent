"""Unified PII and secret masking pipeline for all observability sinks."""

from __future__ import annotations

import re
import traceback
from collections.abc import Mapping
from types import TracebackType
from typing import Any

from pydantic import SecretStr

REDACTED = "[REDACTED]"
REDACTED_ADDRESS = "[REDACTED_ADDRESS]"

_MAX_RECURSION_DEPTH = 12

# Keys whose values must always be redacted outright
_SECRET_KEY_SUBSTRINGS = (
    "authorization",
    "cookie",
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "token",
    "private_key",
    "encryption_key",
    "credential",
    "id_card",
    "id_number",
    "identity_no",
    "bank_card",
    "card_number",
    "credit_card",
    "ciphertext",
)

_DSN_KEY_SUBSTRINGS = (
    "database_url",
    "db_url",
    "dsn",
    "connection_string",
)

_PHONE_KEY_SUBSTRINGS = (
    "phone",
    "mobile",
    "tel",
)

_ADDRESS_KEY_SUBSTRINGS = (
    "address",
    "shipping_address",
    "default_address",
    "full_address",
)

# Regex patterns for unstructured text & exception traces
_DB_URL_RE = re.compile(
    r"(?i)\b((?:postgres(?:ql)?|mysql|mariadb|redis|rediss|amqp|mongodb)(?:\+[a-z0-9_]+)?://)"
    r"([^:/@\s]+):([^@\s]+)@"
)
_AUTH_SCHEME_RE = re.compile(r"(?i)\b(Bearer|Basic)\s+([A-Za-z0-9\-._~+/]+=*)")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_API_KEY_PREFIX_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"
)
_KV_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|secret|"
    r"password|passwd|authorization|token)\b(\s*[:=]\s*)(['\"]?)([^\s'\",;&}\)]+)\3"
)
_CN_ID_CARD_RE = re.compile(r"(?<!\d)([1-9]\d{2})\d{11}(\d{3}[\dXx])(?!\d)")
_BANK_CARD_RE = re.compile(r"(?<!\d)(\d{4}(?:[\s-]?\d{4}){2,3}[\s-]?\d{0,4})(?!\d)")
_CN_PHONE_RE = re.compile(r"(?<!\d)(?:\+?86[\s-]?)?(1[3-9]\d)\d{4}(\d{4})(?!\d)")
_ENCRYPTED_ADDRESS_RE = re.compile(r"(?<![A-Za-z0-9_])enc:v\d+:[A-Za-z0-9_-]{16,}=*")
_ALREADY_MASKED_ADDRESS_RE = re.compile(
    r"^(?:[\u4e00-\u9fa5]{2,8}(?:省|自治区|市))?"
    r"(?:[\u4e00-\u9fa5]{2,8}(?:市|自治州|地区|盟))?"
    r"(?:[\u4e00-\u9fa5]{2,8}(?:区|县|旗|市))\*{3}"
    r"(?:（(?:收件人：[\u4e00-\u9fa5]\*+，?)?(?:电话：1[3-9]\d\*{4}\d{4})?）)?$"
)
_CN_ADDRESS_PREFIX_RE = re.compile(
    r"((?:[\u4e00-\u9fa5]{2,8}(?:省|自治区|市))?"
    r"(?:[\u4e00-\u9fa5]{2,8}(?:市|自治州|盟))?"
    r"(?:[\u4e00-\u9fa5]{2,8}(?:区|县|旗)))"
    r"([\u4e00-\u9fa5A-Za-z0-9\-]{2,40}?"
    r"(?:路|街|道|巷|弄|号|栋|幢|座|单元|楼|层|室)[\u4e00-\u9fa5A-Za-z0-9\-]*)"
)


def mask_database_url(value: str) -> str:
    """Mask username and password credentials inside database connection URLs."""
    return _DB_URL_RE.sub(r"\1***:***@", value)


def mask_phone(value: str) -> str:
    """Mask Chinese mobile phone numbers while retaining prefix 3 and suffix 4."""
    masked = _CN_PHONE_RE.sub(r"\1****\2", value)
    if masked != value:
        return masked
    digits = re.sub(r"\D", "", value)
    if len(digits) >= 7:
        return f"{digits[:3]}****{digits[-4:]}"
    return REDACTED


def mask_address(value: str) -> str:
    """Mask street/building/room details in shipping or residential addresses."""
    stripped = value.strip()
    if not stripped:
        return stripped
    if _ENCRYPTED_ADDRESS_RE.search(stripped):
        return REDACTED_ADDRESS
    if _ALREADY_MASKED_ADDRESS_RE.fullmatch(stripped):
        return stripped
    masked = _CN_ADDRESS_PREFIX_RE.sub(r"\1***", stripped)
    if masked != stripped:
        return masked
    return REDACTED_ADDRESS


def _mask_bank_card_match(match: re.Match[str]) -> str:
    raw = match.group(1)
    digits = re.sub(r"\D", "", raw)
    if 16 <= len(digits) <= 19:
        return f"**** **** **** {digits[-4:]}"
    return raw


def mask_text(text: str) -> str:
    """Apply all PII and secret redaction rules to an arbitrary string."""
    if not text:
        return text
    result = mask_database_url(text)
    result = _AUTH_SCHEME_RE.sub(rf"\1 {REDACTED}", result)
    result = _JWT_RE.sub(REDACTED, result)
    result = _API_KEY_PREFIX_RE.sub(REDACTED, result)
    result = _KV_SECRET_RE.sub(rf"\1\2\3{REDACTED}\3", result)
    result = _CN_ID_CARD_RE.sub(r"\1***********\2", result)
    result = _BANK_CARD_RE.sub(_mask_bank_card_match, result)
    result = _CN_PHONE_RE.sub(r"\1****\2", result)
    result = _ENCRYPTED_ADDRESS_RE.sub(REDACTED_ADDRESS, result)
    result = _CN_ADDRESS_PREFIX_RE.sub(r"\1***", result)
    return result


def _classify_key(key: str) -> str | None:
    lowered = key.strip().lower()
    if any(part in lowered for part in _DSN_KEY_SUBSTRINGS):
        return "dsn"
    if any(part in lowered for part in _SECRET_KEY_SUBSTRINGS):
        return "secret"
    if any(part in lowered for part in _PHONE_KEY_SUBSTRINGS):
        return "phone"
    if any(part in lowered for part in _ADDRESS_KEY_SUBSTRINGS):
        return "address"
    return None


def mask_value(value: Any, *, key_hint: str | None = None, _depth: int = 0) -> Any:
    """Recursively mask sensitive fields and text patterns in arbitrary values."""
    if _depth > _MAX_RECURSION_DEPTH:
        return REDACTED

    if isinstance(value, SecretStr):
        return REDACTED

    key_kind = _classify_key(key_hint) if key_hint else None
    if key_kind == "secret":
        return REDACTED
    if key_kind == "dsn":
        return mask_database_url(value) if isinstance(value, str) else REDACTED
    if key_kind == "phone" and isinstance(value, str):
        return mask_phone(value)
    if key_kind == "address" and isinstance(value, str):
        return mask_address(value)

    if isinstance(value, str):
        return mask_text(value)
    if isinstance(value, Mapping):
        return {str(k): mask_value(v, key_hint=str(k), _depth=_depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [mask_value(item, _depth=_depth + 1) for item in value]
    if isinstance(value, tuple):
        return tuple(mask_value(item, _depth=_depth + 1) for item in value)
    if isinstance(value, set):
        return [mask_value(item, _depth=_depth + 1) for item in value]
    if isinstance(value, BaseException):
        return f"{type(value).__name__}: {mask_text(str(value))}"
    return value


def format_masked_exception(
    exc_info: tuple[type[BaseException], BaseException, TracebackType | None]
    | tuple[None, None, None],
) -> str:
    """Format an exception traceback and mask every PII/secret occurrence."""
    if exc_info[0] is None or exc_info[1] is None:
        return ""
    formatted = "".join(traceback.format_exception(exc_info[0], exc_info[1], exc_info[2]))
    return mask_text(formatted).rstrip()
