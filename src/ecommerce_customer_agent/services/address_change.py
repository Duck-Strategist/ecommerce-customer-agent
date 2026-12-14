"""Request-scoped local address intake and confirmation preparation service (SPEC §5.3, §8.1)."""

from __future__ import annotations

import json
import re
import unicodedata
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ecommerce_customer_agent.auth.crypto import (
    AddressCipher,
    AddressCipherError,
    compute_hmac_sha256_hex,
    sha256_hex,
    verify_hmac_sha256_hex,
)
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.audit_log import AuditLog
from ecommerce_customer_agent.db.models.confirmation import UserConfirmation
from ecommerce_customer_agent.db.models.order import Order
from ecommerce_customer_agent.db.repositories.confirmations import UserConfirmationRepository
from ecommerce_customer_agent.db.repositories.conversations import ConversationRepository
from ecommerce_customer_agent.db.repositories.orders import OrderRepository
from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.observability.masking import (
    REDACTED_ADDRESS,
    mask_address,
    mask_phone,
    mask_text,
)
from ecommerce_customer_agent.services.thread_lease import (
    LeaseLostError,
    ThreadLease,
    append_fenced_audit_log,
    assert_lease_held_in_tx,
)

logger = get_logger(__name__)

ADDRESS_PLACEHOLDER = "[已本地安全接收收货地址]"
PHONE_PLACEHOLDER = "[已本地安全接收手机号]"
RECIPIENT_PLACEHOLDER = "[已脱敏收件人]"
CONFIRMATION_SUMMARY_MARKER_KIND = "address_change_confirmation_summary"


def build_confirmation_summary_marker(
    *,
    confirmation_id: str,
    action_id: str,
    order_id: str,
    reprompted: bool = False,
) -> dict[str, Any]:
    """Build sanitized tool_summary marker recording that an assistant turn displayed a summary."""
    return {
        "kind": CONFIRMATION_SUMMARY_MARKER_KIND,
        "action_type": "address_change",
        "confirmation_id": confirmation_id,
        "action_id": action_id,
        "order_id": order_id,
        "reprompted": reprompted,
    }


def extract_confirmation_summary_id(tool_summary: Any) -> str | None:
    """Extract confirmation_id iff ``tool_summary`` records an address confirmation summary."""
    if not isinstance(tool_summary, dict):
        return None
    tools = tool_summary.get("tools")
    if isinstance(tools, list):
        for item in reversed(tools):
            if (
                isinstance(item, dict)
                and item.get("kind") == CONFIRMATION_SUMMARY_MARKER_KIND
                and isinstance(item.get("confirmation_id"), str)
                and item["confirmation_id"].strip()
            ):
                return str(item["confirmation_id"]).strip()
    if (
        tool_summary.get("kind") == CONFIRMATION_SUMMARY_MARKER_KIND
        and isinstance(tool_summary.get("confirmation_id"), str)
        and tool_summary["confirmation_id"].strip()
    ):
        return str(tool_summary["confirmation_id"]).strip()
    return None


_MODIFIABLE_ORDER_STATUSES: frozenset[str] = frozenset({"pending", "paid"})
_ENABLED_M2_ACTION_TYPES: frozenset[str] = frozenset({"address_change"})

_MUNICIPALITY_MAP: dict[str, str] = {
    "北京": "北京市",
    "北京市": "北京市",
    "天津": "天津市",
    "天津市": "天津市",
    "上海": "上海市",
    "上海市": "上海市",
    "重庆": "重庆市",
    "重庆市": "重庆市",
}

_PROVINCE_MAP: dict[str, str] = {
    **_MUNICIPALITY_MAP,
    "河北": "河北省",
    "河北省": "河北省",
    "山西": "山西省",
    "山西省": "山西省",
    "辽宁": "辽宁省",
    "辽宁省": "辽宁省",
    "吉林": "吉林省",
    "吉林省": "吉林省",
    "黑龙江": "黑龙江省",
    "黑龙江省": "黑龙江省",
    "江苏": "江苏省",
    "江苏省": "江苏省",
    "浙江": "浙江省",
    "浙江省": "浙江省",
    "安徽": "安徽省",
    "安徽省": "安徽省",
    "福建": "福建省",
    "福建省": "福建省",
    "江西": "江西省",
    "江西省": "江西省",
    "山东": "山东省",
    "山东省": "山东省",
    "河南": "河南省",
    "河南省": "河南省",
    "湖北": "湖北省",
    "湖北省": "湖北省",
    "湖南": "湖南省",
    "湖南省": "湖南省",
    "广东": "广东省",
    "广东省": "广东省",
    "海南": "海南省",
    "海南省": "海南省",
    "四川": "四川省",
    "四川省": "四川省",
    "贵州": "贵州省",
    "贵州省": "贵州省",
    "云南": "云南省",
    "云南省": "云南省",
    "陕西": "陕西省",
    "陕西省": "陕西省",
    "甘肃": "甘肃省",
    "甘肃省": "甘肃省",
    "青海": "青海省",
    "青海省": "青海省",
    "台湾": "台湾省",
    "台湾省": "台湾省",
    "内蒙古": "内蒙古自治区",
    "内蒙古自治区": "内蒙古自治区",
    "广西": "广西壮族自治区",
    "广西壮族自治区": "广西壮族自治区",
    "西藏": "西藏自治区",
    "西藏自治区": "西藏自治区",
    "宁夏": "宁夏回族自治区",
    "宁夏回族自治区": "宁夏回族自治区",
    "新疆": "新疆维吾尔自治区",
    "新疆维吾尔自治区": "新疆维吾尔自治区",
    "香港": "香港特别行政区",
    "香港特别行政区": "香港特别行政区",
    "澳门": "澳门特别行政区",
    "澳门特别行政区": "澳门特别行政区",
}

_MUNICIPALITY_PATTERN = "|".join(sorted(_MUNICIPALITY_MAP.keys(), key=len, reverse=True))
_NON_MUNI_PROVINCES = sorted(
    (k for k in _PROVINCE_MAP if k not in _MUNICIPALITY_MAP),
    key=len,
    reverse=True,
)
_NON_MUNI_PATTERN = "|".join(_NON_MUNI_PROVINCES)

_DETAIL_SEGMENT_PATTERN = (
    r"[\u4e00-\u9fa5A-Za-z0-9\-]+?"
    r"(?:路|街|道|巷|弄|号|栋|幢|座|单元|楼|层|室|院|村|园|大厦|广场|中心)"
    r"[\u4e00-\u9fa5A-Za-z0-9\-]*"
)

# Full address patterns: municipality (e.g. 上海市浦东新区...) or province+city+district+detail
_MUNI_FULL_RE = re.compile(
    rf"(?P<province>{_MUNICIPALITY_PATTERN})\s*"
    rf"(?P<district>[\u4e00-\u9fa5]{{2,8}}?(?:区|县))\s*"
    rf"(?P<detail>{_DETAIL_SEGMENT_PATTERN})"
)
_PROV_FULL_RE = re.compile(
    rf"(?P<province>{_NON_MUNI_PATTERN})\s*"
    rf"(?P<city>[\u4e00-\u9fa5]{{2,8}}?(?:市|自治州|地区|盟))\s*"
    rf"(?P<district>[\u4e00-\u9fa5]{{2,8}}?(?:区|县|旗|市))\s*"
    rf"(?P<detail>{_DETAIL_SEGMENT_PATTERN})"
)

# Partial region-only patterns (missing street/building/room detail)
_MUNI_REGION_ONLY_RE = re.compile(
    rf"(?P<province>{_MUNICIPALITY_PATTERN})\s*"
    rf"(?P<district>[\u4e00-\u9fa5]{{2,8}}?(?:区|县))"
)
_PROV_REGION_ONLY_RE = re.compile(
    rf"(?P<province>{_NON_MUNI_PATTERN})\s*"
    rf"(?P<city>[\u4e00-\u9fa5]{{2,8}}?(?:市|自治州|地区|盟))\s*"
    rf"(?P<district>[\u4e00-\u9fa5]{{2,8}}?(?:区|县|旗|市))"
)

# Street/building detail without administrative region
_DETAIL_ONLY_RE = re.compile(
    r"(?:[\u4e00-\u9fa5A-Za-z0-9\-]{2,20}?"
    r"(?:路|街|道|巷|弄|号院|号楼|号|栋|幢|座|单元|楼|层|室)"
    r"[\u4e00-\u9fa5A-Za-z0-9\-]*)"
)

_PHONE_RE = re.compile(r"(?<!\d)(?:\+?86[\s-]?)?(1[3-9]\d{9})(?!\d)")
_RECIPIENT_LABELED_RE = re.compile(r"(?:收件人|收货人|联系人)\s*[:：]?\s*([\u4e00-\u9fa5]{2,4})")
_DETAIL_TRAILING_SPLIT_RE = re.compile(
    r"(?:或者|或是|还是|收件人|收货人|联系人|电话|手机|联系|，|,|。|；|;|！|!|？|\?)"
)


class AddressChangeError(Exception):
    """Base error for address change confirmation preparation."""


class UnsupportedConfirmationActionError(AddressChangeError):
    """Raised when an unenabled confirmation action_type is requested."""

    def __init__(self, action_type: str) -> None:
        super().__init__(f"Confirmation action_type {action_type!r} is not enabled in M2")
        self.action_type = action_type
        self.code = "unsupported_action_type"


class ConversationNotFoundError(AddressChangeError):
    """Raised when a conversation does not exist or is not owned by the caller."""

    def __init__(self, conversation_id: str) -> None:
        super().__init__(f"Conversation {conversation_id!r} not found for caller")
        self.conversation_id = conversation_id
        self.code = "conversation_not_found"


class ConfirmationIdempotencyConflictError(AddressChangeError):
    """Raised when the same ``(conversation_id, source_client_message_id)`` has new parameters."""

    def __init__(self, conversation_id: str, source_client_message_id: str) -> None:
        super().__init__(
            "Confirmation idempotency conflict for conversation "
            f"{conversation_id!r} and source_client_message_id {source_client_message_id!r}"
        )
        self.conversation_id = conversation_id
        self.source_client_message_id = source_client_message_id
        self.status_code = 409
        self.code = "idempotency_conflict"


def canonicalize_address_text(raw: str) -> str:
    """Normalize an address string deterministically for hashing and equality."""
    normalized = unicodedata.normalize("NFKC", raw).strip()
    normalized = re.sub(r"\s+", "", normalized)
    normalized = re.sub(r"[，,。；;、]+$", "", normalized)
    # Uppercase ASCII letters (e.g. 'a座' -> 'A座') while keeping CJK & digits intact
    return "".join(ch.upper() if ("a" <= ch <= "z") else ch for ch in normalized)


def _mask_recipient_name(name: str) -> str:
    cleaned = name.strip()
    if not cleaned:
        return RECIPIENT_PLACEHOLDER
    return f"{cleaned[0]}{'*' * max(1, len(cleaned) - 1)}"


def format_utc_timestamp(dt: datetime) -> str:
    """Format a timezone-aware datetime as canonical UTC ISO-8601 with microseconds."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat(timespec="microseconds")


class NormalizedAddress(BaseModel):
    """Canonical in-request representation of a parsed shipping address.

    NEVER serialize this model into LLM prompts, graph state, checkpoints,
    messages, logs, or SSE payloads.
    """

    province: str
    city: str
    district: str
    detail: str
    recipient_name: str | None = None
    recipient_phone: str | None = None

    def canonical_full_address(self) -> str:
        """Build canonical full address string without duplicating municipality names."""
        if self.province == self.city:
            base = f"{self.province}{self.district}{self.detail}"
        else:
            base = f"{self.province}{self.city}{self.district}{self.detail}"
        return canonicalize_address_text(base)

    def canonical_params(self) -> dict[str, str | None]:
        """Return deterministic canonical parameter dictionary for hashing & HMAC."""
        return {
            "province": canonicalize_address_text(self.province),
            "city": canonicalize_address_text(self.city),
            "district": canonicalize_address_text(self.district),
            "detail": canonicalize_address_text(self.detail),
            "recipient_name": (
                canonicalize_address_text(self.recipient_name) if self.recipient_name else None
            ),
            "recipient_phone": (
                re.sub(r"\D", "", unicodedata.normalize("NFKC", self.recipient_phone))
                if self.recipient_phone
                else None
            ),
        }

    def masked_summary(self) -> str:
        """Return a safe masked summary exposing only administrative prefix and masked contact."""
        if self.province == self.city:
            prefix = f"{self.province}{self.district}***"
        else:
            prefix = f"{self.province}{self.city}{self.district}***"
        extras: list[str] = []
        if self.recipient_name:
            extras.append(f"收件人：{_mask_recipient_name(self.recipient_name)}")
        if self.recipient_phone:
            extras.append(f"电话：{mask_phone(self.recipient_phone)}")
        if extras:
            return f"{prefix}（{'，'.join(extras)}）"
        return prefix


class AddressIntakeResult(BaseModel):
    """Outcome of request-scoped local address intake.

    ``safe_outbound_text`` is safe for persistence and LLM/graph input.
    ``normalized_address`` stays strictly in-request in memory.
    """

    status: Literal["parsed", "incomplete", "ambiguous", "no_address"]
    safe_outbound_text: str
    request_digest: str | None = None
    normalized_address: NormalizedAddress | None = None
    masked_address_summary: str | None = None
    missing_fields: list[str] = Field(default_factory=list)
    clarification_message: str | None = None


def compute_canonical_params_digest(new_address_params: dict[str, str | None]) -> str:
    """Compute SHA-256 hex digest of canonical normalized address parameters."""
    canonical_json = json.dumps(
        new_address_params,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return sha256_hex(canonical_json)


def serialize_restricted_address_payload(address: NormalizedAddress) -> str:
    """Serialize restricted address data for Fernet encryption inside ``action_payload``."""
    payload = {
        "canonical_address": address.canonical_full_address(),
        "params": address.canonical_params(),
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def decrypt_confirmation_address_payload(
    cipher: AddressCipher,
    action_payload: dict[str, Any],
) -> NormalizedAddress:
    """Decrypt restricted address ciphertext stored in ``user_confirmations.action_payload``."""
    ciphertext = action_payload.get("new_address_ciphertext")
    if not isinstance(ciphertext, str) or not ciphertext:
        raise AddressCipherError("Confirmation action_payload is missing new_address_ciphertext")
    plaintext = cipher.decrypt(ciphertext)
    try:
        parsed = json.loads(plaintext)
        params = parsed["params"]
        return NormalizedAddress(
            province=str(params["province"]),
            city=str(params["city"]),
            district=str(params["district"]),
            detail=str(params["detail"]),
            recipient_name=params.get("recipient_name"),
            recipient_phone=params.get("recipient_phone"),
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise AddressCipherError("Decrypted confirmation address payload is malformed") from exc


def build_confirmation_snapshot(
    *,
    user_id: str,
    conversation_id: str,
    action_id: str,
    action_type: str,
    order_id: str,
    original_address_digest: str,
    new_address_params: dict[str, str | None],
    policy_version: str,
    expires_at: datetime,
) -> dict[str, Any]:
    """Build the canonical confirmation snapshot bound by HMAC-SHA256 (SPEC §5.3).

    Uses canonical normalized ``new_address_params`` rather than random Fernet
    ciphertext so verification and equality are deterministic.
    """
    return {
        "action_id": action_id,
        "action_type": action_type,
        "conversation_id": conversation_id,
        "expires_at": format_utc_timestamp(expires_at),
        "new_address_params": new_address_params,
        "order_id": order_id,
        "original_address_digest": original_address_digest,
        "policy_version": policy_version,
        "user_id": user_id,
    }


def compute_confirmation_snapshot_hmac(
    snapshot: dict[str, Any],
    *,
    hmac_secret: str | bytes,
) -> str:
    """Compute HMAC-SHA256 hex digest over sorted-key canonical JSON of ``snapshot``."""
    canonical_bytes = json.dumps(
        snapshot,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return compute_hmac_sha256_hex(hmac_secret, canonical_bytes)


def verify_confirmation_snapshot_hmac(
    snapshot: dict[str, Any],
    expected_hash: str,
    *,
    hmac_secret: str | bytes,
) -> bool:
    """Verify ``expected_hash`` against canonical ``snapshot`` in constant time."""
    canonical_bytes = json.dumps(
        snapshot,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return verify_hmac_sha256_hex(hmac_secret, canonical_bytes, expected_hash)


def verify_stored_confirmation_hmac(
    confirmation: UserConfirmation,
    *,
    cipher: AddressCipher,
    hmac_secret: str | bytes,
) -> bool:
    """Decrypt a stored confirmation's address ciphertext and verify its ``payload_hash``."""
    try:
        decrypted_address = decrypt_confirmation_address_payload(
            cipher,
            confirmation.action_payload,
        )
    except AddressCipherError:
        return False

    order_id = confirmation.action_payload.get("order_id")
    original_digest = confirmation.action_payload.get("original_address_digest")
    policy_version = confirmation.action_payload.get("policy_version")
    if (
        not isinstance(order_id, str)
        or not isinstance(original_digest, str)
        or not isinstance(policy_version, str)
    ):
        return False

    snapshot = build_confirmation_snapshot(
        user_id=confirmation.user_id,
        conversation_id=confirmation.conversation_id,
        action_id=confirmation.action_id,
        action_type=confirmation.action_type,
        order_id=order_id,
        original_address_digest=original_digest,
        new_address_params=decrypted_address.canonical_params(),
        policy_version=policy_version,
        expires_at=confirmation.expires_at,
    )
    return verify_confirmation_snapshot_hmac(
        snapshot,
        confirmation.payload_hash,
        hmac_secret=hmac_secret,
    )


def _trim_detail_segment(raw_detail: str) -> str:
    split_match = _DETAIL_TRAILING_SPLIT_RE.search(raw_detail)
    segment = raw_detail[: split_match.start()] if split_match else raw_detail
    return segment.strip()


def _replace_spans(text: str, spans: list[tuple[int, int, str]]) -> str:
    if not spans:
        return text
    ordered = sorted(spans, key=lambda item: (item[0], -(item[1] - item[0])))
    merged: list[tuple[int, int, str]] = []
    last_end = -1
    for start, end, replacement in ordered:
        if start < last_end:
            continue
        merged.append((start, end, replacement))
        last_end = end

    parts: list[str] = []
    cursor = 0
    for start, end, replacement in merged:
        parts.append(text[cursor:start])
        parts.append(replacement)
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


class LocalAddressIntakeService:
    """In-request local address parser and scrubber (SPEC §5.3, §8.1).

    Extracts structured shipping address fields locally from raw user text,
    computes an optional raw-text HMAC request digest, and produces
    ``safe_outbound_text`` with all raw address/phone/recipient PII removed
    before any message is persisted or sent to an LLM/graph.
    """

    def __init__(self, *, hmac_secret: str | bytes | None = None) -> None:
        self._hmac_secret = hmac_secret

    @classmethod
    def from_settings(cls, settings: Settings) -> LocalAddressIntakeService:
        return cls(hmac_secret=settings.hmac_signing_secret.get_secret_value())

    def parse_user_message(self, raw_message: str) -> AddressIntakeResult:
        """Parse raw customer message locally and strip restricted address PII."""
        request_digest = (
            compute_hmac_sha256_hex(self._hmac_secret, raw_message.encode("utf-8"))
            if self._hmac_secret is not None
            else None
        )
        normalized_text = unicodedata.normalize("NFKC", raw_message)

        # 1. Extract phone numbers & recipient name (if present)
        phones = [m.group(1) for m in _PHONE_RE.finditer(normalized_text)]
        recipient_match = _RECIPIENT_LABELED_RE.search(normalized_text)
        recipient_name = recipient_match.group(1).strip() if recipient_match else None

        # 2. Find all full address candidates (province/municipality + district + detail)
        candidates: list[tuple[int, int, NormalizedAddress]] = []
        occupied_spans: list[tuple[int, int]] = []

        for match in _PROV_FULL_RE.finditer(normalized_text):
            raw_detail = _trim_detail_segment(match.group("detail"))
            if not raw_detail:
                continue
            end_pos = match.start("detail") + len(raw_detail)
            province = _PROVINCE_MAP[match.group("province")]
            city = canonicalize_address_text(match.group("city"))
            district = canonicalize_address_text(match.group("district"))
            detail = canonicalize_address_text(raw_detail)
            addr = NormalizedAddress(
                province=province,
                city=city,
                district=district,
                detail=detail,
                recipient_name=recipient_name,
                recipient_phone=phones[0] if len(phones) == 1 else None,
            )
            candidates.append((match.start(), end_pos, addr))
            occupied_spans.append((match.start(), end_pos))

        for match in _MUNI_FULL_RE.finditer(normalized_text):
            if any(start <= match.start() < end for start, end in occupied_spans):
                continue
            raw_detail = _trim_detail_segment(match.group("detail"))
            if not raw_detail:
                continue
            end_pos = match.start("detail") + len(raw_detail)
            muni = _MUNICIPALITY_MAP[match.group("province")]
            district = canonicalize_address_text(match.group("district"))
            detail = canonicalize_address_text(raw_detail)
            addr = NormalizedAddress(
                province=muni,
                city=muni,
                district=district,
                detail=detail,
                recipient_name=recipient_name,
                recipient_phone=phones[0] if len(phones) == 1 else None,
            )
            candidates.append((match.start(), end_pos, addr))
            occupied_spans.append((match.start(), end_pos))

        # Helper to build scrubbed outbound text
        def _build_safe_text(extra_spans: list[tuple[int, int, str]]) -> str:
            spans = list(extra_spans)
            for m in _PHONE_RE.finditer(normalized_text):
                spans.append((m.start(), m.end(), PHONE_PLACEHOLDER))
            for m in _RECIPIENT_LABELED_RE.finditer(normalized_text):
                spans.append((m.start(1), m.end(1), RECIPIENT_PLACEHOLDER))
            scrubbed = _replace_spans(normalized_text, spans)
            return mask_text(scrubbed)

        # 3. Multiple distinct addresses or multiple distinct phones -> ambiguous
        unique_canonical = {c[2].canonical_full_address() for c in candidates}
        if len(unique_canonical) > 1 or len(set(phones)) > 1:
            addr_spans = [(s, e, ADDRESS_PLACEHOLDER) for s, e, _ in candidates]
            return AddressIntakeResult(
                status="ambiguous",
                safe_outbound_text=_build_safe_text(addr_spans),
                request_digest=request_digest,
                normalized_address=None,
                masked_address_summary=None,
                missing_fields=[],
                clarification_message=(
                    "检测到多条候选收货地址或联系方式，为避免修改错误，"
                    "请仅提供一条明确的完整收货地址（含省市区及详细街道门牌）。"
                ),
            )

        # 4. Single unambiguous full address parsed
        if len(candidates) >= 1:
            addr_spans = [(s, e, ADDRESS_PLACEHOLDER) for s, e, _ in candidates]
            parsed_addr = candidates[0][2]
            return AddressIntakeResult(
                status="parsed",
                safe_outbound_text=_build_safe_text(addr_spans),
                request_digest=request_digest,
                normalized_address=parsed_addr,
                masked_address_summary=parsed_addr.masked_summary(),
                missing_fields=[],
                clarification_message=None,
            )

        # 5. Incomplete address detection: region-only (missing street detail)
        region_spans: list[tuple[int, int, str]] = []
        for pattern in (_PROV_REGION_ONLY_RE, _MUNI_REGION_ONLY_RE):
            for m in pattern.finditer(normalized_text):
                region_spans.append((m.start(), m.end(), ADDRESS_PLACEHOLDER))
        if region_spans:
            return AddressIntakeResult(
                status="incomplete",
                safe_outbound_text=_build_safe_text(region_spans),
                request_digest=request_digest,
                normalized_address=None,
                masked_address_summary=None,
                missing_fields=["detail"],
                clarification_message=(
                    "您提供的收货地址缺少详细街道、楼栋或门牌号信息，"
                    "请补充完整地址（省市区 + 详细街道门牌）后再为您准备确认。"
                ),
            )

        # 6. Incomplete address detection: street detail only (missing province/city/district)
        detail_spans = [
            (m.start(), m.end(), ADDRESS_PLACEHOLDER)
            for m in _DETAIL_ONLY_RE.finditer(normalized_text)
        ]
        if detail_spans:
            return AddressIntakeResult(
                status="incomplete",
                safe_outbound_text=_build_safe_text(detail_spans),
                request_digest=request_digest,
                normalized_address=None,
                masked_address_summary=None,
                missing_fields=["province", "city", "district"],
                clarification_message=(
                    "您提供的收货地址缺少省、市、区/县信息，"
                    "请提供包含省市区及详细街道门牌的完整地址后再为您准备确认。"
                ),
            )

        # 7. No address detected
        return AddressIntakeResult(
            status="no_address",
            safe_outbound_text=_build_safe_text([]),
            request_digest=request_digest,
            normalized_address=None,
            masked_address_summary=None,
            missing_fields=["province", "city", "district", "detail"],
            clarification_message=(
                "未识别到新的收货地址，请提供包含省、市、区/县及详细街道门牌的完整新地址。"
            ),
        )


class AddressChangePreparationDTO(BaseModel):
    """Sanitized result of preparing an address-change confirmation.

    Contains ONLY confirmation/action identifiers, expiration, and masked
    summaries — NEVER raw address plaintext or Fernet ciphertext.
    """

    ok: bool
    error_code: str | None = None
    summary: str
    confirmation_id: str | None = None
    action_id: str | None = None
    action_type: str = "address_change"
    order_id: str | None = None
    status: str | None = None
    expires_at: datetime | None = None
    original_address_masked: str | None = None
    new_address_masked: str | None = None
    replayed: bool = False
    invalidated_confirmation_ids: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)


class AddressChangePreparationService:
    """Prepare owner-scoped, lease-fenced, HMAC-bound address change confirmations."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        cipher: AddressCipher,
        *,
        hmac_secret: str | bytes,
        confirmation_ttl_seconds: int = 600,
        policy_version: str = "2026.12.v1",
    ) -> None:
        if confirmation_ttl_seconds <= 0:
            raise ValueError("confirmation_ttl_seconds must be positive")
        self._session_factory = session_factory
        self._cipher = cipher
        self._hmac_secret = hmac_secret
        self._confirmation_ttl_seconds = confirmation_ttl_seconds
        self._policy_version = policy_version

    @classmethod
    def from_settings(
        cls,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
    ) -> AddressChangePreparationService:
        """Build preparation service from application settings."""
        return cls(
            session_factory=session_factory,
            cipher=AddressCipher.from_settings(settings),
            hmac_secret=settings.hmac_signing_secret.get_secret_value(),
            confirmation_ttl_seconds=settings.confirmation_ttl_seconds,
            policy_version=settings.address_change_policy_version,
        )

    def decrypt_pending_address(self, confirmation: UserConfirmation) -> NormalizedAddress:
        """Decrypt restricted address stored inside a confirmation record."""
        return decrypt_confirmation_address_payload(self._cipher, confirmation.action_payload)

    def verify_confirmation_hmac(self, confirmation: UserConfirmation) -> bool:
        """Verify stored confirmation's canonical HMAC-SHA256 snapshot."""
        return verify_stored_confirmation_hmac(
            confirmation,
            cipher=self._cipher,
            hmac_secret=self._hmac_secret,
        )

    async def prepare_confirmation(
        self,
        *,
        principal: Principal,
        conversation_id: str,
        source_client_message_id: str,
        lease: ThreadLease,
        order_id: str,
        intake: AddressIntakeResult,
        trace_id: str,
        action_type: str = "address_change",
    ) -> AddressChangePreparationDTO:
        """Validate ownership, order eligibility, and lease; write pending confirmation.

        Never modifies ``orders.shipping_address`` during preparation.
        """
        if principal.role != "customer":
            raise PermissionError(
                "Only customer principals may prepare address change confirmations"
            )
        if action_type not in _ENABLED_M2_ACTION_TYPES:
            raise UnsupportedConfirmationActionError(action_type)

        normalized_order_id = order_id.strip()
        if not normalized_order_id:
            return AddressChangePreparationDTO(
                ok=False,
                error_code="invalid_order_id",
                summary="请提供明确的订单号后再准备修改收货地址。",
            )
        normalized_source_msg_id = source_client_message_id.strip()
        if not normalized_source_msg_id:
            return AddressChangePreparationDTO(
                ok=False,
                error_code="invalid_source_message_id",
                summary="当前轮次缺少有效的消息标识，无法准备确认记录。",
            )

        async with self._session_factory() as session:
            conv_repo = ConversationRepository(session)
            conversation = await conv_repo.get_by_id_for_user(
                user_id=principal.user_id,
                conversation_id=conversation_id,
            )
            if conversation is None:
                raise ConversationNotFoundError(conversation_id)
            resolved_conversation_id = conversation.conversation_id
            if lease.thread_id != conversation.thread_id:
                raise LeaseLostError(lease.thread_id, "thread_mismatch")

            # Fencing check inside the short write transaction using PG clock_timestamp()
            await assert_lease_held_in_tx(session, lease)

            confirm_repo = UserConfirmationRepository(session)
            existing = await confirm_repo.get_by_source_turn(
                conversation_id=resolved_conversation_id,
                source_client_message_id=normalized_source_msg_id,
                for_update=True,
            )
            if existing is not None:
                if intake.status != "parsed" or intake.normalized_address is None:
                    await session.rollback()
                    raise ConfirmationIdempotencyConflictError(
                        resolved_conversation_id,
                        normalized_source_msg_id,
                    )
                retry_digest = compute_canonical_params_digest(
                    intake.normalized_address.canonical_params()
                )
                same_request = (
                    existing.user_id == principal.user_id
                    and existing.action_type == action_type
                    and existing.action_payload.get("order_id") == normalized_order_id
                    and existing.action_payload.get("new_address_digest") == retry_digest
                )
                if not same_request:
                    await session.rollback()
                    raise ConfirmationIdempotencyConflictError(
                        resolved_conversation_id,
                        normalized_source_msg_id,
                    )
                orig_masked = str(
                    existing.action_payload.get("original_address_masked", REDACTED_ADDRESS)
                )
                new_masked = str(
                    existing.action_payload.get("new_address_masked", REDACTED_ADDRESS)
                )
                existing_dto = AddressChangePreparationDTO(
                    ok=True,
                    error_code=None,
                    summary=mask_text(
                        f"已为您准备好订单 {normalized_order_id} 的收货地址修改确认"
                        f"（确认编号：{existing.confirmation_id}），"
                        f"原地址：{orig_masked}，"
                        f"拟修改为：{new_masked}。"
                        "请核对后明确回复“确认”或“取消”。"
                    ),
                    confirmation_id=existing.confirmation_id,
                    action_id=existing.action_id,
                    action_type=existing.action_type,
                    order_id=normalized_order_id,
                    status=existing.status,
                    expires_at=existing.expires_at,
                    original_address_masked=orig_masked,
                    new_address_masked=new_masked,
                    replayed=True,
                    invalidated_confirmation_ids=[],
                )
                await session.rollback()
                return existing_dto

            if intake.status != "parsed" or intake.normalized_address is None:
                await session.rollback()
                error_code_map = {
                    "incomplete": "address_incomplete",
                    "ambiguous": "address_ambiguous",
                    "no_address": "address_missing",
                }
                return AddressChangePreparationDTO(
                    ok=False,
                    error_code=error_code_map.get(intake.status, "address_invalid"),
                    summary=mask_text(
                        intake.clarification_message
                        or "请提供完整且唯一的收货地址（含省市区及详细街道门牌）。"
                    ),
                    order_id=normalized_order_id,
                    missing_fields=list(intake.missing_fields),
                )

            normalized_address = intake.normalized_address
            new_address_params = normalized_address.canonical_params()
            new_address_digest = compute_canonical_params_digest(new_address_params)
            new_address_masked = normalized_address.masked_summary()

            # Re-read latest order from PostgreSQL (never trust stale snapshots)
            order_repo = OrderRepository(session)
            order = await order_repo.get_by_id_for_user(
                user_id=principal.user_id,
                order_id=normalized_order_id,
                include_shipment=False,
            )
            if order is None:
                await session.rollback()
                return AddressChangePreparationDTO(
                    ok=False,
                    error_code="order_not_found",
                    summary="未查询到对应的本人订单，请核对订单号是否正确。",
                )

            found_order_id = order.order_id
            found_order_status = order.status
            if found_order_status == "shipped":
                await session.rollback()
                return AddressChangePreparationDTO(
                    ok=False,
                    error_code="order_already_shipped",
                    order_id=found_order_id,
                    summary=(
                        f"订单 {found_order_id} 已发货，无法直接修改收货地址，"
                        "请联系承运商尝试拦截或转寄。"
                    ),
                )

            if found_order_status not in _MODIFIABLE_ORDER_STATUSES:
                await session.rollback()
                return AddressChangePreparationDTO(
                    ok=False,
                    error_code="order_status_not_modifiable",
                    order_id=found_order_id,
                    summary=(
                        f"订单 {found_order_id} 当前状态为 {found_order_status}，"
                        "不支持修改收货地址。"
                    ),
                )

            # Decrypt authoritative original shipping address to compute digest & masked preview
            original_plaintext = self._cipher.decrypt(order.shipping_address)
            original_address_digest = sha256_hex(canonicalize_address_text(original_plaintext))
            original_address_masked = mask_address(original_plaintext)

            # New turn: invalidate prior pending confirmations for this order & conversation
            invalidated_ids = await confirm_repo.invalidate_pending_for_order(
                user_id=principal.user_id,
                conversation_id=conversation.conversation_id,
                order_id=order.order_id,
                action_type=action_type,
            )

            created_at, expires_at = await confirm_repo.compute_db_window(
                ttl_seconds=self._confirmation_ttl_seconds
            )
            confirmation_id = f"CNF-{uuid.uuid4().hex[:16]}"
            action_id = f"ACT-{uuid.uuid4().hex[:16]}"

            new_address_ciphertext = self._cipher.encrypt(
                serialize_restricted_address_payload(normalized_address)
            )
            snapshot = build_confirmation_snapshot(
                user_id=principal.user_id,
                conversation_id=conversation.conversation_id,
                action_id=action_id,
                action_type=action_type,
                order_id=order.order_id,
                original_address_digest=original_address_digest,
                new_address_params=new_address_params,
                policy_version=self._policy_version,
                expires_at=expires_at,
            )
            payload_hash = compute_confirmation_snapshot_hmac(
                snapshot,
                hmac_secret=self._hmac_secret,
            )
            action_payload: dict[str, Any] = {
                "order_id": order.order_id,
                "policy_version": self._policy_version,
                "original_address_digest": original_address_digest,
                "original_address_masked": original_address_masked,
                "new_address_ciphertext": new_address_ciphertext,
                "new_address_digest": new_address_digest,
                "new_address_masked": new_address_masked,
            }

            row = await confirm_repo.create_pending(
                confirmation_id=confirmation_id,
                conversation_id=conversation.conversation_id,
                user_id=principal.user_id,
                action_id=action_id,
                action_type=action_type,
                source_client_message_id=normalized_source_msg_id,
                action_payload=action_payload,
                payload_hash=payload_hash,
                expires_at=expires_at,
                created_at=created_at,
            )

            await append_fenced_audit_log(
                session,
                lease,
                actor_type="user",
                actor_id=principal.user_id,
                action="address_change_confirmation_prepared",
                resource_type="user_confirmation",
                resource_id=row.confirmation_id,
                trace_id=trace_id,
                detail={
                    "confirmation_id": row.confirmation_id,
                    "action_id": row.action_id,
                    "action_type": row.action_type,
                    "order_id": order.order_id,
                    "policy_version": self._policy_version,
                    "original_address_masked": original_address_masked,
                    "new_address_masked": new_address_masked,
                    "invalidated_confirmation_ids": invalidated_ids,
                    "expires_at": format_utc_timestamp(row.expires_at),
                },
            )
            await session.commit()

        logger.info(
            "address_change_confirmation_prepared",
            actor_id=principal.user_id,
            conversation_id=conversation_id,
            order_id=order.order_id,
            confirmation_id=row.confirmation_id,
            action_id=row.action_id,
            invalidated_count=len(invalidated_ids),
        )

        return AddressChangePreparationDTO(
            ok=True,
            error_code=None,
            summary=mask_text(
                f"已为您准备好订单 {order.order_id} 的收货地址修改确认"
                f"（确认编号：{row.confirmation_id}），"
                f"原地址：{original_address_masked}，"
                f"拟修改为：{new_address_masked}。"
                "请核对后明确回复“确认”或“取消”。"
            ),
            confirmation_id=row.confirmation_id,
            action_id=row.action_id,
            action_type=row.action_type,
            order_id=order.order_id,
            status=row.status,
            expires_at=row.expires_at,
            original_address_masked=original_address_masked,
            new_address_masked=new_address_masked,
            replayed=False,
            invalidated_confirmation_ids=invalidated_ids,
        )


class AddressChangeExecutionDTO(BaseModel):
    """Sanitized result of executing, replaying, or declining a confirmed address change.

    Contains ONLY identifiers, status, timestamps, and masked address summaries —
    NEVER raw address plaintext or Fernet ciphertext.
    """

    ok: bool
    error_code: str | None = None
    summary: str
    confirmation_id: str | None = None
    action_id: str | None = None
    action_type: str = "address_change"
    order_id: str | None = None
    confirmation_status: str | None = None
    consumed_client_message_id: str | None = None
    original_address_masked: str | None = None
    new_address_masked: str | None = None
    confirmed_at: datetime | None = None
    replayed: bool = False
    requires_reconfirmation: bool = False
    audit_id: str | None = None


def _build_replayed_execution_dto(
    confirmation: UserConfirmation,
    audit_entry: AuditLog | None,
) -> AddressChangeExecutionDTO:
    """Reconstruct exact masked result of a committed execution from confirmation + audit.

    NEVER reads or reconstructs from ``orders.shipping_address``, because a
    later address change may have mutated the order's current shipping address.
    """
    audit_detail = audit_entry.detail if audit_entry is not None else {}
    order_id = str(
        audit_detail.get("order_id") or confirmation.action_payload.get("order_id") or ""
    )
    original_masked = str(
        audit_detail.get("original_address_masked")
        or confirmation.action_payload.get("original_address_masked")
        or REDACTED_ADDRESS
    )
    new_masked = str(
        audit_detail.get("new_address_masked")
        or confirmation.action_payload.get("new_address_masked")
        or REDACTED_ADDRESS
    )
    return AddressChangeExecutionDTO(
        ok=True,
        error_code=None,
        summary=mask_text(
            f"订单 {order_id} 的收货地址已修改完成（确认编号：{confirmation.confirmation_id}），"
            f"原地址：{original_masked}，已修改为：{new_masked}。"
        ),
        confirmation_id=confirmation.confirmation_id,
        action_id=confirmation.action_id,
        action_type=confirmation.action_type,
        order_id=order_id or None,
        confirmation_status=confirmation.status,
        consumed_client_message_id=confirmation.consumed_client_message_id,
        original_address_masked=original_masked,
        new_address_masked=new_masked,
        confirmed_at=confirmation.confirmed_at,
        replayed=True,
        requires_reconfirmation=False,
        audit_id=audit_entry.audit_id if audit_entry is not None else None,
    )


class PendingAddressConfirmationSummary(BaseModel):
    """Sanitized read-only snapshot of a pending address-change confirmation."""

    confirmation_id: str
    action_id: str
    order_id: str
    status: str
    expires_at: datetime
    is_expired: bool
    original_address_masked: str
    new_address_masked: str


class AddressChangeExecutionService:
    """Execute, decline, and replay confirmed address changes in short PG transactions.

    Enforces strict lock order inside the write transaction:
    ``thread_execution_leases`` -> ``orders`` -> ``user_confirmations``.
    """

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        cipher: AddressCipher,
        *,
        hmac_secret: str | bytes,
    ) -> None:
        self._session_factory = session_factory
        self._cipher = cipher
        self._hmac_secret = hmac_secret

    @classmethod
    def from_settings(
        cls,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
    ) -> AddressChangeExecutionService:
        """Build execution service from application settings."""
        return cls(
            session_factory=session_factory,
            cipher=AddressCipher.from_settings(settings),
            hmac_secret=settings.hmac_signing_secret.get_secret_value(),
        )

    async def list_pending_confirmations(
        self,
        *,
        principal: Principal,
        conversation_id: str,
        action_type: str = "address_change",
    ) -> list[PendingAddressConfirmationSummary]:
        """List sanitized pending confirmations for ``(principal, conversation_id)``."""
        if principal.role != "customer":
            raise PermissionError("Only customer principals may list pending confirmations")

        async with self._session_factory() as session:
            conv_repo = ConversationRepository(session)
            conversation = await conv_repo.get_by_id_for_user(
                user_id=principal.user_id,
                conversation_id=conversation_id,
            )
            if conversation is None:
                return []

            confirm_repo = UserConfirmationRepository(session)
            rows = await confirm_repo.list_pending_for_conversation(
                user_id=principal.user_id,
                conversation_id=conversation.conversation_id,
                action_type=action_type,
                for_update=False,
            )
            summaries: list[PendingAddressConfirmationSummary] = []
            for row in rows:
                is_expired = await confirm_repo.is_expired_now(
                    confirmation_id=row.confirmation_id,
                    user_id=principal.user_id,
                    conversation_id=conversation.conversation_id,
                )
                summaries.append(
                    PendingAddressConfirmationSummary(
                        confirmation_id=row.confirmation_id,
                        action_id=row.action_id,
                        order_id=str(row.action_payload.get("order_id") or ""),
                        status=row.status,
                        expires_at=row.expires_at,
                        is_expired=is_expired,
                        original_address_masked=str(
                            row.action_payload.get("original_address_masked") or REDACTED_ADDRESS
                        ),
                        new_address_masked=str(
                            row.action_payload.get("new_address_masked") or REDACTED_ADDRESS
                        ),
                    )
                )
            return summaries

    async def recover_committed_address_change(
        self,
        *,
        principal: Principal,
        conversation_id: str,
        action_id: str,
        consumed_client_message_id: str,
    ) -> AddressChangeExecutionDTO | None:
        """Recover a previously committed address-change result for the original consuming turn.

        Read-only: locates the committed ``user_confirmations`` row and its
        corresponding ``address_change_executed`` audit log entry, reconstructing
        the exact masked result of THAT execution without reading ``orders.shipping_address``
        or writing any new rows. Returns ``None`` if no matching committed execution exists.
        """
        if principal.role != "customer":
            raise PermissionError(
                "Only customer principals may recover committed address change results"
            )
        normalized_action_id = action_id.strip()
        normalized_consumed_msg_id = consumed_client_message_id.strip()
        if not normalized_action_id or not normalized_consumed_msg_id:
            return None

        async with self._session_factory() as session:
            conv_repo = ConversationRepository(session)
            conversation = await conv_repo.get_by_id_for_user(
                user_id=principal.user_id,
                conversation_id=conversation_id,
            )
            if conversation is None:
                raise ConversationNotFoundError(conversation_id)

            confirm_repo = UserConfirmationRepository(session)
            confirmation = await confirm_repo.get_by_action_id_for_conversation(
                user_id=principal.user_id,
                conversation_id=conversation.conversation_id,
                action_id=normalized_action_id,
                for_update=False,
            )
            if (
                confirmation is None
                or confirmation.action_type != "address_change"
                or confirmation.status != "confirmed"
                or confirmation.consumed_client_message_id != normalized_consumed_msg_id
            ):
                return None

            order_id = str(confirmation.action_payload.get("order_id") or "")
            audit_entry = (
                await confirm_repo.find_executed_address_change_audit(
                    user_id=principal.user_id,
                    order_id=order_id,
                    confirmation_id=confirmation.confirmation_id,
                    action_id=confirmation.action_id,
                    consumed_client_message_id=normalized_consumed_msg_id,
                )
                if order_id
                else None
            )
            return _build_replayed_execution_dto(confirmation, audit_entry)

    async def execute_address_change(
        self,
        *,
        principal: Principal,
        conversation_id: str,
        consumed_client_message_id: str,
        lease: ThreadLease,
        trace_id: str,
        confirmation_id: str | None = None,
        action_id: str | None = None,
        expected_new_address_digest: str | None = None,
    ) -> AddressChangeExecutionDTO:
        """Apply a server-verified confirmed address change exactly once (SPEC §5.3).

        Performs a lock-free metadata lookup first so that the short write
        transaction acquires locks in strict deterministic order:
        ``thread_execution_leases`` -> ``orders`` -> ``user_confirmations``.
        """
        if principal.role != "customer":
            raise PermissionError("Only customer principals may execute address changes")

        normalized_consumed_msg_id = consumed_client_message_id.strip()
        if not normalized_consumed_msg_id:
            return AddressChangeExecutionDTO(
                ok=False,
                error_code="invalid_consumed_message_id",
                summary="当前轮次缺少有效的消息标识，无法执行收货地址修改。",
            )

        normalized_confirmation_id = confirmation_id.strip() if confirmation_id else None
        normalized_action_id = action_id.strip() if action_id else None
        if not normalized_confirmation_id and not normalized_action_id:
            return AddressChangeExecutionDTO(
                ok=False,
                error_code="invalid_confirmation_id",
                summary="缺少明确的确认标识，无法执行收货地址修改。",
            )

        # Phase 1: lock-free metadata lookup to determine deterministic lock targets
        async with self._session_factory() as read_session:
            conv_repo = ConversationRepository(read_session)
            conversation = await conv_repo.get_by_id_for_user(
                user_id=principal.user_id,
                conversation_id=conversation_id,
            )
            if conversation is None:
                raise ConversationNotFoundError(conversation_id)
            resolved_conversation_id = conversation.conversation_id
            if lease.thread_id != conversation.thread_id:
                raise LeaseLostError(lease.thread_id, "thread_mismatch")

            read_confirm_repo = UserConfirmationRepository(read_session)
            meta: UserConfirmation | None
            if normalized_confirmation_id is not None:
                meta = await read_confirm_repo.get_by_id_for_user(
                    user_id=principal.user_id,
                    conversation_id=resolved_conversation_id,
                    confirmation_id=normalized_confirmation_id,
                    for_update=False,
                )
                if (
                    meta is not None
                    and normalized_action_id is not None
                    and meta.action_id != normalized_action_id
                ):
                    meta = None
            else:
                assert normalized_action_id is not None
                meta = await read_confirm_repo.get_by_action_id_for_conversation(
                    user_id=principal.user_id,
                    conversation_id=resolved_conversation_id,
                    action_id=normalized_action_id,
                    for_update=False,
                )

            target_confirmation_id = meta.confirmation_id if meta is not None else None
            target_order_id_raw = meta.action_payload.get("order_id") if meta is not None else None
            target_order_id = (
                target_order_id_raw
                if isinstance(target_order_id_raw, str) and target_order_id_raw.strip()
                else None
            )

        # Phase 2: short write transaction with strict lock order:
        # 1. thread_execution_leases -> 2. orders -> 3. user_confirmations
        async with self._session_factory() as session:
            try:
                await assert_lease_held_in_tx(session, lease)

                if target_confirmation_id is None:
                    await session.rollback()
                    return AddressChangeExecutionDTO(
                        ok=False,
                        error_code="confirmation_not_found",
                        summary="未找到对应的本人待确认记录，无法执行收货地址修改。",
                    )

                order_repo = OrderRepository(session)
                order: Order | None = None
                if target_order_id is not None:
                    order = await order_repo.get_by_id_for_user_for_update(
                        user_id=principal.user_id,
                        order_id=target_order_id,
                    )

                confirm_repo = UserConfirmationRepository(session)
                confirmation = await confirm_repo.get_by_id_for_user(
                    user_id=principal.user_id,
                    conversation_id=resolved_conversation_id,
                    confirmation_id=target_confirmation_id,
                    for_update=True,
                )
                if confirmation is None or (
                    normalized_action_id is not None
                    and confirmation.action_id != normalized_action_id
                ):
                    await session.rollback()
                    return AddressChangeExecutionDTO(
                        ok=False,
                        error_code="confirmation_not_found",
                        summary="未找到对应的本人待确认记录，无法执行收货地址修改。",
                    )

                conf_id = confirmation.confirmation_id
                conf_action_id = confirmation.action_id
                conf_action_type = confirmation.action_type
                conf_status = confirmation.status
                conf_consumed_msg_id = confirmation.consumed_client_message_id
                ord_id = order.order_id if order is not None else None
                ord_status = order.status if order is not None else None

                if conf_action_type not in _ENABLED_M2_ACTION_TYPES:
                    await session.rollback()
                    raise UnsupportedConfirmationActionError(conf_action_type)

                # Post-lock status check & automatic business replay for the original consuming turn
                if conf_status == "confirmed":
                    if conf_consumed_msg_id == normalized_consumed_msg_id:
                        replay_order_id = str(confirmation.action_payload.get("order_id") or "")
                        audit_entry = (
                            await confirm_repo.find_executed_address_change_audit(
                                user_id=principal.user_id,
                                order_id=replay_order_id,
                                confirmation_id=conf_id,
                                action_id=conf_action_id,
                                consumed_client_message_id=normalized_consumed_msg_id,
                            )
                            if replay_order_id
                            else None
                        )
                        replayed_dto = _build_replayed_execution_dto(confirmation, audit_entry)
                        await session.rollback()
                        return replayed_dto
                    await session.rollback()
                    return AddressChangeExecutionDTO(
                        ok=False,
                        error_code="confirmation_already_consumed",
                        summary="该改址确认已被其他轮次消费，不可重复执行。",
                        confirmation_id=conf_id,
                        action_id=conf_action_id,
                        order_id=target_order_id,
                        confirmation_status=conf_status,
                    )

                if conf_status != "pending":
                    status_code = f"confirmation_{conf_status}"
                    await session.rollback()
                    return AddressChangeExecutionDTO(
                        ok=False,
                        error_code=status_code,
                        summary=(
                            f"该改址确认当前状态为 {conf_status}，无法继续执行，"
                            "请重新核对地址并准备新的确认。"
                        ),
                        confirmation_id=conf_id,
                        action_id=conf_action_id,
                        order_id=target_order_id,
                        confirmation_status=conf_status,
                        requires_reconfirmation=True,
                    )

                # Verify HMAC snapshot integrity and decrypt new address ciphertext
                hmac_valid = verify_stored_confirmation_hmac(
                    confirmation,
                    cipher=self._cipher,
                    hmac_secret=self._hmac_secret,
                )
                if not hmac_valid:
                    await session.rollback()
                    logger.warning(
                        "address_change_confirmation_hmac_failed",
                        actor_id=principal.user_id,
                        conversation_id=resolved_conversation_id,
                        confirmation_id=conf_id,
                    )
                    return AddressChangeExecutionDTO(
                        ok=False,
                        error_code="confirmation_integrity_failed",
                        summary="确认快照完整性校验失败，已拒绝执行收货地址修改，请重新发起确认。",
                        confirmation_id=conf_id,
                        action_id=conf_action_id,
                        order_id=target_order_id,
                        confirmation_status=conf_status,
                    )

                try:
                    decrypted_new_address = decrypt_confirmation_address_payload(
                        self._cipher,
                        confirmation.action_payload,
                    )
                except AddressCipherError:
                    await session.rollback()
                    logger.warning(
                        "address_change_confirmation_decrypt_failed",
                        actor_id=principal.user_id,
                        conversation_id=resolved_conversation_id,
                        confirmation_id=conf_id,
                    )
                    return AddressChangeExecutionDTO(
                        ok=False,
                        error_code="confirmation_integrity_failed",
                        summary="受限地址密文校验失败，已拒绝执行收货地址修改，请重新发起确认。",
                        confirmation_id=conf_id,
                        action_id=conf_action_id,
                        order_id=target_order_id,
                        confirmation_status=conf_status,
                    )

                # Authoritative expiry check using PG clock_timestamp()
                if await confirm_repo.is_expired_now(
                    confirmation_id=conf_id,
                    user_id=principal.user_id,
                    conversation_id=resolved_conversation_id,
                ):
                    await confirm_repo.transition_pending_status(
                        confirmation_id=conf_id,
                        user_id=principal.user_id,
                        conversation_id=resolved_conversation_id,
                        new_status="expired",
                    )
                    await append_fenced_audit_log(
                        session,
                        lease,
                        actor_type="user",
                        actor_id=principal.user_id,
                        action="address_change_confirmation_expired",
                        resource_type="user_confirmation",
                        resource_id=conf_id,
                        trace_id=trace_id,
                        detail={
                            "confirmation_id": conf_id,
                            "action_id": conf_action_id,
                            "order_id": target_order_id,
                            "reason": "expired_before_execution",
                        },
                    )
                    await session.commit()
                    return AddressChangeExecutionDTO(
                        ok=False,
                        error_code="confirmation_expired",
                        summary="该收货地址修改确认已过期，订单地址未变更，请重新提供地址并确认。",
                        confirmation_id=conf_id,
                        action_id=conf_action_id,
                        order_id=target_order_id,
                        confirmation_status="expired",
                        requires_reconfirmation=True,
                    )

                # Reject & invalidate if caller explicitly supplied a different parameter digest
                stored_new_digest = compute_canonical_params_digest(
                    decrypted_new_address.canonical_params()
                )
                if (
                    expected_new_address_digest is not None
                    and expected_new_address_digest != stored_new_digest
                ):
                    await confirm_repo.transition_pending_status(
                        confirmation_id=conf_id,
                        user_id=principal.user_id,
                        conversation_id=resolved_conversation_id,
                        new_status="invalidated",
                    )
                    await append_fenced_audit_log(
                        session,
                        lease,
                        actor_type="user",
                        actor_id=principal.user_id,
                        action="address_change_confirmation_invalidated",
                        resource_type="user_confirmation",
                        resource_id=conf_id,
                        trace_id=trace_id,
                        detail={
                            "confirmation_id": conf_id,
                            "action_id": conf_action_id,
                            "order_id": target_order_id,
                            "reason": "parameters_changed",
                        },
                    )
                    await session.commit()
                    return AddressChangeExecutionDTO(
                        ok=False,
                        error_code="parameters_changed",
                        summary=(
                            "检测到拟修改地址参数已发生变化，原确认已失效，"
                            "请重新核对最新地址摘要并再次确认。"
                        ),
                        confirmation_id=conf_id,
                        action_id=conf_action_id,
                        order_id=target_order_id,
                        confirmation_status="invalidated",
                        requires_reconfirmation=True,
                    )

                # Re-check order existence & latest status under row lock
                if order is None or ord_id is None:
                    await confirm_repo.transition_pending_status(
                        confirmation_id=conf_id,
                        user_id=principal.user_id,
                        conversation_id=resolved_conversation_id,
                        new_status="invalidated",
                    )
                    await append_fenced_audit_log(
                        session,
                        lease,
                        actor_type="user",
                        actor_id=principal.user_id,
                        action="address_change_confirmation_invalidated",
                        resource_type="user_confirmation",
                        resource_id=conf_id,
                        trace_id=trace_id,
                        detail={
                            "confirmation_id": conf_id,
                            "action_id": conf_action_id,
                            "order_id": target_order_id,
                            "reason": "order_not_found",
                        },
                    )
                    await session.commit()
                    return AddressChangeExecutionDTO(
                        ok=False,
                        error_code="order_not_found",
                        summary="未查询到对应的本人订单，原改址确认已失效。",
                        confirmation_id=conf_id,
                        action_id=conf_action_id,
                        order_id=target_order_id,
                        confirmation_status="invalidated",
                    )

                if ord_status == "shipped":
                    await confirm_repo.transition_pending_status(
                        confirmation_id=conf_id,
                        user_id=principal.user_id,
                        conversation_id=resolved_conversation_id,
                        new_status="invalidated",
                    )
                    await append_fenced_audit_log(
                        session,
                        lease,
                        actor_type="user",
                        actor_id=principal.user_id,
                        action="address_change_confirmation_invalidated",
                        resource_type="user_confirmation",
                        resource_id=conf_id,
                        trace_id=trace_id,
                        detail={
                            "confirmation_id": conf_id,
                            "action_id": conf_action_id,
                            "order_id": ord_id,
                            "reason": "order_already_shipped",
                        },
                    )
                    await session.commit()
                    return AddressChangeExecutionDTO(
                        ok=False,
                        error_code="order_already_shipped",
                        summary=(
                            f"订单 {ord_id} 已发货，原改址确认已失效，"
                            "无法直接修改收货地址，请联系承运商尝试拦截或转寄。"
                        ),
                        confirmation_id=conf_id,
                        action_id=conf_action_id,
                        order_id=ord_id,
                        confirmation_status="invalidated",
                    )

                if ord_status not in _MODIFIABLE_ORDER_STATUSES:
                    await confirm_repo.transition_pending_status(
                        confirmation_id=conf_id,
                        user_id=principal.user_id,
                        conversation_id=resolved_conversation_id,
                        new_status="invalidated",
                    )
                    await append_fenced_audit_log(
                        session,
                        lease,
                        actor_type="user",
                        actor_id=principal.user_id,
                        action="address_change_confirmation_invalidated",
                        resource_type="user_confirmation",
                        resource_id=conf_id,
                        trace_id=trace_id,
                        detail={
                            "confirmation_id": conf_id,
                            "action_id": conf_action_id,
                            "order_id": ord_id,
                            "reason": "order_status_not_modifiable",
                            "order_status": ord_status,
                        },
                    )
                    await session.commit()
                    return AddressChangeExecutionDTO(
                        ok=False,
                        error_code="order_status_not_modifiable",
                        summary=(
                            f"订单 {ord_id} 当前状态为 {ord_status}，"
                            "原改址确认已失效，不支持修改收货地址。"
                        ),
                        confirmation_id=conf_id,
                        action_id=conf_action_id,
                        order_id=ord_id,
                        confirmation_status="invalidated",
                    )

                # Re-check authoritative original shipping address digest under row lock
                current_original_plaintext = self._cipher.decrypt(order.shipping_address)
                current_original_digest = sha256_hex(
                    canonicalize_address_text(current_original_plaintext)
                )
                expected_original_digest = confirmation.action_payload.get(
                    "original_address_digest"
                )
                if current_original_digest != expected_original_digest:
                    await confirm_repo.transition_pending_status(
                        confirmation_id=conf_id,
                        user_id=principal.user_id,
                        conversation_id=resolved_conversation_id,
                        new_status="invalidated",
                    )
                    await append_fenced_audit_log(
                        session,
                        lease,
                        actor_type="user",
                        actor_id=principal.user_id,
                        action="address_change_confirmation_invalidated",
                        resource_type="user_confirmation",
                        resource_id=conf_id,
                        trace_id=trace_id,
                        detail={
                            "confirmation_id": conf_id,
                            "action_id": conf_action_id,
                            "order_id": ord_id,
                            "reason": "original_address_changed",
                        },
                    )
                    await session.commit()
                    return AddressChangeExecutionDTO(
                        ok=False,
                        error_code="original_address_changed",
                        summary=(
                            f"订单 {ord_id} 的原收货地址已发生变化，原确认已失效，"
                            "请重新核对最新地址摘要并再次确认。"
                        ),
                        confirmation_id=conf_id,
                        action_id=conf_action_id,
                        order_id=ord_id,
                        confirmation_status="invalidated",
                        requires_reconfirmation=True,
                    )

                # Atomic conditional claim: status='pending' AND expires_at > clock_timestamp()
                confirmed_at = await confirm_repo.claim_pending_confirmation(
                    confirmation_id=conf_id,
                    user_id=principal.user_id,
                    conversation_id=resolved_conversation_id,
                    action_id=conf_action_id,
                    consumed_client_message_id=normalized_consumed_msg_id,
                )
                if confirmed_at is None:
                    if await confirm_repo.is_expired_now(
                        confirmation_id=conf_id,
                        user_id=principal.user_id,
                        conversation_id=resolved_conversation_id,
                    ):
                        await confirm_repo.transition_pending_status(
                            confirmation_id=conf_id,
                            user_id=principal.user_id,
                            conversation_id=resolved_conversation_id,
                            new_status="expired",
                        )
                        await session.commit()
                        return AddressChangeExecutionDTO(
                            ok=False,
                            error_code="confirmation_expired",
                            summary=(
                                "该收货地址修改确认已过期，订单地址未变更，请重新提供地址并确认。"
                            ),
                            confirmation_id=conf_id,
                            action_id=conf_action_id,
                            order_id=ord_id,
                            confirmation_status="expired",
                            requires_reconfirmation=True,
                        )
                    await session.rollback()
                    return AddressChangeExecutionDTO(
                        ok=False,
                        error_code="confirmation_claim_failed",
                        summary="该改址确认状态已变更，无法重复消费。",
                        confirmation_id=conf_id,
                        action_id=conf_action_id,
                        order_id=ord_id,
                    )

                # Update ONLY orders.shipping_address + updated_at (NEVER users.default_address)
                new_shipping_ciphertext = self._cipher.encrypt(
                    decrypted_new_address.canonical_full_address()
                )
                updated_at = await order_repo.update_shipping_address(
                    user_id=principal.user_id,
                    order_id=ord_id,
                    encrypted_shipping_address=new_shipping_ciphertext,
                )
                if updated_at is None:
                    raise RuntimeError(f"Failed to update shipping_address for order {ord_id!r}")

                original_masked = str(
                    confirmation.action_payload.get("original_address_masked")
                    or mask_address(current_original_plaintext)
                )
                new_masked = str(
                    confirmation.action_payload.get("new_address_masked")
                    or decrypted_new_address.masked_summary()
                )

                audit_entry = await append_fenced_audit_log(
                    session,
                    lease,
                    actor_type="user",
                    actor_id=principal.user_id,
                    action="address_change_executed",
                    resource_type="order",
                    resource_id=ord_id,
                    trace_id=trace_id,
                    detail={
                        "confirmation_id": conf_id,
                        "action_id": conf_action_id,
                        "action_type": conf_action_type,
                        "conversation_id": resolved_conversation_id,
                        "order_id": ord_id,
                        "consumed_client_message_id": normalized_consumed_msg_id,
                        "original_address_masked": original_masked,
                        "new_address_masked": new_masked,
                        "confirmed_at": format_utc_timestamp(confirmed_at),
                    },
                )
                committed_audit_id = audit_entry.audit_id
                await session.commit()
            except Exception:
                await session.rollback()
                raise

        logger.info(
            "address_change_executed",
            actor_id=principal.user_id,
            conversation_id=resolved_conversation_id,
            order_id=ord_id,
            confirmation_id=conf_id,
            action_id=conf_action_id,
            audit_id=committed_audit_id,
        )

        return AddressChangeExecutionDTO(
            ok=True,
            error_code=None,
            summary=mask_text(
                f"订单 {ord_id} 的收货地址已修改完成"
                f"（确认编号：{conf_id}），"
                f"原地址：{original_masked}，已修改为：{new_masked}。"
            ),
            confirmation_id=conf_id,
            action_id=conf_action_id,
            action_type=conf_action_type,
            order_id=ord_id,
            confirmation_status="confirmed",
            consumed_client_message_id=normalized_consumed_msg_id,
            original_address_masked=original_masked,
            new_address_masked=new_masked,
            confirmed_at=confirmed_at,
            replayed=False,
            requires_reconfirmation=False,
            audit_id=committed_audit_id,
        )

    async def decline_address_change_confirmation(
        self,
        *,
        principal: Principal,
        conversation_id: str,
        consumed_client_message_id: str,
        lease: ThreadLease,
        trace_id: str,
        confirmation_id: str | None = None,
        action_id: str | None = None,
    ) -> AddressChangeExecutionDTO:
        """Mark a unique owned pending address-change confirmation as ``declined``.

        NEVER modifies ``orders.shipping_address``.
        """
        if principal.role != "customer":
            raise PermissionError(
                "Only customer principals may decline address change confirmations"
            )

        normalized_consumed_msg_id = consumed_client_message_id.strip()
        if not normalized_consumed_msg_id:
            return AddressChangeExecutionDTO(
                ok=False,
                error_code="invalid_consumed_message_id",
                summary="当前轮次缺少有效的消息标识，无法取消改址确认。",
            )

        normalized_confirmation_id = confirmation_id.strip() if confirmation_id else None
        normalized_action_id = action_id.strip() if action_id else None

        async with self._session_factory() as session:
            try:
                conv_repo = ConversationRepository(session)
                conversation = await conv_repo.get_by_id_for_user(
                    user_id=principal.user_id,
                    conversation_id=conversation_id,
                )
                if conversation is None:
                    raise ConversationNotFoundError(conversation_id)
                resolved_conversation_id = conversation.conversation_id
                if lease.thread_id != conversation.thread_id:
                    raise LeaseLostError(lease.thread_id, "thread_mismatch")

                await assert_lease_held_in_tx(session, lease)

                confirm_repo = UserConfirmationRepository(session)
                target: UserConfirmation | None = None
                if normalized_confirmation_id is not None:
                    target = await confirm_repo.get_by_id_for_user(
                        user_id=principal.user_id,
                        conversation_id=resolved_conversation_id,
                        confirmation_id=normalized_confirmation_id,
                        for_update=True,
                    )
                    if (
                        target is not None
                        and normalized_action_id is not None
                        and target.action_id != normalized_action_id
                    ):
                        target = None
                elif normalized_action_id is not None:
                    target = await confirm_repo.get_by_action_id_for_conversation(
                        user_id=principal.user_id,
                        conversation_id=resolved_conversation_id,
                        action_id=normalized_action_id,
                        for_update=True,
                    )
                else:
                    pending_rows = await confirm_repo.list_pending_for_conversation(
                        user_id=principal.user_id,
                        conversation_id=resolved_conversation_id,
                        action_type="address_change",
                        for_update=True,
                    )
                    if len(pending_rows) > 1:
                        await session.rollback()
                        return AddressChangeExecutionDTO(
                            ok=False,
                            error_code="confirmation_ambiguous",
                            summary=(
                                "当前会话存在多项待确认的改址请求，请明确指定要取消的确认编号或订单号。"
                            ),
                        )
                    if len(pending_rows) == 1:
                        target = pending_rows[0]

                if target is None:
                    await session.rollback()
                    return AddressChangeExecutionDTO(
                        ok=False,
                        error_code="confirmation_not_found",
                        summary="未找到可取消的本人待确认改址记录。",
                    )

                target_id = target.confirmation_id
                target_action_id = target.action_id
                target_action_type = target.action_type
                target_status = target.status
                target_consumed_msg_id = target.consumed_client_message_id

                if target_action_type not in _ENABLED_M2_ACTION_TYPES:
                    await session.rollback()
                    raise UnsupportedConfirmationActionError(target_action_type)

                order_id = str(target.action_payload.get("order_id") or "") or None
                original_masked = str(
                    target.action_payload.get("original_address_masked") or REDACTED_ADDRESS
                )
                new_masked = str(
                    target.action_payload.get("new_address_masked") or REDACTED_ADDRESS
                )

                if (
                    target_status == "declined"
                    and target_consumed_msg_id == normalized_consumed_msg_id
                ):
                    await session.rollback()
                    return AddressChangeExecutionDTO(
                        ok=True,
                        error_code=None,
                        summary=mask_text(
                            f"已取消订单 {order_id or ''} 的收货地址修改确认"
                            f"（确认编号：{target_id}），订单原收货地址保持不变。"
                        ),
                        confirmation_id=target_id,
                        action_id=target_action_id,
                        action_type=target_action_type,
                        order_id=order_id,
                        confirmation_status="declined",
                        consumed_client_message_id=target_consumed_msg_id,
                        original_address_masked=original_masked,
                        new_address_masked=new_masked,
                        replayed=True,
                    )

                if target_status != "pending":
                    await session.rollback()
                    return AddressChangeExecutionDTO(
                        ok=False,
                        error_code=f"confirmation_{target_status}",
                        summary=f"该改址确认当前状态为 {target_status}，无需再次取消。",
                        confirmation_id=target_id,
                        action_id=target_action_id,
                        order_id=order_id,
                        confirmation_status=target_status,
                    )

                if await confirm_repo.is_expired_now(
                    confirmation_id=target_id,
                    user_id=principal.user_id,
                    conversation_id=resolved_conversation_id,
                ):
                    await confirm_repo.transition_pending_status(
                        confirmation_id=target_id,
                        user_id=principal.user_id,
                        conversation_id=resolved_conversation_id,
                        new_status="expired",
                    )
                    await session.commit()
                    return AddressChangeExecutionDTO(
                        ok=False,
                        error_code="confirmation_expired",
                        summary="该改址确认已过期，订单原收货地址保持不变。",
                        confirmation_id=target_id,
                        action_id=target_action_id,
                        order_id=order_id,
                        confirmation_status="expired",
                    )

                transitioned = await confirm_repo.transition_pending_status(
                    confirmation_id=target_id,
                    user_id=principal.user_id,
                    conversation_id=resolved_conversation_id,
                    new_status="declined",
                    consumed_client_message_id=normalized_consumed_msg_id,
                )
                if not transitioned:
                    await session.rollback()
                    return AddressChangeExecutionDTO(
                        ok=False,
                        error_code="confirmation_not_pending",
                        summary="该改址确认状态已变更，无法取消。",
                        confirmation_id=target_id,
                        action_id=target_action_id,
                        order_id=order_id,
                    )

                audit_entry = await append_fenced_audit_log(
                    session,
                    lease,
                    actor_type="user",
                    actor_id=principal.user_id,
                    action="address_change_confirmation_declined",
                    resource_type="user_confirmation",
                    resource_id=target_id,
                    trace_id=trace_id,
                    detail={
                        "confirmation_id": target_id,
                        "action_id": target_action_id,
                        "action_type": target_action_type,
                        "conversation_id": resolved_conversation_id,
                        "order_id": order_id,
                        "consumed_client_message_id": normalized_consumed_msg_id,
                        "original_address_masked": original_masked,
                        "new_address_masked": new_masked,
                    },
                )
                declined_audit_id = audit_entry.audit_id
                await session.commit()
            except Exception:
                await session.rollback()
                raise

        logger.info(
            "address_change_confirmation_declined",
            actor_id=principal.user_id,
            conversation_id=resolved_conversation_id,
            order_id=order_id,
            confirmation_id=target_id,
            action_id=target_action_id,
            audit_id=declined_audit_id,
        )

        return AddressChangeExecutionDTO(
            ok=True,
            error_code=None,
            summary=mask_text(
                f"已取消订单 {order_id or ''} 的收货地址修改确认"
                f"（确认编号：{target_id}），订单原收货地址保持不变。"
            ),
            confirmation_id=target_id,
            action_id=target_action_id,
            action_type=target_action_type,
            order_id=order_id,
            confirmation_status="declined",
            consumed_client_message_id=normalized_consumed_msg_id,
            original_address_masked=original_masked,
            new_address_masked=new_masked,
            replayed=False,
            audit_id=declined_audit_id,
        )

    async def expire_pending_confirmation(
        self,
        *,
        principal: Principal,
        conversation_id: str,
        confirmation_id: str,
        lease: ThreadLease,
        trace_id: str,
    ) -> bool:
        """Transition an expired pending confirmation to terminal ``expired`` under lease."""
        if principal.role != "customer":
            raise PermissionError("Only customer principals may expire address confirmations")
        normalized_conf_id = confirmation_id.strip()
        if not normalized_conf_id:
            return False

        async with self._session_factory() as session:
            try:
                conv_repo = ConversationRepository(session)
                conversation = await conv_repo.get_by_id_for_user(
                    user_id=principal.user_id,
                    conversation_id=conversation_id,
                )
                if conversation is None:
                    await session.rollback()
                    return False
                if lease.thread_id != conversation.thread_id:
                    raise LeaseLostError(lease.thread_id, "thread_mismatch")
                await assert_lease_held_in_tx(session, lease)

                confirm_repo = UserConfirmationRepository(session)
                locked = await confirm_repo.get_by_id_for_user(
                    confirmation_id=normalized_conf_id,
                    user_id=principal.user_id,
                    conversation_id=conversation.conversation_id,
                    for_update=True,
                )
                if locked is None or locked.status != "pending":
                    await session.rollback()
                    return False

                is_expired = await confirm_repo.is_expired_now(
                    confirmation_id=locked.confirmation_id,
                    user_id=principal.user_id,
                    conversation_id=conversation.conversation_id,
                )
                if not is_expired:
                    await session.rollback()
                    return False

                transitioned = await confirm_repo.transition_pending_status(
                    confirmation_id=locked.confirmation_id,
                    user_id=principal.user_id,
                    conversation_id=conversation.conversation_id,
                    new_status="expired",
                )
                if transitioned:
                    await append_fenced_audit_log(
                        session,
                        lease,
                        actor_type="system",
                        actor_id="address-change-service",
                        action="address_change_confirmation_expired",
                        resource_type="user_confirmation",
                        resource_id=locked.confirmation_id,
                        trace_id=trace_id,
                        detail={
                            "confirmation_id": locked.confirmation_id,
                            "action_id": locked.action_id,
                            "order_id": str(locked.action_payload.get("order_id") or ""),
                            "conversation_id": conversation.conversation_id,
                        },
                    )
                    await session.commit()
                    return True
                await session.rollback()
                return False
            except Exception:
                await session.rollback()
                raise
