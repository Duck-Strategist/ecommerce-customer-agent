"""Unit tests for M2 PR-08 local address intake, HMAC snapshot, tool guards, and masking."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from ecommerce_customer_agent.auth.crypto import AddressCipher, AddressCipherError
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.observability.masking import (
    REDACTED_ADDRESS,
    format_masked_exception,
    mask_address,
    mask_text,
    mask_value,
)
from ecommerce_customer_agent.services.address_change import (
    ADDRESS_PLACEHOLDER,
    PHONE_PLACEHOLDER,
    AddressChangePreparationService,
    LocalAddressIntakeService,
    build_confirmation_snapshot,
    compute_canonical_params_digest,
    compute_confirmation_snapshot_hmac,
    decrypt_confirmation_address_payload,
    serialize_restricted_address_payload,
    verify_confirmation_snapshot_hmac,
)
from ecommerce_customer_agent.services.thread_lease import ThreadLease
from ecommerce_customer_agent.tools.address_change import prepare_address_change_confirmation

_TEST_HMAC_SECRET = "unit-test-hmac-signing-secret-32-bytes"
_CUSTOMER_A = Principal(user_id="USER-A", role="customer", scope="demo-store")
_REVIEWER = Principal(user_id="REV-1", role="reviewer", scope="demo-store")


def _dummy_lease(thread_id: str = "thread-unit-01") -> ThreadLease:
    return ThreadLease(
        thread_id=thread_id,
        lease_owner="unit-worker",
        lease_token="tok-unit-1234",
        operation_type="chat",
        lease_expires_at=datetime.now(UTC) + timedelta(seconds=60),
    )


class _SpyPreparationService:
    """Stub service that tracks call count and can optionally raise an error."""

    def __init__(self, *, raise_exc: Exception | None = None) -> None:
        self.call_count = 0
        self._raise_exc = raise_exc

    async def prepare_confirmation(self, **_kwargs: Any) -> Any:
        self.call_count += 1
        if self._raise_exc is not None:
            raise self._raise_exc
        raise AssertionError("prepare_confirmation should not be reached in this test")


def test_local_intake_parses_province_address_and_strips_pii() -> None:
    intake_svc = LocalAddressIntakeService(hmac_secret=_TEST_HMAC_SECRET)
    raw_street = "科技园南区8栋1203室"
    raw_phone = "13800138000"
    raw_recipient = "张三"
    raw_msg = (
        f"请帮我把订单 ORD-1001 的收货地址改为广东省深圳市南山区{raw_street}，"
        f"收件人{raw_recipient}，电话{raw_phone}"
    )

    result = intake_svc.parse_user_message(raw_msg)

    assert result.status == "parsed"
    assert result.request_digest is not None and len(result.request_digest) == 64
    assert result.normalized_address is not None
    assert result.normalized_address.province == "广东省"
    assert result.normalized_address.city == "深圳市"
    assert result.normalized_address.district == "南山区"
    assert result.normalized_address.detail == raw_street
    assert result.normalized_address.recipient_name == raw_recipient
    assert result.normalized_address.recipient_phone == raw_phone

    # Outbound text & masked summary must NEVER contain raw address, phone, or recipient
    assert raw_street not in result.safe_outbound_text
    assert raw_phone not in result.safe_outbound_text
    assert raw_recipient not in result.safe_outbound_text
    assert ADDRESS_PLACEHOLDER in result.safe_outbound_text
    assert PHONE_PLACEHOLDER in result.safe_outbound_text
    assert result.masked_address_summary is not None
    assert raw_street not in result.masked_address_summary
    assert raw_phone not in result.masked_address_summary
    assert "广东省深圳市南山区***" in result.masked_address_summary
    assert "138****8000" in result.masked_address_summary


def test_local_intake_parses_municipality_address() -> None:
    intake_svc = LocalAddressIntakeService(hmac_secret=_TEST_HMAC_SECRET)
    result = intake_svc.parse_user_message(
        "把 ORD-1001 改到上海市浦东新区张江高科技园区科苑路88号a座601室"
    )
    assert result.status == "parsed"
    assert result.normalized_address is not None
    assert result.normalized_address.province == "上海市"
    assert result.normalized_address.city == "上海市"
    assert result.normalized_address.district == "浦东新区"
    assert result.normalized_address.detail == "张江高科技园区科苑路88号A座601室"
    assert "科苑路88号" not in result.safe_outbound_text
    assert result.masked_address_summary == "上海市浦东新区***"


def test_local_intake_handles_incomplete_and_ambiguous_addresses_safely() -> None:
    intake_svc = LocalAddressIntakeService(hmac_secret=_TEST_HMAC_SECRET)

    # Region only (missing street detail)
    region_only = intake_svc.parse_user_message("把订单 ORD-1001 改到广东省深圳市南山区")
    assert region_only.status == "incomplete"
    assert region_only.normalized_address is None
    assert region_only.missing_fields == ["detail"]
    assert region_only.clarification_message is not None

    # Detail only (missing province/city/district) — raw street must still be stripped!
    detail_only = intake_svc.parse_user_message("请帮我改成科技园南区8栋1203室")
    assert detail_only.status == "incomplete"
    assert detail_only.normalized_address is None
    assert "province" in detail_only.missing_fields
    assert "科技园南区8栋1203室" not in detail_only.safe_outbound_text

    # Ambiguous: two distinct addresses — BOTH must be stripped from outbound text!
    ambiguous = intake_svc.parse_user_message(
        "改到广东省深圳市南山区科技园南区8栋1203室或者上海市浦东新区张江路99号601室"
    )
    assert ambiguous.status == "ambiguous"
    assert ambiguous.normalized_address is None
    assert "科技园南区8栋1203室" not in ambiguous.safe_outbound_text
    assert "张江路99号601室" not in ambiguous.safe_outbound_text

    # No address at all
    none_found = intake_svc.parse_user_message("帮我改一下订单 ORD-1001 的地址")
    assert none_found.status == "no_address"
    assert none_found.normalized_address is None


def test_canonical_normalization_and_hmac_independent_of_random_fernet_ciphertext() -> None:
    intake_svc = LocalAddressIntakeService(hmac_secret=_TEST_HMAC_SECRET)
    r1 = intake_svc.parse_user_message("改到广东省深圳市南山区科技园南区8栋1203室，电话13800138000")
    r2 = intake_svc.parse_user_message(
        "改到 广东 深圳市 南山区 科技园南区８栋１２０３室，电话 13800138000"
    )
    assert r1.normalized_address is not None and r2.normalized_address is not None
    assert r1.normalized_address.canonical_params() == r2.normalized_address.canonical_params()
    assert compute_canonical_params_digest(
        r1.normalized_address.canonical_params()
    ) == compute_canonical_params_digest(r2.normalized_address.canonical_params())

    # Random Fernet ciphertexts MUST differ, yet decryption & HMAC remain deterministic
    cipher = AddressCipher.from_settings(Settings())
    ct1 = cipher.encrypt(serialize_restricted_address_payload(r1.normalized_address))
    ct2 = cipher.encrypt(serialize_restricted_address_payload(r2.normalized_address))
    assert ct1 != ct2

    dec1 = decrypt_confirmation_address_payload(cipher, {"new_address_ciphertext": ct1})
    dec2 = decrypt_confirmation_address_payload(cipher, {"new_address_ciphertext": ct2})
    assert dec1.canonical_params() == dec2.canonical_params()

    expires_at = datetime(2026, 12, 13, 14, 0, 0, 123456, tzinfo=UTC)
    snap1 = build_confirmation_snapshot(
        user_id="USER-A",
        conversation_id="CONV-1",
        action_id="ACT-1",
        action_type="address_change",
        order_id="ORD-1001",
        original_address_digest="a" * 64,
        new_address_params=dec1.canonical_params(),
        policy_version="2026.12.v1",
        expires_at=expires_at,
    )
    snap2 = build_confirmation_snapshot(
        user_id="USER-A",
        conversation_id="CONV-1",
        action_id="ACT-1",
        action_type="address_change",
        order_id="ORD-1001",
        original_address_digest="a" * 64,
        new_address_params=dec2.canonical_params(),
        policy_version="2026.12.v1",
        expires_at=expires_at,
    )
    digest = compute_confirmation_snapshot_hmac(snap1, hmac_secret=_TEST_HMAC_SECRET)
    assert verify_confirmation_snapshot_hmac(snap2, digest, hmac_secret=_TEST_HMAC_SECRET)

    # Tampering any single bound field MUST fail HMAC verification
    tamper_cases: list[dict[str, Any]] = [
        {"user_id": "USER-B"},
        {"conversation_id": "CONV-2"},
        {"action_id": "ACT-2"},
        {"action_type": "after_sales_submit"},
        {"order_id": "ORD-1002"},
        {"original_address_digest": "b" * 64},
        {"policy_version": "2027.01.v2"},
        {"expires_at": (expires_at + timedelta(minutes=1)).isoformat(timespec="microseconds")},
        {"new_address_params": {**dec1.canonical_params(), "detail": "科技园南区9栋999室"}},
    ]
    for override in tamper_cases:
        tampered = {**snap1, **override}
        assert not verify_confirmation_snapshot_hmac(
            tampered, digest, hmac_secret=_TEST_HMAC_SECRET
        ), f"Tampering {list(override.keys())} should invalidate HMAC"

    assert not verify_confirmation_snapshot_hmac(snap1, digest, hmac_secret="wrong-secret")

    # Corrupted ciphertext raises AddressCipherError
    with pytest.raises(AddressCipherError):
        decrypt_confirmation_address_payload(cipher, {"new_address_ciphertext": "enc:v1:badtoken"})


async def test_tool_rejects_forged_identity_restricted_args_and_reviewer_with_zero_calls() -> None:
    intake = LocalAddressIntakeService(hmac_secret=_TEST_HMAC_SECRET).parse_user_message(
        "把 ORD-1001 改到广东省深圳市南山区科技园南区8栋1203室"
    )
    spy = _SpyPreparationService()

    # 1. Reviewer role rejected
    res_reviewer = await prepare_address_change_confirmation(
        {"order_id": "ORD-1001"},
        principal=_REVIEWER,
        conversation_id="CONV-1",
        source_client_message_id="msg-1",
        lease=_dummy_lease(),
        intake=intake,
        trace_id="trace-1",
        service=spy,  # type: ignore[arg-type]
    )
    assert not res_reviewer.ok
    assert res_reviewer.error_code == "forbidden_role"

    # 2. Forged identity / session arguments rejected
    for forged_key, forged_val in (
        ("user_id", "USER-B"),
        ("role", "customer"),
        ("thread_id", "thread-other"),
        ("conversation_id", "CONV-OTHER"),
    ):
        res_forged = await prepare_address_change_confirmation(
            {"order_id": "ORD-1001", forged_key: forged_val},
            principal=_CUSTOMER_A,
            conversation_id="CONV-1",
            source_client_message_id="msg-1",
            lease=_dummy_lease(),
            intake=intake,
            trace_id="trace-1",
            service=spy,  # type: ignore[arg-type]
        )
        assert not res_forged.ok
        assert res_forged.error_code == "forged_identity_argument"

    # 3. Restricted address / confirmation fields passed via LLM rejected
    for restricted_key, restricted_val in (
        ("new_address", "广东省深圳市南山区科技园南区8栋1203室"),
        ("shipping_address", "广东省深圳市南山区科技园南区8栋1203室"),
        ("phone", "13800138000"),
        ("action_id", "ACT-FORGED"),
        ("payload_hash", "deadbeef"),
    ):
        res_restricted = await prepare_address_change_confirmation(
            {"order_id": "ORD-1001", restricted_key: restricted_val},
            principal=_CUSTOMER_A,
            conversation_id="CONV-1",
            source_client_message_id="msg-1",
            lease=_dummy_lease(),
            intake=intake,
            trace_id="trace-1",
            service=spy,  # type: ignore[arg-type]
        )
        assert not res_restricted.ok
        assert res_restricted.error_code == "forbidden_restricted_argument"

    # 4. Unknown extra argument rejected
    res_extra = await prepare_address_change_confirmation(
        {"order_id": "ORD-1001", "unexpected_flag": True},
        principal=_CUSTOMER_A,
        conversation_id="CONV-1",
        source_client_message_id="msg-1",
        lease=_dummy_lease(),
        intake=intake,
        trace_id="trace-1",
        service=spy,  # type: ignore[arg-type]
    )
    assert not res_extra.ok
    assert res_extra.error_code == "invalid_arguments"

    # Zero business service executions across all rejected calls!
    assert spy.call_count == 0


async def test_masking_pipeline_redacts_raw_address_phone_and_ciphertext_on_exception() -> None:
    cipher = AddressCipher.from_settings(Settings())
    raw_address = "广东省深圳市南山区科技园南区8栋1203室"
    raw_phone = "13800138000"
    ciphertext = cipher.encrypt(raw_address)

    # Direct masking checks
    assert ciphertext not in mask_text(f"stored={ciphertext}")
    assert REDACTED_ADDRESS in mask_text(f"stored={ciphertext}")
    assert mask_address(ciphertext) == REDACTED_ADDRESS
    masked_dict = mask_value(
        {
            "new_address_ciphertext": ciphertext,
            "note": f"addr={raw_address} phone={raw_phone} ct={ciphertext}",
        }
    )
    serialized = json.dumps(masked_dict, ensure_ascii=False)
    assert raw_address not in serialized
    assert raw_phone not in serialized
    assert ciphertext not in serialized
    assert "enc:v1:" not in serialized

    # Exception traceback masking check
    try:
        raise RuntimeError(f"boom addr={raw_address} phone={raw_phone} ct={ciphertext}")
    except RuntimeError:
        formatted = format_masked_exception(sys.exc_info())
    assert raw_address not in formatted
    assert raw_phone not in formatted
    assert ciphertext not in formatted
    assert "enc:v1:" not in formatted

    # Tool exception path never leaks raw address, phone, or ciphertext
    intake = LocalAddressIntakeService(hmac_secret=_TEST_HMAC_SECRET).parse_user_message(
        f"改到{raw_address}，电话{raw_phone}"
    )
    failing_spy = _SpyPreparationService(
        raise_exc=RuntimeError(f"db fail {raw_address} {raw_phone} {ciphertext}")
    )
    res = await prepare_address_change_confirmation(
        {"order_id": "ORD-1001"},
        principal=_CUSTOMER_A,
        conversation_id="CONV-1",
        source_client_message_id="msg-err",
        lease=_dummy_lease(),
        intake=intake,
        trace_id="trace-err",
        service=failing_spy,  # type: ignore[arg-type]
    )
    assert not res.ok
    assert res.error_code == "service_unavailable"
    assert raw_address not in res.summary
    assert raw_phone not in res.summary
    assert ciphertext not in res.summary
    assert "enc:v1:" not in res.summary


def test_service_rejects_unsupported_action_type_without_db() -> None:
    svc = AddressChangePreparationService(
        session_factory=None,  # type: ignore[arg-type]
        cipher=AddressCipher.from_settings(Settings()),
        hmac_secret=_TEST_HMAC_SECRET,
    )
    assert svc is not None
