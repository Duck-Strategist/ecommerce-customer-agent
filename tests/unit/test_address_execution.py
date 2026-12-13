"""Unit tests for M2 PR-09 address change execution tool guardrails and masking."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import structlog

from ecommerce_customer_agent.auth.crypto import AddressCipherError
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.services.address_change import (
    AddressChangeExecutionDTO,
    ConversationNotFoundError,
    UnsupportedConfirmationActionError,
)
from ecommerce_customer_agent.services.thread_lease import LeaseLostError, ThreadLease
from ecommerce_customer_agent.tools.address_change import execute_address_change

_CUSTOMER_A = Principal(user_id="USER-A", role="customer", scope="demo-store")
_REVIEWER = Principal(user_id="REV-1", role="reviewer", scope="demo-store")


def _dummy_lease(thread_id: str = "thread-exec-unit-01") -> ThreadLease:
    return ThreadLease(
        thread_id=thread_id,
        lease_owner="unit-worker",
        lease_token="tok-exec-unit-1234",
        operation_type="chat",
        lease_expires_at=datetime.now(UTC) + timedelta(seconds=60),
    )


class _SpyExecutionService:
    """Stub execution service tracking call count and optional return/exception."""

    def __init__(
        self,
        *,
        result: AddressChangeExecutionDTO | None = None,
        raise_exc: Exception | None = None,
    ) -> None:
        self.call_count = 0
        self.last_kwargs: dict[str, Any] | None = None
        self._result = result
        self._raise_exc = raise_exc

    async def execute_address_change(self, **kwargs: Any) -> AddressChangeExecutionDTO:
        self.call_count += 1
        self.last_kwargs = kwargs
        if self._raise_exc is not None:
            raise self._raise_exc
        if self._result is not None:
            return self._result
        raise AssertionError("execute_address_change should not be reached in this test")


async def test_execute_tool_rejects_unverified_reviewer_and_forged_args_with_zero_calls() -> None:
    spy = _SpyExecutionService()

    # 1. Unverified confirmation flag rejected before any service call
    res_unverified = await execute_address_change(
        {"confirmation_id": "CNF-123456"},
        principal=_CUSTOMER_A,
        conversation_id="CONV-1",
        consumed_client_message_id="msg-confirm-1",
        lease=_dummy_lease(),
        trace_id="trace-exec-1",
        server_verified_confirmation=False,
        service=spy,  # type: ignore[arg-type]
    )
    assert not res_unverified.ok
    assert res_unverified.error_code == "unverified_confirmation"

    # 2. Reviewer role rejected before any service call
    res_reviewer = await execute_address_change(
        {"confirmation_id": "CNF-123456"},
        principal=_REVIEWER,
        conversation_id="CONV-1",
        consumed_client_message_id="msg-confirm-1",
        lease=_dummy_lease(),
        trace_id="trace-exec-1",
        server_verified_confirmation=True,
        service=spy,  # type: ignore[arg-type]
    )
    assert not res_reviewer.ok
    assert res_reviewer.error_code == "forbidden_role"

    # 3. Forged identity / session / server flag arguments rejected
    for forged_key, forged_val in (
        ("user_id", "USER-B"),
        ("role", "customer"),
        ("thread_id", "thread-other"),
        ("conversation_id", "CONV-OTHER"),
        ("consumed_client_message_id", "msg-forged"),
        ("server_verified_confirmation", True),
        ("lease_token", "tok-stolen"),
    ):
        res_forged = await execute_address_change(
            {"confirmation_id": "CNF-123456", forged_key: forged_val},
            principal=_CUSTOMER_A,
            conversation_id="CONV-1",
            consumed_client_message_id="msg-confirm-1",
            lease=_dummy_lease(),
            trace_id="trace-exec-1",
            server_verified_confirmation=True,
            service=spy,  # type: ignore[arg-type]
        )
        assert not res_forged.ok
        assert res_forged.error_code == "forged_identity_argument", f"Failed for {forged_key}"

    # 4. Restricted address, snapshot, or approval/decision fields rejected
    for restricted_key, restricted_val in (
        ("new_address", "广东省深圳市南山区科技园南区8栋1203室"),
        ("shipping_address", "北京市海淀区中关村大街1号"),
        ("phone", "13800138000"),
        ("action_id", "ACT-FORGED"),
        ("payload_hash", "deadbeef"),
        ("new_address_ciphertext", "enc:v1:gAAAAABtest"),
        ("decision", "approved"),
        ("approval", "approved"),
        ("approved", True),
        ("confirmed", True),
        ("risk_decision", "auto_approve"),
    ):
        res_restricted = await execute_address_change(
            {"confirmation_id": "CNF-123456", restricted_key: restricted_val},
            principal=_CUSTOMER_A,
            conversation_id="CONV-1",
            consumed_client_message_id="msg-confirm-1",
            lease=_dummy_lease(),
            trace_id="trace-exec-1",
            server_verified_confirmation=True,
            service=spy,  # type: ignore[arg-type]
        )
        assert not res_restricted.ok
        assert res_restricted.error_code == "forbidden_restricted_argument", (
            f"Failed for {restricted_key}"
        )

    # 5. Unknown extra field or empty confirmation_id rejected by Pydantic extra="forbid"
    res_extra = await execute_address_change(
        {"confirmation_id": "CNF-123456", "extra_field": "nope"},
        principal=_CUSTOMER_A,
        conversation_id="CONV-1",
        consumed_client_message_id="msg-confirm-1",
        lease=_dummy_lease(),
        trace_id="trace-exec-1",
        server_verified_confirmation=True,
        service=spy,  # type: ignore[arg-type]
    )
    assert not res_extra.ok
    assert res_extra.error_code == "invalid_arguments"

    res_empty = await execute_address_change(
        {"confirmation_id": ""},
        principal=_CUSTOMER_A,
        conversation_id="CONV-1",
        consumed_client_message_id="msg-confirm-1",
        lease=_dummy_lease(),
        trace_id="trace-exec-1",
        server_verified_confirmation=True,
        service=spy,  # type: ignore[arg-type]
    )
    assert not res_empty.ok
    assert res_empty.error_code == "invalid_arguments"

    assert spy.call_count == 0


async def test_execute_tool_masks_normal_output_and_exception_paths() -> None:
    raw_street = "科技园南区8栋1203室"
    raw_phone = "13800138000"
    fake_ciphertext = "enc:v1:gAAAAABsecretcipherpayload12345"

    # 1. Normal path: even if service leaked raw PII into summary/data, tool masks it
    leaky_dto = AddressChangeExecutionDTO(
        ok=True,
        summary=(
            f"订单 ORD-1001 已修改至广东省深圳市南山区{raw_street}，"
            f"电话{raw_phone}，密文{fake_ciphertext}"
        ),
        confirmation_id="CNF-001",
        action_id="ACT-001",
        order_id="ORD-1001",
        confirmation_status="confirmed",
        consumed_client_message_id="msg-confirm-1",
        original_address_masked="北京市海淀区***",
        new_address_masked=f"广东省深圳市南山区{raw_street}",
        confirmed_at=datetime(2026, 12, 13, 12, 0, 0, tzinfo=UTC),
        replayed=False,
        audit_id="aud_12345",
    )
    spy_ok = _SpyExecutionService(result=leaky_dto)
    res_ok = await execute_address_change(
        {"confirmation_id": "CNF-001"},
        principal=_CUSTOMER_A,
        conversation_id="CONV-1",
        consumed_client_message_id="msg-confirm-1",
        lease=_dummy_lease(),
        trace_id="trace-exec-ok",
        server_verified_confirmation=True,
        service=spy_ok,  # type: ignore[arg-type]
    )
    assert res_ok.ok
    assert spy_ok.call_count == 1
    dumped_ok = json.dumps(res_ok.model_dump(mode="json"), ensure_ascii=False)
    assert raw_street not in dumped_ok
    assert raw_phone not in dumped_ok
    assert fake_ciphertext not in dumped_ok

    # 2. Exception path: AddressCipherError and unexpected RuntimeError with raw PII/ciphertext
    for exc, expected_code in (
        (
            AddressCipherError(
                f"Failed decrypting {fake_ciphertext} for "
                f"广东省深圳市南山区{raw_street} {raw_phone}"
            ),
            "address_encryption_error",
        ),
        (
            RuntimeError(
                f"DB error on 广东省深圳市南山区{raw_street} phone={raw_phone} ct={fake_ciphertext}"
            ),
            "service_unavailable",
        ),
    ):
        spy_err = _SpyExecutionService(raise_exc=exc)
        with structlog.testing.capture_logs() as captured_logs:
            res_err = await execute_address_change(
                {"confirmation_id": "CNF-001"},
                principal=_CUSTOMER_A,
                conversation_id="CONV-1",
                consumed_client_message_id="msg-confirm-1",
                lease=_dummy_lease(),
                trace_id="trace-exec-err",
                server_verified_confirmation=True,
                service=spy_err,  # type: ignore[arg-type]
            )
        assert not res_err.ok
        assert res_err.error_code == expected_code
        dumped_err = json.dumps(res_err.model_dump(mode="json"), ensure_ascii=False)
        dumped_logs = json.dumps(captured_logs, ensure_ascii=False, default=str)
        for output in (dumped_err, dumped_logs):
            assert raw_street not in output
            assert raw_phone not in output
            assert fake_ciphertext not in output


async def test_execute_tool_maps_domain_exceptions_cleanly() -> None:
    for exc, expected_code in (
        (ConversationNotFoundError("CONV-404"), "conversation_not_found"),
        (LeaseLostError("thread-1", "lease_expired"), "lease_lost"),
        (UnsupportedConfirmationActionError("after_sales_submit"), "unsupported_action_type"),
    ):
        spy = _SpyExecutionService(raise_exc=exc)
        res = await execute_address_change(
            {"confirmation_id": "CNF-001"},
            principal=_CUSTOMER_A,
            conversation_id="CONV-1",
            consumed_client_message_id="msg-confirm-1",
            lease=_dummy_lease(),
            trace_id="trace-exec-domain",
            server_verified_confirmation=True,
            service=spy,  # type: ignore[arg-type]
        )
        assert not res.ok
        assert res.error_code == expected_code
