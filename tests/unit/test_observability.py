"""Unit tests for request trace_id and full-path PII masking (SPEC §8.1, M1-08)."""

from __future__ import annotations

import io
import json

import httpx
from fastapi import FastAPI

from ecommerce_customer_agent.api.app import create_app
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.session import DatabaseManager
from ecommerce_customer_agent.observability.context import (
    reset_trace_id,
    sanitize_incoming_trace_id,
    set_trace_id,
)
from ecommerce_customer_agent.observability.logging import configure_logging, get_logger
from ecommerce_customer_agent.observability.masking import (
    REDACTED,
    mask_address,
    mask_phone,
    mask_text,
    mask_value,
)

# Synthetic sensitive test fixtures (never real personal data)
SYNTH_API_KEY = "sk-test_9876543210abcdef12345678"
SYNTH_BEARER = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ1c2VyX2EifQ.signature_secret_part"
SYNTH_DB_PWD = "super_secret_db_pass_999"
SYNTH_DB_URL = f"postgresql+psycopg://eca:{SYNTH_DB_PWD}@db.internal:5432/ecommerce_agent"
SYNTH_PHONE = "13812345678"
SYNTH_ID_CARD = "11010119900101123X"
SYNTH_BANK_CARD = "6222021234567890123"
SYNTH_ADDRESS = "上海市浦东新区张江高科路888号3栋1201室"


def _assert_no_raw_secrets(payload: str) -> None:
    for secret in (
        SYNTH_API_KEY,
        SYNTH_BEARER,
        SYNTH_DB_PWD,
        SYNTH_PHONE,
        SYNTH_ID_CARD,
        SYNTH_BANK_CARD,
        "张江高科路888号3栋1201室",
    ):
        assert secret not in payload, f"Sensitive literal leaked: {secret}"


def test_mask_primitives() -> None:
    assert mask_phone(SYNTH_PHONE) == "138****5678"
    masked_addr = mask_address(SYNTH_ADDRESS)
    assert "张江高科路888号3栋1201室" not in masked_addr
    assert masked_addr.startswith("上海市浦东新区")

    raw = (
        f"Authorization: Bearer {SYNTH_BEARER} api_key={SYNTH_API_KEY} "
        f"dsn={SYNTH_DB_URL} phone={SYNTH_PHONE} id={SYNTH_ID_CARD} "
        f"card={SYNTH_BANK_CARD} addr={SYNTH_ADDRESS}"
    )
    masked = mask_text(raw)
    _assert_no_raw_secrets(masked)
    assert "138****5678" in masked


def test_mask_value_nested_dict() -> None:
    nested = {
        "authorization": f"Bearer {SYNTH_BEARER}",
        "database_url": SYNTH_DB_URL,
        "customer": {
            "phone": SYNTH_PHONE,
            "shipping_address": SYNTH_ADDRESS,
            "note": f"key={SYNTH_API_KEY}",
        },
    }
    masked = mask_value(nested)
    serialized = json.dumps(masked, ensure_ascii=False)
    _assert_no_raw_secrets(serialized)
    assert masked["authorization"] == REDACTED
    assert masked["customer"]["phone"] == "138****5678"


def test_structlog_normal_and_exception_paths_are_masked() -> None:
    buf = io.StringIO()
    configure_logging("INFO", stream=buf)
    logger = get_logger("test.observability")

    token = set_trace_id("tr_unit_test_001")
    try:
        logger.info(
            "normal_event",
            api_key=SYNTH_API_KEY,
            authorization=f"Bearer {SYNTH_BEARER}",
            phone=SYNTH_PHONE,
            shipping_address=SYNTH_ADDRESS,
            detail=f"db={SYNTH_DB_URL} id={SYNTH_ID_CARD} card={SYNTH_BANK_CARD}",
        )

        try:
            raise RuntimeError(
                f"Failed connecting to {SYNTH_DB_URL} with Bearer {SYNTH_BEARER} "
                f"for phone {SYNTH_PHONE} at {SYNTH_ADDRESS} using {SYNTH_API_KEY}"
            )
        except RuntimeError:
            logger.exception("failure_event", id_card=SYNTH_ID_CARD, bank_card=SYNTH_BANK_CARD)
    finally:
        reset_trace_id(token)

    output = buf.getvalue()
    _assert_no_raw_secrets(output)

    lines = [json.loads(line) for line in output.strip().splitlines()]
    assert len(lines) == 2
    assert lines[0]["trace_id"] == "tr_unit_test_001"
    assert lines[0]["phone"] == "138****5678"
    assert lines[0]["api_key"] == REDACTED
    assert lines[1]["trace_id"] == "tr_unit_test_001"
    assert "RuntimeError" in lines[1]["exception"]
    assert "138****5678" in lines[1]["exception"]


def test_sanitize_incoming_trace_id() -> None:
    assert sanitize_incoming_trace_id("tr_valid-123.abc") == "tr_valid-123.abc"
    assert sanitize_incoming_trace_id("invalid\nlog injection") is None
    assert sanitize_incoming_trace_id("Bearer secret_token") is None
    assert sanitize_incoming_trace_id("") is None


async def test_http_middleware_and_unhandled_exception_mask_logs() -> None:
    buf = io.StringIO()
    configure_logging("INFO", stream=buf)

    class _NoopDB(DatabaseManager):
        async def check_health(self) -> bool:
            return True

        async def dispose(self) -> None:
            return None

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    app: FastAPI = create_app(settings, db_manager=_NoopDB(settings), configure_log=False)

    @app.get("/boom")
    async def boom() -> None:
        raise ValueError(
            f"boom dsn={SYNTH_DB_URL} key={SYNTH_API_KEY} phone={SYNTH_PHONE} "
            f"addr={SYNTH_ADDRESS} id={SYNTH_ID_CARD}"
        )

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        ok_resp = await client.get(
            f"/healthz?api_key={SYNTH_API_KEY}&phone={SYNTH_PHONE}",
            headers={
                "Authorization": f"Bearer {SYNTH_BEARER}",
                "X-Trace-Id": "tr_http_test_01",
            },
        )
        assert ok_resp.status_code == 200
        assert ok_resp.headers["x-trace-id"] == "tr_http_test_01"

        err_resp = await client.get(
            "/boom",
            headers={"Authorization": f"Bearer {SYNTH_BEARER}"},
        )
        assert err_resp.status_code == 500
        body = err_resp.json()
        assert body["code"] == "internal_error"
        assert body["retryable"] is False
        assert body["trace_id"]
        _assert_no_raw_secrets(err_resp.text)

    log_output = buf.getvalue()
    _assert_no_raw_secrets(log_output)
    assert "tr_http_test_01" in log_output
