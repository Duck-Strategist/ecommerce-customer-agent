"""Unit tests for PR-02 Demo auth, signed tokens, role isolation, and address crypto."""

from __future__ import annotations

import io
from datetime import UTC, datetime, timedelta
from typing import Annotated

import httpx
import jwt
import pytest
from cryptography.fernet import Fernet
from fastapi import Depends, FastAPI
from pydantic import SecretStr

from ecommerce_customer_agent.api.app import create_app
from ecommerce_customer_agent.auth.crypto import AddressCipher, AddressCipherError
from ecommerce_customer_agent.auth.dependencies import (
    get_current_principal,
    require_customer,
    require_reviewer,
)
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.auth.personas import DEMO_PERSONAS
from ecommerce_customer_agent.auth.tokens import (
    JWT_ALGORITHM,
    TokenError,
    issue_demo_token,
    verify_access_token,
)
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.session import DatabaseManager
from ecommerce_customer_agent.observability.logging import configure_logging


class _NoopDB(DatabaseManager):
    async def check_health(self) -> bool:
        return True

    async def dispose(self) -> None:
        return None


def _build_app(
    app_env: str = "dev", *, prod_auth_issuer: str | None = None
) -> tuple[FastAPI, Settings]:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env=app_env,  # type: ignore[arg-type]
        auth_token_secret=SecretStr("unit_test_auth_token_secret_32bytes_min"),
        address_encryption_key=SecretStr(Fernet.generate_key().decode("ascii")),
        prod_auth_issuer=prod_auth_issuer,
    )
    app = create_app(settings, db_manager=_NoopDB(settings), configure_log=False)

    @app.get("/_test/customer-only")
    async def customer_only(
        principal: Annotated[Principal, Depends(require_customer)],
    ) -> dict[str, str]:
        return {"user_id": principal.user_id, "role": principal.role, "scope": principal.scope}

    @app.get("/_test/reviewer-only")
    async def reviewer_only(
        principal: Annotated[Principal, Depends(require_reviewer)],
    ) -> dict[str, str]:
        return {"user_id": principal.user_id, "role": principal.role, "scope": principal.scope}

    @app.get("/_test/any-auth")
    async def any_auth(
        principal: Annotated[Principal, Depends(get_current_principal)],
    ) -> dict[str, str]:
        return {"user_id": principal.user_id, "role": principal.role}

    return app, settings


async def test_demo_personas_returns_sanitized_allowlist() -> None:
    app, _ = _build_app("dev")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/v1/demo/personas")

    assert resp.status_code == 200
    personas = resp.json()["personas"]
    ids = {p["persona_id"] for p in personas}
    assert ids == {"customer_a", "customer_b", "reviewer_demo"}
    # Raw street/room details must never appear in public persona list
    assert "张江高科路108号2栋601室" not in resp.text
    assert "中关村大街66号1号楼1502室" not in resp.text


async def test_demo_sessions_issue_and_role_isolation() -> None:
    app, settings = _build_app("demo")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Valid customer session
        cust_resp = await client.post("/api/v1/demo/sessions", json={"persona_id": "customer_a"})
        assert cust_resp.status_code == 200
        cust_data = cust_resp.json()
        assert cust_data["token_type"] == "bearer"
        assert cust_data["expires_in"] == settings.auth_token_ttl_seconds
        assert cust_data["principal"] == {
            "user_id": "USER-A",
            "role": "customer",
            "scope": "demo-store",
        }
        cust_token = cust_data["access_token"]

        # Verify required JWT claims
        decoded = jwt.decode(
            cust_token,
            settings.auth_token_secret.get_secret_value(),
            algorithms=[JWT_ALGORITHM],
        )
        assert {"sub", "role", "scope", "exp", "jti", "iss"}.issubset(decoded.keys())

        # 2. Valid preset reviewer session
        rev_resp = await client.post("/api/v1/demo/sessions", json={"persona_id": "reviewer_demo"})
        assert rev_resp.status_code == 200
        rev_token = rev_resp.json()["access_token"]

        # 3. Role isolation checks
        ok_cust = await client.get(
            "/_test/customer-only",
            headers={"Authorization": f"Bearer {cust_token}"},
        )
        assert ok_cust.status_code == 200
        assert ok_cust.json()["user_id"] == "USER-A"

        denied_cust = await client.get(
            "/_test/reviewer-only",
            headers={"Authorization": f"Bearer {cust_token}"},
        )
        assert denied_cust.status_code == 403
        assert denied_cust.json()["detail"]["code"] == "forbidden"

        ok_rev = await client.get(
            "/_test/reviewer-only",
            headers={"Authorization": f"Bearer {rev_token}"},
        )
        assert ok_rev.status_code == 200
        assert ok_rev.json()["user_id"] == "REV-01"

        denied_rev = await client.get(
            "/_test/customer-only",
            headers={"Authorization": f"Bearer {rev_token}"},
        )
        assert denied_rev.status_code == 403


async def test_demo_sessions_reject_unknown_and_forged_role() -> None:
    app, _ = _build_app("dev")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        unknown = await client.post("/api/v1/demo/sessions", json={"persona_id": "hacker_admin"})
        assert unknown.status_code == 404
        assert unknown.json()["detail"]["code"] == "unknown_persona"

        forged = await client.post(
            "/api/v1/demo/sessions",
            json={"persona_id": "customer_a", "role": "reviewer"},
        )
        assert forged.status_code == 422


async def test_token_rejection_and_masked_auth_failure_logs() -> None:
    buf = io.StringIO()
    configure_logging("INFO", stream=buf)
    app, settings = _build_app("dev")

    valid_issued = issue_demo_token(DEMO_PERSONAS["customer_a"], settings)
    tampered_token = valid_issued.access_token[:-4] + "XXXX"
    expired_issued = issue_demo_token(
        DEMO_PERSONAS["customer_a"],
        settings,
        now=datetime.now(UTC) - timedelta(hours=2),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        missing = await client.get("/_test/customer-only")
        assert missing.status_code == 401
        assert missing.json()["detail"]["code"] == "missing_token"

        bad_scheme = await client.get(
            "/_test/customer-only",
            headers={"Authorization": f"Basic {tampered_token}"},
        )
        assert bad_scheme.status_code == 401

        tampered = await client.get(
            "/_test/customer-only",
            headers={"Authorization": f"Bearer {tampered_token}"},
        )
        assert tampered.status_code == 401
        assert tampered.json()["detail"]["code"] == "invalid_token"

        expired = await client.get(
            "/_test/customer-only",
            headers={"Authorization": f"Bearer {expired_issued.access_token}"},
        )
        assert expired.status_code == 401
        assert expired.json()["detail"]["code"] == "token_expired"

    logs = buf.getvalue()
    assert tampered_token not in logs
    assert expired_issued.access_token not in logs
    assert valid_issued.access_token not in logs
    assert "auth_failed" in logs


async def test_prod_hides_demo_routes_and_rejects_unconfigured_auth() -> None:
    dev_app, dev_settings = _build_app("dev")
    demo_token = issue_demo_token(DEMO_PERSONAS["customer_a"], dev_settings).access_token

    prod_app, prod_settings = _build_app("prod", prod_auth_issuer=None)
    # Reuse same signing secret to prove prod still rejects even if secret matched
    prod_settings.auth_token_secret = dev_settings.auth_token_secret

    transport = httpx.ASGITransport(app=prod_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/api/v1/demo/personas")).status_code == 404
        assert (
            await client.post("/api/v1/demo/sessions", json={"persona_id": "customer_a"})
        ).status_code == 404

        protected = await client.get(
            "/_test/any-auth",
            headers={"Authorization": f"Bearer {demo_token}"},
        )
        assert protected.status_code == 401
        assert protected.json()["detail"]["code"] == "auth_provider_not_configured"

    with pytest.raises(TokenError) as exc_info:
        verify_access_token(demo_token, prod_settings)
    assert exc_info.value.code == "auth_provider_not_configured"
    assert dev_app is not None


def test_address_cipher_roundtrip_and_wrong_key() -> None:
    key1 = Fernet.generate_key().decode("ascii")
    key2 = Fernet.generate_key().decode("ascii")
    cipher1 = AddressCipher(key1)
    cipher2 = AddressCipher(key2)

    plaintext = "上海市浦东新区张江高科路108号2栋601室"
    encrypted = cipher1.encrypt(plaintext)
    assert AddressCipher.is_encrypted(encrypted)
    assert plaintext not in encrypted
    assert "张江高科路" not in encrypted
    assert cipher1.decrypt(encrypted) == plaintext

    with pytest.raises(AddressCipherError):
        cipher2.decrypt(encrypted)

    with pytest.raises(AddressCipherError):
        cipher1.decrypt(plaintext)
