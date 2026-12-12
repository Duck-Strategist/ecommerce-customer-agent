"""Short-lived HMAC-SHA256 JWT issuance and verification (SPEC §7.1)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from jwt import ExpiredSignatureError, InvalidTokenError

from ecommerce_customer_agent.auth.models import Principal, Role
from ecommerce_customer_agent.auth.personas import DemoPersonaDefinition
from ecommerce_customer_agent.config import Settings

DEMO_TOKEN_ISSUER = "eca-demo-auth"
JWT_ALGORITHM = "HS256"
_ALLOWED_ROLES: frozenset[str] = frozenset({"customer", "reviewer"})


class TokenError(Exception):
    """Structured authentication failure raised during token verification."""

    def __init__(self, *, code: str, reason: str) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason


@dataclass(frozen=True, slots=True)
class IssuedToken:
    """Result of issuing a short-lived signed demo token."""

    access_token: str
    expires_in: int
    expires_at: datetime
    principal: Principal


def issue_demo_token(
    persona: DemoPersonaDefinition,
    settings: Settings,
    *,
    now: datetime | None = None,
) -> IssuedToken:
    """Issue a signed HS256 JWT for a server-allowlisted demo persona."""
    if settings.app_env not in ("dev", "demo"):
        raise TokenError(
            code="demo_auth_disabled",
            reason="Demo token issuance is disabled outside dev/demo environments",
        )

    issued_at = now or datetime.now(UTC)
    ttl_seconds = settings.auth_token_ttl_seconds
    expires_at = issued_at + timedelta(seconds=ttl_seconds)

    payload: dict[str, Any] = {
        "sub": persona.user_id,
        "role": persona.role,
        "scope": persona.scope,
        "iss": DEMO_TOKEN_ISSUER,
        "iat": int(issued_at.timestamp()),
        "exp": int(expires_at.timestamp()),
        "jti": uuid.uuid4().hex,
    }
    encoded = jwt.encode(
        payload,
        settings.auth_token_secret.get_secret_value(),
        algorithm=JWT_ALGORITHM,
    )
    principal = Principal(
        user_id=persona.user_id,
        role=persona.role,
        scope=persona.scope,
    )
    return IssuedToken(
        access_token=encoded,
        expires_in=ttl_seconds,
        expires_at=expires_at,
        principal=principal,
    )


def verify_access_token(token: str, settings: Settings) -> Principal:
    """Verify a Bearer JWT and return a trusted ``Principal``."""
    if settings.app_env == "prod" and not settings.prod_auth_issuer:
        raise TokenError(
            code="auth_provider_not_configured",
            reason="Formal identity provider is not configured for production",
        )

    stripped = token.strip()
    if not stripped:
        raise TokenError(code="missing_token", reason="Bearer token is empty")

    try:
        decoded: dict[str, Any] = jwt.decode(
            stripped,
            settings.auth_token_secret.get_secret_value(),
            algorithms=[JWT_ALGORITHM],
            options={"require": ["sub", "role", "scope", "exp", "jti"]},
        )
    except ExpiredSignatureError as exc:
        raise TokenError(code="token_expired", reason="Access token has expired") from exc
    except InvalidTokenError as exc:
        raise TokenError(
            code="invalid_token", reason="Access token signature or format is invalid"
        ) from exc

    issuer = decoded.get("iss")
    if settings.app_env == "prod":
        if issuer == DEMO_TOKEN_ISSUER or issuer != settings.prod_auth_issuer:
            raise TokenError(
                code="invalid_token_issuer",
                reason="Token issuer is not trusted in production",
            )
    elif issuer != DEMO_TOKEN_ISSUER:
        raise TokenError(code="invalid_token_issuer", reason="Unexpected token issuer")

    sub = decoded.get("sub")
    role = decoded.get("role")
    scope = decoded.get("scope")
    jti = decoded.get("jti")

    if (
        not isinstance(sub, str)
        or not sub.strip()
        or not isinstance(role, str)
        or role not in _ALLOWED_ROLES
        or not isinstance(scope, str)
        or not scope.strip()
        or not isinstance(jti, str)
        or not jti.strip()
    ):
        raise TokenError(code="invalid_token_claims", reason="Required token claims are invalid")

    typed_role: Role = "customer" if role == "customer" else "reviewer"
    return Principal(user_id=sub, role=typed_role, scope=scope)
