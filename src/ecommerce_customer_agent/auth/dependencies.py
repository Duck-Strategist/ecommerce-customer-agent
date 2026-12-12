"""FastAPI authentication and role-isolation dependencies (SPEC §7.1)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from ecommerce_customer_agent.auth.models import Principal, Role
from ecommerce_customer_agent.auth.tokens import TokenError, verify_access_token
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.observability.context import generate_trace_id, get_trace_id
from ecommerce_customer_agent.observability.logging import get_logger

logger = get_logger(__name__)


def _auth_error(status_code: int, code: str, trace_id: str) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={
            "code": code,
            "trace_id": trace_id,
            "retryable": False,
        },
    )


def get_current_principal(request: Request) -> Principal:
    """Verify Authorization Bearer token and return a trusted Principal."""
    settings: Settings = request.app.state.settings
    trace_id = get_trace_id() or generate_trace_id()

    if settings.app_env == "prod" and not settings.prod_auth_issuer:
        logger.warning(
            "auth_rejected_prod_unconfigured",
            path=request.url.path,
            trace_id=trace_id,
        )
        raise _auth_error(
            status.HTTP_401_UNAUTHORIZED,
            "auth_provider_not_configured",
            trace_id,
        )

    auth_header = request.headers.get("authorization")
    if not auth_header:
        logger.warning(
            "auth_failed",
            code="missing_token",
            path=request.url.path,
            trace_id=trace_id,
        )
        raise _auth_error(status.HTTP_401_UNAUTHORIZED, "missing_token", trace_id)

    scheme, _, raw_token = auth_header.partition(" ")
    if scheme.lower() != "bearer" or not raw_token.strip():
        logger.warning(
            "auth_failed",
            code="invalid_authorization_header",
            path=request.url.path,
            authorization=auth_header,
            trace_id=trace_id,
        )
        raise _auth_error(
            status.HTTP_401_UNAUTHORIZED,
            "invalid_authorization_header",
            trace_id,
        )

    try:
        return verify_access_token(raw_token, settings)
    except TokenError as exc:
        logger.warning(
            "auth_failed",
            code=exc.code,
            reason=exc.reason,
            path=request.url.path,
            authorization=auth_header,
            trace_id=trace_id,
        )
        raise _auth_error(status.HTTP_401_UNAUTHORIZED, exc.code, trace_id) from exc


def require_role(required_role: Role) -> Callable[[Principal], Principal]:
    """Build a FastAPI dependency enforcing strict role isolation."""

    def _dependency(
        principal: Annotated[Principal, Depends(get_current_principal)],
    ) -> Principal:
        if principal.role != required_role:
            trace_id = get_trace_id() or generate_trace_id()
            logger.warning(
                "auth_forbidden",
                actor_id=principal.user_id,
                actor_role=principal.role,
                required_role=required_role,
                trace_id=trace_id,
            )
            raise _auth_error(status.HTTP_403_FORBIDDEN, "forbidden", trace_id)
        return principal

    return _dependency


require_customer = require_role("customer")
require_reviewer = require_role("reviewer")
