"""Demo identity listing and session issuance endpoints (SPEC §7.1).

Registered ONLY when ``APP_ENV in ("dev", "demo")``; completely omitted in ``prod``.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel

from ecommerce_customer_agent.auth.models import (
    DemoPersonaPublic,
    DemoSessionRequest,
    DemoSessionResponse,
)
from ecommerce_customer_agent.auth.personas import get_persona, list_public_personas
from ecommerce_customer_agent.auth.tokens import issue_demo_token
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.observability.context import generate_trace_id, get_trace_id
from ecommerce_customer_agent.observability.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/demo", tags=["demo-auth"])


class DemoPersonasResponse(BaseModel):
    """Sanitized allowlisted demo personas response."""

    personas: list[DemoPersonaPublic]


@router.get("/personas", response_model=DemoPersonasResponse)
async def get_demo_personas() -> DemoPersonasResponse:
    """Return server-side allowlisted synthetic personas with masked addresses."""
    return DemoPersonasResponse(personas=list_public_personas())


@router.post("/sessions", response_model=DemoSessionResponse)
async def create_demo_session(
    body: DemoSessionRequest,
    request: Request,
) -> DemoSessionResponse:
    """Issue a short-lived signed JWT for an allowlisted ``persona_id``."""
    settings: Settings = request.app.state.settings
    trace_id = get_trace_id() or generate_trace_id()

    persona = get_persona(body.persona_id)
    if persona is None:
        logger.warning(
            "demo_session_rejected_unknown_persona",
            persona_id=body.persona_id,
            trace_id=trace_id,
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "unknown_persona",
                "trace_id": trace_id,
                "retryable": False,
            },
        )

    issued = issue_demo_token(persona, settings)
    logger.info(
        "demo_session_issued",
        persona_id=persona.persona_id,
        user_id=persona.user_id,
        role=persona.role,
        scope=persona.scope,
        trace_id=trace_id,
    )
    return DemoSessionResponse(
        access_token=issued.access_token,
        expires_in=issued.expires_in,
        expires_at=issued.expires_at,
        principal=issued.principal,
    )
