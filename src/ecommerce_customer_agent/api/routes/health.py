"""Health check endpoint (SPEC §7.1)."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ecommerce_customer_agent.db.session import DatabaseManager

router = APIRouter(tags=["health"])


class HealthComponents(BaseModel):
    """Component status map; disabled M2+/M4 services are explicitly marked."""

    postgres: Literal["ok", "unavailable"]
    qdrant: Literal["disabled"] = "disabled"
    langfuse: Literal["disabled"] = "disabled"


class HealthResponse(BaseModel):
    """Public healthz payload without connection strings or raw errors."""

    status: Literal["ok", "degraded"]
    components: HealthComponents


@router.get(
    "/healthz",
    response_model=HealthResponse,
    responses={
        status.HTTP_200_OK: {"model": HealthResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": HealthResponse},
    },
)
async def healthz(request: Request) -> JSONResponse:
    """Probe PostgreSQL availability; M2+/M4 components remain disabled in M1."""
    db_manager: DatabaseManager = request.app.state.db
    pg_ok = await db_manager.check_health()

    payload = HealthResponse(
        status="ok" if pg_ok else "degraded",
        components=HealthComponents(
            postgres="ok" if pg_ok else "unavailable",
        ),
    )
    http_status = status.HTTP_200_OK if pg_ok else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=http_status, content=payload.model_dump())
