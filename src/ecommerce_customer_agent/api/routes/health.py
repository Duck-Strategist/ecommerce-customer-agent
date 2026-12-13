"""Health check endpoint (SPEC §7.1)."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.session import DatabaseManager
from ecommerce_customer_agent.rag.collection import RAGPlatform

router = APIRouter(tags=["health"])


class HealthComponents(BaseModel):
    """Component status map; disabled M2+/M4 services are explicitly marked."""

    postgres: Literal["ok", "unavailable"]
    qdrant: Literal["ok", "unavailable", "disabled"] = "disabled"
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
    """Probe required components: PostgreSQL always, plus Qdrant when RAG is enabled."""
    settings: Settings = request.app.state.settings
    db_manager: DatabaseManager = request.app.state.db
    pg_ok = await db_manager.check_health()

    qdrant_status: Literal["ok", "unavailable", "disabled"]
    if settings.rag_enabled:
        rag_platform: RAGPlatform | None = getattr(request.app.state, "rag", None)
        qdrant_ok = rag_platform is not None and await rag_platform.check_qdrant_health()
        qdrant_status = "ok" if qdrant_ok else "unavailable"
        all_ok = pg_ok and qdrant_ok
    else:
        qdrant_status = "disabled"
        all_ok = pg_ok

    payload = HealthResponse(
        status="ok" if all_ok else "degraded",
        components=HealthComponents(
            postgres="ok" if pg_ok else "unavailable",
            qdrant=qdrant_status,
        ),
    )
    http_status = status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=http_status, content=payload.model_dump())
