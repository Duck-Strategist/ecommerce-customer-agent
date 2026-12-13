"""FastAPI application factory and lifecycle management."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from ecommerce_customer_agent import __version__
from ecommerce_customer_agent.api.middleware import TraceAndLoggingMiddleware
from ecommerce_customer_agent.api.routes.chat import router as chat_router
from ecommerce_customer_agent.api.routes.conversations import router as conversations_router
from ecommerce_customer_agent.api.routes.demo_auth import router as demo_auth_router
from ecommerce_customer_agent.api.routes.health import router as health_router
from ecommerce_customer_agent.api.routes.orders import router as orders_router
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.session import DatabaseManager
from ecommerce_customer_agent.graph.checkpoint_schema import to_psycopg_conninfo
from ecommerce_customer_agent.observability.context import generate_trace_id, get_trace_id
from ecommerce_customer_agent.observability.logging import configure_logging, get_logger
from ecommerce_customer_agent.rag.collection import RAGPlatform

logger = get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    db_manager: DatabaseManager | None = None,
    rag_platform: RAGPlatform | None = None,
    configure_log: bool = True,
) -> FastAPI:
    """Create and wire the FastAPI application instance."""
    resolved_settings = settings or Settings()
    if configure_log:
        configure_logging(resolved_settings.log_level)

    manager = db_manager or DatabaseManager(resolved_settings)
    checkpoint_pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        conninfo=to_psycopg_conninfo(resolved_settings.sqlalchemy_database_url),
        min_size=0,
        max_size=max(2, resolved_settings.db_pool_size),
        open=False,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await checkpoint_pool.open(wait=False)
        owns_rag = False
        if resolved_settings.rag_enabled:
            if rag_platform is not None:
                app.state.rag = rag_platform
            else:
                app.state.rag = RAGPlatform.from_settings(resolved_settings)
                owns_rag = True
        else:
            app.state.rag = None

        logger.info(
            "application_startup",
            app_env=resolved_settings.app_env,
            rag_enabled=resolved_settings.rag_enabled,
            version=__version__,
        )
        try:
            yield
        finally:
            if owns_rag and getattr(app.state, "rag", None) is not None:
                try:
                    await app.state.rag.aclose()
                except Exception as exc:
                    logger.warning("rag_platform_shutdown_error", error=exc)
                finally:
                    app.state.rag = None
            shared_llm = getattr(app.state, "_shared_llm_client", None)
            if shared_llm is not None and hasattr(shared_llm, "aclose"):
                await shared_llm.aclose()
                app.state._shared_llm_client = None
            await checkpoint_pool.close()
            await manager.dispose()
            logger.info("application_shutdown")

    app = FastAPI(
        title="Ecommerce Customer Agent API",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.db = manager
    app.state.checkpoint_pool = checkpoint_pool
    app.state.rag = rag_platform if resolved_settings.rag_enabled else None
    app.state._shared_llm_client = None

    app.add_middleware(TraceAndLoggingMiddleware)
    app.include_router(health_router)
    app.include_router(orders_router)
    app.include_router(conversations_router)
    app.include_router(chat_router)
    if resolved_settings.app_env in ("dev", "demo"):
        app.include_router(demo_auth_router)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        trace_id = get_trace_id() or generate_trace_id()
        logger.error(
            "unhandled_application_exception",
            path=request.url.path,
            trace_id=trace_id,
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "code": "internal_error",
                "trace_id": trace_id,
                "retryable": False,
            },
        )

    return app
