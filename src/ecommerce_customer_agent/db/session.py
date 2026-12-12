"""Async SQLAlchemy engine, session factory, and health probe."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.observability.logging import get_logger

logger = get_logger(__name__)


def create_async_db_engine(settings: Settings, *, use_migration_url: bool = False) -> AsyncEngine:
    """Create a pooled SQLAlchemy async engine backed by psycopg 3."""
    url = (
        settings.sqlalchemy_migration_database_url
        if use_migration_url
        else settings.sqlalchemy_database_url
    )
    return create_async_engine(
        url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=settings.db_pool_timeout,
        pool_pre_ping=True,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async session factory bound to the given engine."""
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


class DatabaseManager:
    """Lifecycle-managed database engine and session provider for FastAPI."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._engine: AsyncEngine | None = None
        self._session_factory: async_sessionmaker[AsyncSession] | None = None

    @property
    def engine(self) -> AsyncEngine:
        if self._engine is None:
            self._engine = create_async_db_engine(self._settings)
        return self._engine

    @property
    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        if self._session_factory is None:
            self._session_factory = create_session_factory(self.engine)
        return self._session_factory

    async def get_session(self) -> AsyncIterator[AsyncSession]:
        """Yield a managed AsyncSession."""
        async with self.session_factory() as session:
            yield session

    async def check_health(self) -> bool:
        """Probe PostgreSQL connectivity with a bounded timeout."""
        try:
            async with asyncio.timeout(self._settings.db_healthcheck_timeout):
                async with self.engine.connect() as conn:
                    await conn.execute(text("SELECT 1"))
            return True
        except Exception as exc:
            logger.warning(
                "postgres_healthcheck_failed",
                error_type=type(exc).__name__,
                error=str(exc),
            )
            return False

    async def dispose(self) -> None:
        """Close pooled connections cleanly on application shutdown."""
        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None
            self._session_factory = None
