"""Shared pytest fixtures for unit and real-PostgreSQL integration tests."""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import AsyncIterator
from urllib.parse import urlparse

import pytest
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ecommerce_customer_agent.config import Settings, normalize_database_url
from ecommerce_customer_agent.db.session import (
    create_async_db_engine,
    create_session_factory,
)

DEFAULT_TEST_APP_DB_URL = (
    "postgresql+psycopg://eca_app:eca_app_dev_password@localhost:5432/ecommerce_agent_test"
)
DEFAULT_TEST_MIGRATION_DB_URL = (
    "postgresql+psycopg://eca:eca_dev_password@localhost:5432/ecommerce_agent_test"
)

if sys.platform == "win32":
    # psycopg 3 async requires SelectorEventLoop on Windows.
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def _assert_test_database_url(url: str) -> str:
    normalized = normalize_database_url(url)
    parsed = urlparse(normalized)
    db_name = parsed.path.lstrip("/")
    if not db_name.endswith("_test"):
        raise RuntimeError(
            f"Refusing to run integration tests against non-test database: {db_name!r}"
        )
    return normalized


@pytest.fixture(scope="session")
def test_app_database_url() -> str:
    """Return normalized application-role URL for the dedicated test database."""
    raw = os.environ.get("TEST_DATABASE_URL", DEFAULT_TEST_APP_DB_URL)
    return _assert_test_database_url(raw)


@pytest.fixture(scope="session")
def test_migration_database_url() -> str:
    """Return normalized migration-role URL for the dedicated test database."""
    raw = os.environ.get("TEST_MIGRATION_DATABASE_URL", DEFAULT_TEST_MIGRATION_DB_URL)
    return _assert_test_database_url(raw)


@pytest.fixture
def test_settings(
    test_app_database_url: str,
    test_migration_database_url: str,
) -> Settings:
    """Settings bound to the isolated test PostgreSQL database."""
    return Settings(
        app_env="dev",
        log_level="INFO",
        database_url=SecretStr(test_app_database_url),
        migration_database_url=SecretStr(test_migration_database_url),
    )


@pytest.fixture
async def app_db_engine(test_settings: Settings) -> AsyncIterator[AsyncEngine]:
    """Async SQLAlchemy engine using the restricted application role."""
    engine = create_async_db_engine(test_settings, use_migration_url=False)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
async def migration_db_engine(test_settings: Settings) -> AsyncIterator[AsyncEngine]:
    """Async SQLAlchemy engine using the migration/owner role."""
    engine = create_async_db_engine(test_settings, use_migration_url=True)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
async def app_db_session(app_db_engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    """AsyncSession bound to the restricted application role."""
    factory = create_session_factory(app_db_engine)
    async with factory() as session:
        yield session


@pytest.fixture
async def migration_db_session(
    migration_db_engine: AsyncEngine,
) -> AsyncIterator[AsyncSession]:
    """AsyncSession bound to the migration/owner role."""
    factory = create_session_factory(migration_db_engine)
    async with factory() as session:
        yield session
