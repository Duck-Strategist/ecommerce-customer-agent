"""Shared pytest fixtures for unit and real-PostgreSQL integration tests."""

from __future__ import annotations

import asyncio
import os
import sys
import uuid
from collections.abc import AsyncIterator
from urllib.parse import urlparse

import pytest
from pydantic import SecretStr
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ecommerce_customer_agent.config import Settings, normalize_database_url
from ecommerce_customer_agent.db.session import (
    create_async_db_engine,
    create_session_factory,
)
from ecommerce_customer_agent.rag.collection import QdrantCollectionManager, VectorSpaceBinding

DEFAULT_TEST_APP_DB_URL = (
    "postgresql+psycopg://eca_app:eca_app_dev_password@localhost:5432/ecommerce_agent_test"
)
DEFAULT_TEST_MIGRATION_DB_URL = (
    "postgresql+psycopg://eca:eca_dev_password@localhost:5432/ecommerce_agent_test"
)
DEFAULT_TEST_QDRANT_URL = "http://localhost:6333"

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


@pytest.fixture(scope="session")
def test_qdrant_url() -> str:
    """Return URL for the local Qdrant instance used in Tier 1 integration tests."""
    return os.environ.get("TEST_QDRANT_URL", DEFAULT_TEST_QDRANT_URL)


@pytest.fixture
async def qdrant_test_client(test_qdrant_url: str) -> AsyncIterator[AsyncQdrantClient]:
    """Async Qdrant client for isolated integration tests."""
    client = AsyncQdrantClient(url=test_qdrant_url, timeout=5, check_compatibility=False)
    try:
        yield client
    finally:
        await client.close()


@pytest.fixture
async def isolated_qdrant_collection(
    qdrant_test_client: AsyncQdrantClient,
) -> AsyncIterator[QdrantCollectionManager]:
    """Create and clean up an isolated Qdrant collection bound to the default vector space."""
    binding = VectorSpaceBinding(
        embedding_provider="dashscope",
        embedding_model="qwen3.7-text-embedding-flash",
        vector_dim=1024,
        sparse_encoder_version="zh-3c-crc32-v1",
    )
    namespace = uuid.uuid4().hex[:10]
    collection_name = binding.build_collection_name("eca_kb_test", test_namespace=namespace)
    manager = QdrantCollectionManager(
        qdrant_test_client,
        binding,
        collection_prefix="eca_kb_test",
        collection_name=collection_name,
        healthcheck_timeout=3.0,
    )
    await manager.create_collection()
    try:
        yield manager
    finally:
        if await qdrant_test_client.collection_exists(collection_name=collection_name):
            await qdrant_test_client.delete_collection(collection_name=collection_name)
