"""Unit tests for GET /healthz contract and RAG lifespan wiring (SPEC §7.1)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import SecretStr

from ecommerce_customer_agent.api.app import create_app
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.session import DatabaseManager
from ecommerce_customer_agent.rag.collection import RAGPlatform


class _FakeDB(DatabaseManager):
    def __init__(self, settings: Settings, *, healthy: bool) -> None:
        super().__init__(settings)
        self._healthy = healthy

    async def check_health(self) -> bool:
        return self._healthy

    async def dispose(self) -> None:
        return None


class _FakeRAGPlatform:
    def __init__(self, *, healthy: bool) -> None:
        self._healthy = healthy
        self.closed = False

    async def check_qdrant_health(self) -> bool:
        return self._healthy

    async def aclose(self) -> None:
        self.closed = True


async def test_healthz_returns_200_when_postgres_ok() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    app = create_app(settings, db_manager=_FakeDB(settings, healthy=True), configure_log=False)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/healthz")

    assert resp.status_code == 200
    assert resp.headers.get("x-trace-id")
    assert resp.json() == {
        "status": "ok",
        "components": {
            "postgres": "ok",
            "qdrant": "disabled",
            "langfuse": "disabled",
        },
    }


async def test_healthz_returns_503_without_leaking_credentials_when_postgres_down() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    app = create_app(settings, db_manager=_FakeDB(settings, healthy=False), configure_log=False)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/healthz")

    assert resp.status_code == 503
    assert resp.json() == {
        "status": "degraded",
        "components": {
            "postgres": "unavailable",
            "qdrant": "disabled",
            "langfuse": "disabled",
        },
    }
    assert "postgresql" not in resp.text.lower()
    assert "password" not in resp.text.lower()


async def test_healthz_returns_200_when_rag_enabled_and_qdrant_ok() -> None:
    settings = Settings(_env_file=None, rag_enabled=True)  # type: ignore[call-arg]
    fake_rag: Any = _FakeRAGPlatform(healthy=True)
    app = create_app(
        settings,
        db_manager=_FakeDB(settings, healthy=True),
        rag_platform=fake_rag,
        configure_log=False,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/healthz")

    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "components": {
            "postgres": "ok",
            "qdrant": "ok",
            "langfuse": "disabled",
        },
    }


async def test_healthz_returns_503_when_rag_enabled_and_qdrant_unavailable() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        rag_enabled=True,
        qdrant_url="http://secret-qdrant-host:6333",
        qdrant_api_key=SecretStr("qdrant-secret-key-999"),
    )
    fake_rag: Any = _FakeRAGPlatform(healthy=False)
    app = create_app(
        settings,
        db_manager=_FakeDB(settings, healthy=True),
        rag_platform=fake_rag,
        configure_log=False,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/healthz")

    assert resp.status_code == 503
    assert resp.json() == {
        "status": "degraded",
        "components": {
            "postgres": "ok",
            "qdrant": "unavailable",
            "langfuse": "disabled",
        },
    }
    assert "secret-qdrant-host" not in resp.text
    assert "qdrant-secret-key-999" not in resp.text


async def test_lifespan_does_not_create_rag_platform_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory_called = False

    def _fail_if_called(settings: Settings) -> RAGPlatform:
        nonlocal factory_called
        factory_called = True
        raise AssertionError("RAGPlatform.from_settings must not be called when rag_enabled=False")

    monkeypatch.setattr(RAGPlatform, "from_settings", staticmethod(_fail_if_called))
    settings = Settings(_env_file=None, rag_enabled=False)  # type: ignore[call-arg]
    app = create_app(settings, db_manager=_FakeDB(settings, healthy=True), configure_log=False)
    app.state.checkpoint_pool.open = AsyncMock()
    app.state.checkpoint_pool.close = AsyncMock()

    async with app.router.lifespan_context(app):
        assert app.state.rag is None
        assert factory_called is False


async def test_lifespan_creates_and_closes_rag_platform_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _FakeRAGPlatform(healthy=True)
    monkeypatch.setattr(RAGPlatform, "from_settings", staticmethod(lambda _s: created))

    settings = Settings(_env_file=None, rag_enabled=True)  # type: ignore[call-arg]
    app = create_app(settings, db_manager=_FakeDB(settings, healthy=True), configure_log=False)
    app.state.checkpoint_pool.open = AsyncMock()
    app.state.checkpoint_pool.close = AsyncMock()

    async with app.router.lifespan_context(app):
        assert app.state.rag is created
        assert created.closed is False

    assert created.closed is True
    assert app.state.rag is None


async def test_lifespan_shutdown_disposes_db_and_checkpoint_even_if_rag_aclose_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FailingCloseRAGPlatform(_FakeRAGPlatform):
        async def aclose(self) -> None:
            raise RuntimeError("qdrant close failure")

    class _TrackingDB(_FakeDB):
        def __init__(self, settings: Settings) -> None:
            super().__init__(settings, healthy=True)
            self.disposed = False

        async def dispose(self) -> None:
            self.disposed = True

    failing_rag = _FailingCloseRAGPlatform(healthy=True)
    monkeypatch.setattr(RAGPlatform, "from_settings", staticmethod(lambda _s: failing_rag))

    settings = Settings(_env_file=None, rag_enabled=True)  # type: ignore[call-arg]
    tracking_db = _TrackingDB(settings)
    app = create_app(settings, db_manager=tracking_db, configure_log=False)
    app.state.checkpoint_pool.open = AsyncMock()
    checkpoint_close = AsyncMock()
    app.state.checkpoint_pool.close = checkpoint_close

    async with app.router.lifespan_context(app):
        assert app.state.rag is failing_rag

    assert app.state.rag is None
    checkpoint_close.assert_awaited_once()
    assert tracking_db.disposed is True
