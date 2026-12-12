"""Unit tests for GET /healthz contract (SPEC §7.1)."""

from __future__ import annotations

import httpx

from ecommerce_customer_agent.api.app import create_app
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.session import DatabaseManager


class _FakeDB(DatabaseManager):
    def __init__(self, settings: Settings, *, healthy: bool) -> None:
        super().__init__(settings)
        self._healthy = healthy

    async def check_health(self) -> bool:
        return self._healthy

    async def dispose(self) -> None:
        return None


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
