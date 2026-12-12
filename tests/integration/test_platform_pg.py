"""Real PostgreSQL 16 integration tests for PR-01 (SPEC §5.1, §7.1, §8.3)."""

from __future__ import annotations

import uuid

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError, ProgrammingError
from sqlalchemy.ext.asyncio import AsyncSession

from ecommerce_customer_agent.api.app import create_app
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.audit_log import AuditLog


async def test_healthz_against_real_postgres(test_settings: Settings) -> None:
    app = create_app(test_settings, configure_log=False)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/healthz")

    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "components": {
            "postgres": "ok",
            "qdrant": "disabled",
            "langfuse": "disabled",
        },
    }


async def test_healthz_returns_503_for_unreachable_postgres() -> None:
    unreachable_pwd = "secret_unreachable_pwd_123"
    bad_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=SecretStr(
            f"postgresql+psycopg://eca_app:{unreachable_pwd}@127.0.0.1:1/ecommerce_agent_test"
        ),
        db_healthcheck_timeout=1.0,
    )
    app = create_app(bad_settings, configure_log=False)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/healthz")

    assert resp.status_code == 503
    assert resp.json()["status"] == "degraded"
    assert resp.json()["components"]["postgres"] == "unavailable"
    assert unreachable_pwd not in resp.text
    assert "postgresql" not in resp.text.lower()


async def test_audit_logs_jsonb_indexes_and_append_only_role(
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
) -> None:
    audit_id = f"aud_{uuid.uuid4().hex[:16]}"
    trace_id = f"tr_{uuid.uuid4().hex[:16]}"
    detail_payload = {
        "stage": "bootstrap_check",
        "nested": {"masked_phone": "138****5678", "count": 1},
    }

    try:
        # 1. Application role can INSERT and SELECT JSONB audit rows.
        row = AuditLog(
            audit_id=audit_id,
            actor_type="system",
            actor_id="platform-bootstrap",
            action="health_probe",
            resource_type="platform",
            resource_id="pg16",
            trace_id=trace_id,
            detail=detail_payload,
        )
        app_db_session.add(row)
        await app_db_session.commit()

        fetched = (
            await app_db_session.execute(
                select(AuditLog).where(
                    AuditLog.audit_id == audit_id,
                    AuditLog.detail["stage"].astext == "bootstrap_check",
                )
            )
        ).scalar_one()
        assert fetched.trace_id == trace_id
        assert fetched.detail == detail_payload
        assert fetched.created_at.tzinfo is not None

        # 2. Required PostgreSQL indexes exist.
        index_rows = (
            (
                await migration_db_session.execute(
                    text(
                        "SELECT indexname FROM pg_indexes "
                        "WHERE schemaname = 'public' AND tablename = 'audit_logs'"
                    )
                )
            )
            .scalars()
            .all()
        )
        assert "idx_audit_logs_resource_created" in index_rows
        assert "idx_audit_logs_trace_id" in index_rows

        # 3. Application role MUST NOT UPDATE, DELETE, or TRUNCATE audit_logs.
        with pytest.raises(ProgrammingError):
            await app_db_session.execute(
                text("UPDATE audit_logs SET action = 'tampered' WHERE audit_id = :aid"),
                {"aid": audit_id},
            )
        await app_db_session.rollback()

        with pytest.raises(ProgrammingError):
            await app_db_session.execute(
                text("DELETE FROM audit_logs WHERE audit_id = :aid"),
                {"aid": audit_id},
            )
        await app_db_session.rollback()

        with pytest.raises(ProgrammingError):
            await app_db_session.execute(text("TRUNCATE TABLE audit_logs"))
        await app_db_session.rollback()

        # 4. actor_type check constraint rejects invalid values.
        app_db_session.add(
            AuditLog(
                audit_id=f"aud_bad_{uuid.uuid4().hex[:12]}",
                actor_type="anonymous",
                actor_id="x",
                action="bad",
                resource_type="platform",
                resource_id="pg16",
                trace_id=trace_id,
                detail={},
            )
        )
        with pytest.raises(IntegrityError):
            await app_db_session.commit()
        await app_db_session.rollback()
    finally:
        # Clean up test row using the migration/owner role.
        await migration_db_session.execute(
            text("DELETE FROM audit_logs WHERE audit_id = :aid"),
            {"aid": audit_id},
        )
        await migration_db_session.commit()
