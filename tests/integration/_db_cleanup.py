"""Shared PostgreSQL test database cleanup helper for M1-M3 integration tests."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

_ALL_DATA_TABLES: tuple[str, ...] = (
    "checkpoint_writes",
    "checkpoint_blobs",
    "checkpoints",
    "handoff_tickets",
    "approval_decisions",
    "approval_requests",
    "risk_assessments",
    "after_sales_tickets",
    "user_confirmations",
    "shipments",
    "thread_execution_leases",
    "audit_logs",
    "messages",
    "conversations",
    "order_items",
    "orders",
    "product_skus",
    "products",
    "users",
)


async def cleanup_m1_test_tables(migration_session: AsyncSession) -> None:
    """Safely truncate all existing business/checkpoint data tables without touching schema."""
    existing = set(
        (
            await migration_session.execute(
                text(
                    "SELECT tablename FROM pg_tables "
                    "WHERE schemaname = 'public' AND tablename = ANY(:tables)"
                ),
                {"tables": list(_ALL_DATA_TABLES)},
            )
        )
        .scalars()
        .all()
    )
    ordered = [table for table in _ALL_DATA_TABLES if table in existing]
    if not ordered:
        return
    table_list = ", ".join(ordered)
    await migration_session.execute(text(f"TRUNCATE TABLE {table_list} CASCADE"))
    await migration_session.commit()
