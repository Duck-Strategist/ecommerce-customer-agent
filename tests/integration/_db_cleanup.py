"""Shared PostgreSQL test database cleanup helper for M1 integration tests."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

_M1_DATA_TABLES: tuple[str, ...] = (
    "checkpoint_writes",
    "checkpoint_blobs",
    "checkpoints",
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
    """Safely truncate all existing M1 data tables without touching schema/migration tables."""
    existing = set(
        (
            await migration_session.execute(
                text(
                    "SELECT tablename FROM pg_tables "
                    "WHERE schemaname = 'public' AND tablename = ANY(:tables)"
                ),
                {"tables": list(_M1_DATA_TABLES)},
            )
        )
        .scalars()
        .all()
    )
    ordered = [table for table in _M1_DATA_TABLES if table in existing]
    if not ordered:
        return
    table_list = ", ".join(ordered)
    await migration_session.execute(text(f"TRUNCATE TABLE {table_list} CASCADE"))
    await migration_session.commit()
