"""Versioned initialization, role grants, and safe rollback for LangGraph checkpoint tables."""

from __future__ import annotations

import re

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection, sql
from psycopg.rows import dict_row

from ecommerce_customer_agent.config import Settings, normalize_database_url

CHECKPOINT_TABLES: tuple[str, ...] = (
    "checkpoint_writes",
    "checkpoint_blobs",
    "checkpoints",
    "checkpoint_migrations",
)

_PG_IDENTIFIER_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


def to_psycopg_conninfo(url: str) -> str:
    """Convert a SQLAlchemy PostgreSQL URL into a native psycopg 3 conninfo string."""
    normalized = normalize_database_url(url)
    if normalized.startswith("postgresql+psycopg://"):
        return "postgresql://" + normalized.removeprefix("postgresql+psycopg://")
    return normalized


async def setup_checkpoint_tables(
    migration_url: str,
    *,
    app_role: str | None = None,
) -> int:
    """Initialize LangGraph checkpoint tables via migration role and grant app role permissions.

    Returns the latest applied checkpoint migration version integer.
    """
    role_name = app_role if app_role is not None else Settings().db_app_role
    if not _PG_IDENTIFIER_RE.match(role_name):
        raise ValueError(f"Invalid PostgreSQL role identifier: {role_name!r}")

    conninfo = to_psycopg_conninfo(migration_url)
    async with await AsyncConnection.connect(
        conninfo,
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
    ) as conn:
        saver = AsyncPostgresSaver(conn)
        await saver.setup()

        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role_name,))
            role_exists = (await cur.fetchone()) is not None

            for table_name in CHECKPOINT_TABLES:
                await cur.execute(
                    sql.SQL("REVOKE ALL ON TABLE {} FROM PUBLIC").format(sql.Identifier(table_name))
                )
                if role_exists:
                    await cur.execute(
                        sql.SQL("REVOKE ALL ON TABLE {} FROM {}").format(
                            sql.Identifier(table_name),
                            sql.Identifier(role_name),
                        )
                    )
                    if table_name == "checkpoint_migrations":
                        grant_stmt = sql.SQL("GRANT SELECT ON TABLE {} TO {}").format(
                            sql.Identifier(table_name),
                            sql.Identifier(role_name),
                        )
                    else:
                        grant_stmt = sql.SQL(
                            "GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE {} TO {}"
                        ).format(
                            sql.Identifier(table_name),
                            sql.Identifier(role_name),
                        )
                    await cur.execute(grant_stmt)

            await cur.execute("SELECT v FROM checkpoint_migrations ORDER BY v DESC LIMIT 1")
            row = await cur.fetchone()
            return int(row["v"]) if row is not None else -1


async def teardown_checkpoint_tables(migration_url: str) -> None:
    """Drop ONLY LangGraph checkpoint tables; never touches any business table."""
    conninfo = to_psycopg_conninfo(migration_url)
    async with (
        await AsyncConnection.connect(
            conninfo,
            autocommit=True,
            prepare_threshold=0,
            row_factory=dict_row,
        ) as conn,
        conn.cursor() as cur,
    ):
        for table_name in CHECKPOINT_TABLES:
            await cur.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(table_name)))


async def get_checkpoint_schema_version(url: str) -> int | None:
    """Return latest applied checkpoint migration version, or None if not initialized."""
    conninfo = to_psycopg_conninfo(url)
    async with (
        await AsyncConnection.connect(
            conninfo,
            autocommit=True,
            prepare_threshold=0,
            row_factory=dict_row,
        ) as conn,
        conn.cursor(row_factory=dict_row) as cur,
    ):
        await cur.execute("SELECT to_regclass('public.checkpoint_migrations') AS reg")
        reg_row = await cur.fetchone()
        if reg_row is None or reg_row["reg"] is None:
            return None
        await cur.execute("SELECT v FROM checkpoint_migrations ORDER BY v DESC LIMIT 1")
        row = await cur.fetchone()
        return int(row["v"]) if row is not None else None
