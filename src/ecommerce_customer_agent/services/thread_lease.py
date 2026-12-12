"""Cross-process thread execution lease manager and fencing helpers (SPEC §6.2)."""

from __future__ import annotations

import asyncio
import contextlib
import os
import secrets
import socket
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ecommerce_customer_agent.db.models.audit_log import AuditLog
from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.observability.masking import mask_value

logger = get_logger(__name__)

LeaseOperationType = Literal[
    "chat",
    "approval_resume",
    "compensation_resume",
    "reconcile",
]

DEFAULT_LEASE_TTL_SECONDS = 60.0
DEFAULT_LEASE_RENEW_INTERVAL_SECONDS = 20.0


class LeaseError(Exception):
    """Base error for thread execution lease operations."""


class ThreadBusyError(LeaseError):
    """Raised when another active execution already holds the thread lease."""

    def __init__(self, thread_id: str) -> None:
        super().__init__(f"Thread {thread_id} is currently busy")
        self.thread_id = thread_id
        self.code = "thread_busy"


class LeaseLostError(LeaseError):
    """Raised when a fencing check or heartbeat discovers lease loss."""

    def __init__(self, thread_id: str, reason: str = "lease_lost") -> None:
        super().__init__(f"Execution lease lost for thread {thread_id}: {reason}")
        self.thread_id = thread_id
        self.reason = reason
        self.code = "lease_lost"


@dataclass(frozen=True, slots=True)
class ThreadLease:
    """Immutable handle representing an acquired thread execution lease."""

    thread_id: str
    lease_owner: str
    lease_token: str
    operation_type: LeaseOperationType
    lease_expires_at: datetime


def default_lease_owner() -> str:
    """Generate a diagnostic owner identifier for the current process."""
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"


def generate_lease_token() -> str:
    """Generate a fresh random fencing token for every lease claim."""
    return secrets.token_hex(24)


async def assert_lease_held_in_tx(session: AsyncSession, lease: ThreadLease) -> None:
    """Lock and verify the thread lease row inside the caller's active transaction.

    Uses PostgreSQL ``clock_timestamp()`` exclusively as the authoritative clock.
    Raises ``LeaseLostError`` if the row is missing, token mismatches, or expired.
    """
    result = await session.execute(
        text(
            """
            SELECT lease_token, (lease_expires_at > clock_timestamp()) AS is_valid
            FROM thread_execution_leases
            WHERE thread_id = :thread_id
            FOR UPDATE
            """
        ),
        {"thread_id": lease.thread_id},
    )
    row = result.first()
    if row is None:
        raise LeaseLostError(lease.thread_id, "lease_row_missing")
    stored_token, is_valid = row[0], bool(row[1])
    if stored_token != lease.lease_token:
        raise LeaseLostError(lease.thread_id, "lease_token_mismatch")
    if not is_valid:
        raise LeaseLostError(lease.thread_id, "lease_expired")


async def append_fenced_audit_log(
    session: AsyncSession,
    lease: ThreadLease,
    *,
    actor_type: Literal["user", "reviewer", "system", "agent"],
    actor_id: str,
    action: str,
    resource_type: str,
    resource_id: str,
    trace_id: str,
    detail: dict[str, Any] | None = None,
) -> AuditLog:
    """Write a masked audit row inside the caller's transaction after fencing the lease."""
    await assert_lease_held_in_tx(session, lease)
    masked_detail = mask_value(detail or {})
    entry = AuditLog(
        audit_id=f"aud_{uuid.uuid4().hex[:24]}",
        actor_type=actor_type,
        actor_id=actor_id,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        trace_id=trace_id,
        detail=masked_detail if isinstance(masked_detail, dict) else {"value": masked_detail},
    )
    session.add(entry)
    await session.flush()
    return entry


class ThreadLeaseManager:
    """PostgreSQL-backed cross-process thread lease coordinator (SPEC §6.2)."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS,
        renew_interval_seconds: float = DEFAULT_LEASE_RENEW_INTERVAL_SECONDS,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if renew_interval_seconds <= 0:
            raise ValueError("renew_interval_seconds must be positive")
        self._session_factory = session_factory
        self.ttl_seconds = ttl_seconds
        self.renew_interval_seconds = renew_interval_seconds

    async def acquire(
        self,
        thread_id: str,
        *,
        owner: str | None = None,
        operation_type: LeaseOperationType = "chat",
        ttl_seconds: float | None = None,
    ) -> ThreadLease | None:
        """Atomically acquire or take over an expired lease using PG ``clock_timestamp()``."""
        resolved_owner = owner or default_lease_owner()
        resolved_ttl = ttl_seconds if ttl_seconds is not None else self.ttl_seconds
        new_token = generate_lease_token()

        async with self._session_factory() as session:
            result = await session.execute(
                text(
                    """
                    INSERT INTO thread_execution_leases (
                        thread_id,
                        lease_owner,
                        lease_token,
                        operation_type,
                        acquired_at,
                        heartbeat_at,
                        lease_expires_at
                    ) VALUES (
                        :thread_id,
                        :lease_owner,
                        :lease_token,
                        :operation_type,
                        clock_timestamp(),
                        clock_timestamp(),
                        clock_timestamp() + (:ttl_seconds * INTERVAL '1 second')
                    )
                    ON CONFLICT (thread_id) DO UPDATE
                    SET lease_owner = EXCLUDED.lease_owner,
                        lease_token = EXCLUDED.lease_token,
                        operation_type = EXCLUDED.operation_type,
                        acquired_at = clock_timestamp(),
                        heartbeat_at = clock_timestamp(),
                        lease_expires_at = clock_timestamp() + (:ttl_seconds * INTERVAL '1 second')
                    WHERE thread_execution_leases.lease_expires_at <= clock_timestamp()
                    RETURNING lease_token, lease_expires_at
                    """
                ),
                {
                    "thread_id": thread_id,
                    "lease_owner": resolved_owner,
                    "lease_token": new_token,
                    "operation_type": operation_type,
                    "ttl_seconds": resolved_ttl,
                },
            )
            row = result.first()
            await session.commit()

        if row is None:
            return None

        return ThreadLease(
            thread_id=thread_id,
            lease_owner=resolved_owner,
            lease_token=str(row[0]),
            operation_type=operation_type,
            lease_expires_at=row[1],
        )

    async def renew(
        self,
        lease: ThreadLease,
        *,
        ttl_seconds: float | None = None,
    ) -> ThreadLease | None:
        """Conditionally extend an unexpired lease matching ``lease_token``."""
        resolved_ttl = ttl_seconds if ttl_seconds is not None else self.ttl_seconds
        async with self._session_factory() as session:
            result = await session.execute(
                text(
                    """
                    UPDATE thread_execution_leases
                    SET heartbeat_at = clock_timestamp(),
                        lease_expires_at = clock_timestamp() + (:ttl_seconds * INTERVAL '1 second')
                    WHERE thread_id = :thread_id
                      AND lease_token = :lease_token
                      AND lease_expires_at > clock_timestamp()
                    RETURNING lease_expires_at
                    """
                ),
                {
                    "thread_id": lease.thread_id,
                    "lease_token": lease.lease_token,
                    "ttl_seconds": resolved_ttl,
                },
            )
            row = result.first()
            await session.commit()

        if row is None:
            return None

        return ThreadLease(
            thread_id=lease.thread_id,
            lease_owner=lease.lease_owner,
            lease_token=lease.lease_token,
            operation_type=lease.operation_type,
            lease_expires_at=row[0],
        )

    async def release(self, lease: ThreadLease) -> bool:
        """Conditionally delete the lease row iff ``lease_token`` still matches."""
        async with self._session_factory() as session:
            result = await session.execute(
                text(
                    """
                    DELETE FROM thread_execution_leases
                    WHERE thread_id = :thread_id
                      AND lease_token = :lease_token
                    """
                ),
                {
                    "thread_id": lease.thread_id,
                    "lease_token": lease.lease_token,
                },
            )
            await session.commit()
            rowcount = getattr(result, "rowcount", 0) or 0
            return int(rowcount) == 1

    async def verify_held(self, lease: ThreadLease) -> bool:
        """Read-only check whether ``lease`` is still active in PostgreSQL."""
        async with self._session_factory() as session:
            result = await session.execute(
                text(
                    """
                    SELECT 1
                    FROM thread_execution_leases
                    WHERE thread_id = :thread_id
                      AND lease_token = :lease_token
                      AND lease_expires_at > clock_timestamp()
                    """
                ),
                {
                    "thread_id": lease.thread_id,
                    "lease_token": lease.lease_token,
                },
            )
            return result.first() is not None


class LeaseHeartbeatGuard:
    """Background heartbeat task that cancels in-flight work if the lease is lost."""

    def __init__(
        self,
        manager: ThreadLeaseManager,
        lease: ThreadLease,
        *,
        ttl_seconds: float | None = None,
        renew_interval_seconds: float | None = None,
        on_lost: Callable[[], None] | None = None,
    ) -> None:
        self._manager = manager
        self.lease = lease
        self._ttl_seconds = ttl_seconds if ttl_seconds is not None else manager.ttl_seconds
        self._renew_interval = (
            renew_interval_seconds
            if renew_interval_seconds is not None
            else manager.renew_interval_seconds
        )
        self._on_lost = on_lost
        self.lost_event = asyncio.Event()
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._guarded_tasks: set[asyncio.Task[Any]] = set()

    @property
    def is_lost(self) -> bool:
        return self.lost_event.is_set()

    def watch_task(self, task: asyncio.Task[Any]) -> None:
        """Register an asyncio Task to be cancelled immediately on lease loss."""
        self._guarded_tasks.add(task)
        task.add_done_callback(self._guarded_tasks.discard)
        if self.is_lost and not task.done():
            task.cancel()

    def _trigger_lost(self, reason: str) -> None:
        if not self.lost_event.is_set():
            self.lost_event.set()
            logger.warning(
                "thread_lease_lost_cancelling_work",
                thread_id=self.lease.thread_id,
                lease_owner=self.lease.lease_owner,
                reason=reason,
            )
            for task in list(self._guarded_tasks):
                if not task.done():
                    task.cancel()
            if self._on_lost is not None:
                self._on_lost()

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._renew_interval)
                return
            except TimeoutError:
                pass

            try:
                renewed = await self._manager.renew(self.lease, ttl_seconds=self._ttl_seconds)
            except Exception as exc:
                self._trigger_lost(f"renew_error:{type(exc).__name__}")
                return

            if renewed is None:
                self._trigger_lost("renew_rejected")
                return
            self.lease = renewed

    async def __aenter__(self) -> LeaseHeartbeatGuard:
        self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
