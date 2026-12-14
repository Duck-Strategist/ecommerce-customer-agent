"""Cross-process approval recovery lease manager and dual-lease fencing (SPEC §5.2, §6.2).

Strict acquisition order (never hold a DB row lock while waiting for another lease):
  1. Claim ``approval_requests`` lease in its own short committed transaction.
  2. Acquire ``thread_execution_leases`` for the approval's ``thread_id``.
  3. If thread acquisition fails before entering the graph on normal resume,
     conditionally refund ``resume_attempts`` and mark ``failed`` using the
     valid approval lease token.

Strict write-time lock order (inside the SAME connection & transaction):
  1. ``SELECT ... FROM thread_execution_leases WHERE thread_id = :tid FOR UPDATE``
  2. ``SELECT ... FROM approval_requests WHERE approval_id = :aid FOR UPDATE``
  Verify both tokens, thread binding, expected ``resume_status``, and PG
  ``clock_timestamp()`` validity before performing any business/audit/checkpoint write.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, cast

from sqlalchemy import CursorResult, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ecommerce_customer_agent.db.models.audit_log import AuditLog
from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.observability.masking import mask_text, mask_value
from ecommerce_customer_agent.services.thread_lease import (
    DEFAULT_LEASE_RENEW_INTERVAL_SECONDS,
    DEFAULT_LEASE_TTL_SECONDS,
    LeaseLostError,
    ThreadBusyError,
    ThreadLease,
    ThreadLeaseManager,
    assert_lease_held_in_tx,
    default_lease_owner,
    generate_lease_token,
)

logger = get_logger(__name__)

ApprovalLeaseStatus = Literal["resuming", "reconciling"]
DEFAULT_MAX_APPROVAL_RESUME_ATTEMPTS = 5


class ApprovalLeaseLostError(LeaseLostError):
    """Raised when an approval recovery/reconciliation lease is missing, mismatched, or expired."""

    def __init__(
        self, approval_id: str, thread_id: str, reason: str = "approval_lease_lost"
    ) -> None:
        super().__init__(thread_id, f"approval={approval_id}:{reason}")
        self.approval_id = approval_id
        self.code = "approval_lease_lost"


@dataclass(frozen=True, slots=True)
class ApprovalLease:
    """Immutable handle representing an acquired approval recovery or reconciliation lease."""

    approval_id: str
    thread_id: str
    lease_owner: str
    lease_token: str
    expected_resume_status: ApprovalLeaseStatus
    resume_attempts: int
    lease_expires_at: datetime


@dataclass(frozen=True, slots=True)
class DualLeaseBundle:
    """Paired approval lease and root thread lease acquired in SPEC §6.2 order."""

    approval_lease: ApprovalLease
    thread_lease: ThreadLease


async def assert_approval_lease_held_in_tx(
    session: AsyncSession,
    approval_lease: ApprovalLease,
    *,
    expected_thread_id: str | None = None,
) -> None:
    """Lock ``approval_requests`` row ``FOR UPDATE`` and verify token, state, and PG clock."""
    result = await session.execute(
        text(
            """
            SELECT
                thread_id,
                resume_status,
                lease_token,
                (lease_expires_at > clock_timestamp()) AS is_valid
            FROM approval_requests
            WHERE approval_id = :approval_id
            FOR UPDATE
            """
        ),
        {"approval_id": approval_lease.approval_id},
    )
    row = result.first()
    if row is None:
        raise ApprovalLeaseLostError(
            approval_lease.approval_id,
            approval_lease.thread_id,
            "approval_row_missing",
        )
    db_thread_id, db_resume_status, db_token, is_valid = row
    if expected_thread_id is not None and db_thread_id != expected_thread_id:
        raise ApprovalLeaseLostError(
            approval_lease.approval_id,
            approval_lease.thread_id,
            "approval_thread_mismatch",
        )
    if db_thread_id != approval_lease.thread_id:
        raise ApprovalLeaseLostError(
            approval_lease.approval_id,
            approval_lease.thread_id,
            "approval_thread_mismatch",
        )
    if db_resume_status != approval_lease.expected_resume_status:
        raise ApprovalLeaseLostError(
            approval_lease.approval_id,
            approval_lease.thread_id,
            f"approval_resume_status_mismatch:{db_resume_status}",
        )
    if db_token != approval_lease.lease_token:
        raise ApprovalLeaseLostError(
            approval_lease.approval_id,
            approval_lease.thread_id,
            "approval_lease_token_mismatch",
        )
    if not bool(is_valid):
        raise ApprovalLeaseLostError(
            approval_lease.approval_id,
            approval_lease.thread_id,
            "approval_lease_expired",
        )


async def assert_dual_leases_held_in_tx(
    session: AsyncSession,
    *,
    thread_lease: ThreadLease,
    approval_lease: ApprovalLease,
) -> None:
    """Lock and verify thread lease FIRST, then approval lease SECOND, in the same transaction."""
    if thread_lease.thread_id != approval_lease.thread_id:
        raise ApprovalLeaseLostError(
            approval_lease.approval_id,
            thread_lease.thread_id,
            "dual_lease_thread_mismatch",
        )
    await assert_lease_held_in_tx(session, thread_lease)
    await assert_approval_lease_held_in_tx(
        session,
        approval_lease,
        expected_thread_id=thread_lease.thread_id,
    )


async def append_dual_fenced_audit_log(
    session: AsyncSession,
    *,
    thread_lease: ThreadLease,
    approval_lease: ApprovalLease,
    actor_type: Literal["user", "reviewer", "system", "agent"],
    actor_id: str,
    action: str,
    resource_type: str,
    resource_id: str,
    trace_id: str,
    detail: dict[str, Any] | None = None,
) -> AuditLog:
    """Write a masked audit row inside the caller's tx after dual-lease fencing."""
    import uuid

    await assert_dual_leases_held_in_tx(
        session,
        thread_lease=thread_lease,
        approval_lease=approval_lease,
    )
    entry = AuditLog(
        audit_id=f"aud_{uuid.uuid4().hex[:16]}",
        actor_type=actor_type,
        actor_id=actor_id,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        trace_id=trace_id,
        detail=mask_value(detail or {}),
    )
    session.add(entry)
    await session.flush()
    return entry


class ApprovalLeaseManager:
    """PostgreSQL-backed approval recovery & terminal reconciliation lease manager (SPEC §6.2)."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        worker_id: str | None = None,
        ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS,
        renew_interval_seconds: float = DEFAULT_LEASE_RENEW_INTERVAL_SECONDS,
        max_resume_attempts: int = DEFAULT_MAX_APPROVAL_RESUME_ATTEMPTS,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if renew_interval_seconds <= 0:
            raise ValueError("renew_interval_seconds must be positive")
        if max_resume_attempts < 1:
            raise ValueError("max_resume_attempts must be >= 1")
        self._session_factory = session_factory
        self._worker_id = worker_id or default_lease_owner()
        self._ttl_seconds = float(ttl_seconds)
        self._renew_interval_seconds = float(renew_interval_seconds)
        self._max_resume_attempts = max_resume_attempts

    @property
    def worker_id(self) -> str:
        return self._worker_id

    async def claim_for_resume(
        self,
        *,
        approval_id: str,
        max_resume_attempts: int | None = None,
    ) -> ApprovalLease | None:
        """Atomically claim a normal recovery attempt (increments ``resume_attempts``)."""
        limit = (
            max_resume_attempts if max_resume_attempts is not None else self._max_resume_attempts
        )
        new_token = generate_lease_token()
        async with self._session_factory() as session, session.begin():
            res = await session.execute(
                text(
                    """
                    UPDATE approval_requests
                    SET resume_status = 'resuming',
                        lease_owner = :worker_id,
                        lease_token = :new_lease_token,
                        lease_expires_at = clock_timestamp()
                            + (:lease_ttl_seconds * INTERVAL '1 second'),
                        resume_attempts = resume_attempts + 1,
                        updated_at = clock_timestamp()
                    WHERE approval_id = :approval_id
                      AND status IN ('approved', 'rejected', 'expired', 'cancelled', 'invalidated')
                      AND interrupt_ready_at IS NOT NULL
                      AND resume_attempts < :max_resume_attempts
                      AND (
                          resume_status IN ('not_started', 'failed')
                          OR (resume_status = 'resuming' AND lease_expires_at <= clock_timestamp())
                      )
                    RETURNING approval_id, thread_id, lease_token, resume_attempts, lease_expires_at
                    """
                ),
                {
                    "approval_id": approval_id,
                    "worker_id": self._worker_id,
                    "new_lease_token": new_token,
                    "lease_ttl_seconds": self._ttl_seconds,
                    "max_resume_attempts": limit,
                },
            )
            row = res.first()
            if row is None:
                return None
            return ApprovalLease(
                approval_id=str(row[0]),
                thread_id=str(row[1]),
                lease_owner=self._worker_id,
                lease_token=str(row[2]),
                expected_resume_status="resuming",
                resume_attempts=int(row[3]),
                lease_expires_at=row[4].astimezone(UTC),
            )

    async def claim_for_reconcile(
        self,
        *,
        approval_id: str,
        max_resume_attempts: int | None = None,
    ) -> ApprovalLease | None:
        """Atomically claim terminal reconciliation (does NOT increment ``resume_attempts``)."""
        limit = (
            max_resume_attempts if max_resume_attempts is not None else self._max_resume_attempts
        )
        new_token = generate_lease_token()
        async with self._session_factory() as session, session.begin():
            res = await session.execute(
                text(
                    """
                    UPDATE approval_requests
                    SET resume_status = 'reconciling',
                        lease_owner = :worker_id,
                        lease_token = :new_lease_token,
                        lease_expires_at = clock_timestamp()
                            + (:lease_ttl_seconds * INTERVAL '1 second'),
                        updated_at = clock_timestamp()
                    WHERE approval_id = :approval_id
                      AND status IN ('approved', 'rejected', 'expired', 'cancelled', 'invalidated')
                      AND resume_attempts >= :max_resume_attempts
                      AND (
                          resume_status = 'failed'
                          OR (
                              resume_status IN ('resuming', 'reconciling')
                              AND lease_expires_at <= clock_timestamp()
                          )
                      )
                    RETURNING approval_id, thread_id, lease_token, resume_attempts, lease_expires_at
                    """
                ),
                {
                    "approval_id": approval_id,
                    "worker_id": self._worker_id,
                    "new_lease_token": new_token,
                    "lease_ttl_seconds": self._ttl_seconds,
                    "max_resume_attempts": limit,
                },
            )
            row = res.first()
            if row is None:
                return None
            return ApprovalLease(
                approval_id=str(row[0]),
                thread_id=str(row[1]),
                lease_owner=self._worker_id,
                lease_token=str(row[2]),
                expected_resume_status="reconciling",
                resume_attempts=int(row[3]),
                lease_expires_at=row[4].astimezone(UTC),
            )

    async def renew(self, lease: ApprovalLease) -> ApprovalLease:
        """Renew approval lease conditionally matching approval_id, status, token, and PG clock."""
        async with self._session_factory() as session, session.begin():
            res = await session.execute(
                text(
                    """
                    UPDATE approval_requests
                    SET lease_expires_at = clock_timestamp()
                            + (:lease_ttl_seconds * INTERVAL '1 second'),
                        updated_at = clock_timestamp()
                    WHERE approval_id = :approval_id
                      AND resume_status = :expected_status
                      AND lease_token = :lease_token
                      AND lease_expires_at > clock_timestamp()
                    RETURNING lease_expires_at
                    """
                ),
                {
                    "approval_id": lease.approval_id,
                    "expected_status": lease.expected_resume_status,
                    "lease_token": lease.lease_token,
                    "lease_ttl_seconds": self._ttl_seconds,
                },
            )
            row = res.first()
            if row is None:
                raise ApprovalLeaseLostError(
                    lease.approval_id,
                    lease.thread_id,
                    "renew_rejected_or_expired",
                )
            return ApprovalLease(
                approval_id=lease.approval_id,
                thread_id=lease.thread_id,
                lease_owner=lease.lease_owner,
                lease_token=lease.lease_token,
                expected_resume_status=lease.expected_resume_status,
                resume_attempts=lease.resume_attempts,
                lease_expires_at=row[0].astimezone(UTC),
            )

    async def abandon_before_graph(
        self,
        lease: ApprovalLease,
        *,
        error_message: str = "thread_busy_before_graph",
    ) -> bool:
        """Refund ``resume_attempts`` and set ``failed`` when thread contention aborts pre-graph."""
        if lease.expected_resume_status != "resuming":
            return False
        masked_err = mask_text(error_message)
        async with self._session_factory() as session, session.begin():
            res = await session.execute(
                text(
                    """
                    UPDATE approval_requests
                    SET resume_status = 'failed',
                        resume_attempts = GREATEST(0, resume_attempts - 1),
                        last_resume_error = :err,
                        lease_expires_at = clock_timestamp(),
                        updated_at = clock_timestamp()
                    WHERE approval_id = :approval_id
                      AND resume_status = 'resuming'
                      AND lease_token = :lease_token
                      AND lease_expires_at > clock_timestamp()
                    """
                ),
                {
                    "approval_id": lease.approval_id,
                    "lease_token": lease.lease_token,
                    "err": masked_err,
                },
            )
            return int(cast(CursorResult[Any], res).rowcount or 0) == 1

    async def mark_failed(
        self,
        lease: ApprovalLease,
        *,
        error_message: str,
    ) -> None:
        """Conditionally write ``failed`` and sanitized error under an active approval lease."""
        masked_err = mask_text(error_message)
        async with self._session_factory() as session, session.begin():
            res = await session.execute(
                text(
                    """
                    UPDATE approval_requests
                    SET resume_status = 'failed',
                        last_resume_error = :err,
                        lease_expires_at = clock_timestamp(),
                        updated_at = clock_timestamp()
                    WHERE approval_id = :approval_id
                      AND resume_status = :expected_status
                      AND lease_token = :lease_token
                      AND lease_expires_at > clock_timestamp()
                    """
                ),
                {
                    "approval_id": lease.approval_id,
                    "expected_status": lease.expected_resume_status,
                    "lease_token": lease.lease_token,
                    "err": masked_err,
                },
            )
            if int(cast(CursorResult[Any], res).rowcount or 0) != 1:
                raise ApprovalLeaseLostError(
                    lease.approval_id,
                    lease.thread_id,
                    "mark_failed_lost_lease",
                )

    async def acquire_dual_leases(
        self,
        *,
        approval_id: str,
        thread_lease_manager: ThreadLeaseManager,
        mode: Literal["resume", "reconcile"] = "resume",
        max_resume_attempts: int | None = None,
    ) -> DualLeaseBundle | None:
        """Acquire approval lease first (committed), then root thread lease (no cross-lock wait)."""
        approval_lease = (
            await self.claim_for_resume(
                approval_id=approval_id,
                max_resume_attempts=max_resume_attempts,
            )
            if mode == "resume"
            else await self.claim_for_reconcile(
                approval_id=approval_id,
                max_resume_attempts=max_resume_attempts,
            )
        )
        if approval_lease is None:
            return None

        op_type: Literal["approval_resume", "reconcile"] = (
            "approval_resume" if mode == "resume" else "reconcile"
        )
        try:
            thread_lease = await thread_lease_manager.acquire(
                thread_id=approval_lease.thread_id,
                operation_type=op_type,
            )
        except ThreadBusyError:
            thread_lease = None

        if thread_lease is None:
            if mode == "resume":
                await self.abandon_before_graph(
                    approval_lease,
                    error_message="thread_busy_before_graph",
                )
            return None

        return DualLeaseBundle(approval_lease=approval_lease, thread_lease=thread_lease)


class DualLeaseHeartbeat:
    """Periodic dual-lease renewer; stops immediately if EITHER lease loses validity."""

    def __init__(
        self,
        *,
        bundle: DualLeaseBundle,
        thread_lease_manager: ThreadLeaseManager,
        approval_lease_manager: ApprovalLeaseManager,
        interval_seconds: float = DEFAULT_LEASE_RENEW_INTERVAL_SECONDS,
    ) -> None:
        self._thread_lease = bundle.thread_lease
        self._approval_lease = bundle.approval_lease
        self._thread_mgr = thread_lease_manager
        self._approval_mgr = approval_lease_manager
        self._interval = float(interval_seconds)
        self._stop_event = asyncio.Event()
        self._lost_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._error: Exception | None = None

    @property
    def lost(self) -> bool:
        return self._lost_event.is_set()

    @property
    def error(self) -> Exception | None:
        return self._error

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._interval)
                return
            except TimeoutError:
                pass
            try:
                renewed_thread = await self._thread_mgr.renew(self._thread_lease)
                if renewed_thread is None:
                    raise LeaseLostError(self._thread_lease.thread_id, "thread_renew_rejected")
                self._thread_lease = renewed_thread
                self._approval_lease = await self._approval_mgr.renew(self._approval_lease)
            except Exception as exc:
                self._error = exc
                self._lost_event.set()
                logger.warning(
                    "dual_lease_heartbeat_lost",
                    thread_id=self._thread_lease.thread_id,
                    approval_id=self._approval_lease.approval_id,
                    error_type=type(exc).__name__,
                )
                return
