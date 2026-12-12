"""Unit tests for PR-05 lease token uniqueness and heartbeat cancellation."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

from ecommerce_customer_agent.services.thread_lease import (
    LeaseHeartbeatGuard,
    ThreadLease,
    ThreadLeaseManager,
    generate_lease_token,
)


def test_generate_lease_token_is_random_and_distinct() -> None:
    tokens = {generate_lease_token() for _ in range(50)}
    assert len(tokens) == 50


async def test_heartbeat_guard_cancels_watched_task_on_renew_rejection() -> None:
    class _FailingRenewManager(ThreadLeaseManager):
        def __init__(self) -> None:
            self.ttl_seconds = 1.0
            self.renew_interval_seconds = 0.05

        async def renew(
            self,
            lease: ThreadLease,
            *,
            ttl_seconds: float | None = None,
        ) -> ThreadLease | None:
            return None

    lease = ThreadLease(
        thread_id="thr_unit_01",
        lease_owner="worker-1",
        lease_token=generate_lease_token(),
        operation_type="chat",
        lease_expires_at=datetime.now(UTC) + timedelta(seconds=1),
    )
    cancelled = asyncio.Event()

    async def long_work() -> None:
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    manager = _FailingRenewManager()
    async with LeaseHeartbeatGuard(manager, lease, renew_interval_seconds=0.05) as guard:
        task = asyncio.create_task(long_work())
        guard.watch_task(task)
        await asyncio.wait_for(guard.lost_event.wait(), timeout=1.0)
        await asyncio.wait_for(cancelled.wait(), timeout=1.0)
        assert guard.is_lost
