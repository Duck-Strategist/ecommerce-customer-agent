"""Real PostgreSQL 16 concurrency & idempotency tests for PR-05 (SPEC §6.2, §10.1)."""

from __future__ import annotations

import asyncio
import uuid

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.audit_log import AuditLog
from ecommerce_customer_agent.db.models.conversation import Message
from ecommerce_customer_agent.db.repositories.conversations import ConversationRepository
from ecommerce_customer_agent.db.seed import seed_users
from ecommerce_customer_agent.db.session import create_session_factory
from ecommerce_customer_agent.services.chat_turn_service import (
    ChatTurnService,
    ConversationNotFoundError,
    IdempotencyConflictError,
    RetryableTurnError,
    TerminalTurnError,
    TurnExecutionInput,
    TurnExecutionOutput,
    TurnPendingError,
)
from ecommerce_customer_agent.services.conversation_service import ConversationService
from ecommerce_customer_agent.services.thread_lease import (
    LeaseLostError,
    ThreadBusyError,
    ThreadLeaseManager,
    append_fenced_audit_log,
    assert_lease_held_in_tx,
)


class _ControllableExecutor:
    """Controllable TurnExecutor supporting pause, counting, and fault injection."""

    def __init__(
        self,
        *,
        started: asyncio.Event | None = None,
        release: asyncio.Event | None = None,
        answer_prefix: str = "安全答案",
        error: Exception | None = None,
    ) -> None:
        self.call_count = 0
        self.started = started
        self.release = release
        self.answer_prefix = answer_prefix
        self.error = error

    async def execute(self, turn_input: TurnExecutionInput) -> TurnExecutionOutput:
        self.call_count += 1
        if self.started is not None:
            self.started.set()
        if self.release is not None:
            await self.release.wait()
        if self.error is not None:
            raise self.error
        return TurnExecutionOutput(
            content=f"{self.answer_prefix}:{turn_input.masked_content}",
            risk_level="high",
            tool_summary={"calls": self.call_count},
            result_code="ok",
        )


async def _cleanup(
    migration_session: AsyncSession,
    conv_ids: list[str],
    thread_ids: list[str],
) -> None:
    if thread_ids:
        await migration_session.execute(
            text("DELETE FROM thread_execution_leases WHERE thread_id = ANY(:tids)"),
            {"tids": thread_ids},
        )
    if conv_ids:
        await migration_session.execute(
            text("DELETE FROM audit_logs WHERE resource_id = ANY(:cids)"),
            {"cids": conv_ids},
        )
        await migration_session.execute(
            text("DELETE FROM messages WHERE conversation_id = ANY(:cids)"),
            {"cids": conv_ids},
        )
        await migration_session.execute(
            text("DELETE FROM conversations WHERE conversation_id = ANY(:cids)"),
            {"cids": conv_ids},
        )
    await migration_session.execute(text("DELETE FROM users WHERE user_id IN ('USER-A', 'USER-B')"))
    await migration_session.commit()


async def test_pr05_same_thread_mutex_parallel_threads_and_unauthorized_rejection(
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    migration_db_session: AsyncSession,
) -> None:
    factory = create_session_factory(app_db_engine)
    cipher = AddressCipher.from_settings(test_settings)
    lease_mgr = ThreadLeaseManager(factory, ttl_seconds=30.0, renew_interval_seconds=10.0)
    chat_svc = ChatTurnService(
        factory,
        lease_mgr,
        hmac_secret=test_settings.hmac_signing_secret.get_secret_value(),
    )
    principal_a = Principal(user_id="USER-A", role="customer", scope="demo-store")
    principal_b = Principal(user_id="USER-B", role="customer", scope="demo-store")

    conv_ids: list[str] = []
    thread_ids: list[str] = []

    try:
        async with factory() as session:
            await seed_users(session, cipher)
            conv_svc = ConversationService(
                ConversationRepository(session),
                hmac_secret=test_settings.hmac_signing_secret.get_secret_value(),
            )
            c1 = await conv_svc.create_conversation(principal_a)
            c2 = await conv_svc.create_conversation(principal_a)
            conv_ids.extend([c1.conversation_id, c2.conversation_id])
            thread_ids.extend([c1.thread_id, c2.thread_id])

        # 1. Unauthorized customer B rejected BEFORE acquiring any lease
        with pytest.raises(ConversationNotFoundError):
            await chat_svc.execute_turn(
                principal=principal_b,
                conversation_id=c1.conversation_id,
                client_message_id=str(uuid.uuid4()),
                raw_content="steal",
                trace_id="tr_unauth",
                executor=_ControllableExecutor(),
            )

        # 2. Same thread concurrency -> competitor receives ThreadBusyError (409 thread_busy)
        started_1 = asyncio.Event()
        release_1 = asyncio.Event()
        exec_1 = _ControllableExecutor(started=started_1, release=release_1)
        exec_2 = _ControllableExecutor()

        task_1 = asyncio.create_task(
            chat_svc.execute_turn(
                principal=principal_a,
                conversation_id=c1.conversation_id,
                client_message_id=str(uuid.uuid4()),
                raw_content="请查订单 ORD-1001",
                trace_id="tr_t1",
                executor=exec_1,
            )
        )
        await asyncio.wait_for(started_1.wait(), timeout=2.0)

        with pytest.raises(ThreadBusyError):
            await chat_svc.execute_turn(
                principal=principal_a,
                conversation_id=c1.conversation_id,
                client_message_id=str(uuid.uuid4()),
                raw_content="同时发的另一条消息",
                trace_id="tr_t2",
                executor=exec_2,
            )
        assert exec_2.call_count == 0

        # 3. Different thread runs concurrently without blocking
        started_other = asyncio.Event()
        release_other = asyncio.Event()
        exec_other = _ControllableExecutor(started=started_other, release=release_other)
        task_other = asyncio.create_task(
            chat_svc.execute_turn(
                principal=principal_a,
                conversation_id=c2.conversation_id,
                client_message_id=str(uuid.uuid4()),
                raw_content="另一个会话查单",
                trace_id="tr_other",
                executor=exec_other,
            )
        )
        await asyncio.wait_for(started_other.wait(), timeout=2.0)

        release_1.set()
        release_other.set()
        r1, r_other = await asyncio.gather(task_1, task_other)
        assert r1.status == "completed"
        assert r_other.status == "completed"
    finally:
        await _cleanup(migration_db_session, conv_ids, thread_ids)


async def test_pr05_idempotency_replay_conflict_recovery_and_pending_turns(
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    migration_db_session: AsyncSession,
) -> None:
    factory = create_session_factory(app_db_engine)
    cipher = AddressCipher.from_settings(test_settings)
    lease_mgr = ThreadLeaseManager(factory, ttl_seconds=30.0, renew_interval_seconds=10.0)
    chat_svc = ChatTurnService(
        factory,
        lease_mgr,
        hmac_secret=test_settings.hmac_signing_secret.get_secret_value(),
    )
    principal_a = Principal(user_id="USER-A", role="customer", scope="demo-store")

    conv_ids: list[str] = []
    thread_ids: list[str] = []

    try:
        async with factory() as session:
            await seed_users(session, cipher)
            conv_svc = ConversationService(
                ConversationRepository(session),
                hmac_secret=test_settings.hmac_signing_secret.get_secret_value(),
            )
            c1 = await conv_svc.create_conversation(principal_a)
            conv_ids.append(c1.conversation_id)
            thread_ids.append(c1.thread_id)

        # 1. Completed turn replay reuses answer & message_id with new trace_id; executor count=1
        cmid_1 = str(uuid.uuid4())
        raw_1 = "查订单 ORD-1001，我的手机 13811115678"
        exec_1 = _ControllableExecutor()
        first = await chat_svc.execute_turn(
            principal=principal_a,
            conversation_id=c1.conversation_id,
            client_message_id=cmid_1,
            raw_content=raw_1,
            trace_id="tr_first",
            executor=exec_1,
        )
        assert first.replayed is False
        assert first.status == "completed"
        assert exec_1.call_count == 1
        assert "13811115678" not in (first.content or "")

        replayed = await chat_svc.execute_turn(
            principal=principal_a,
            conversation_id=c1.conversation_id,
            client_message_id=cmid_1,
            raw_content=raw_1,
            trace_id="tr_replay_new",
            executor=exec_1,
        )
        assert replayed.replayed is True
        assert replayed.assistant_message_id == first.assistant_message_id
        assert replayed.content == first.content
        assert replayed.trace_id == "tr_replay_new"
        assert exec_1.call_count == 1

        # 2. Same key + different text (even with identical masked text) -> 409 conflict
        raw_1_modified = "查订单 ORD-1001，我的手机 13899995678"
        with pytest.raises(IdempotencyConflictError):
            await chat_svc.execute_turn(
                principal=principal_a,
                conversation_id=c1.conversation_id,
                client_message_id=cmid_1,
                raw_content=raw_1_modified,
                trace_id="tr_conflict",
                executor=exec_1,
            )

        # 3. Retryable failure -> new turn blocked with 409 turn_pending; same-key retry succeeds
        # without duplicating the user message row
        cmid_2 = str(uuid.uuid4())
        failing_exec = _ControllableExecutor(error=RetryableTurnError("llm_timeout"))
        with pytest.raises(RetryableTurnError):
            await chat_svc.execute_turn(
                principal=principal_a,
                conversation_id=c1.conversation_id,
                client_message_id=cmid_2,
                raw_content="查订单 ORD-1002",
                trace_id="tr_fail_2",
                executor=failing_exec,
            )

        # New turn while cmid_2 is retryable without assistant reply -> 409 turn_pending
        with pytest.raises(TurnPendingError):
            await chat_svc.execute_turn(
                principal=principal_a,
                conversation_id=c1.conversation_id,
                client_message_id=str(uuid.uuid4()),
                raw_content="新问题",
                trace_id="tr_blocked_by_pending",
                executor=_ControllableExecutor(),
            )

        # Same-key retry recovers cmid_2 without creating a second user row
        recover_exec = _ControllableExecutor(answer_prefix="恢复成功")
        recovered = await chat_svc.execute_turn(
            principal=principal_a,
            conversation_id=c1.conversation_id,
            client_message_id=cmid_2,
            raw_content="查订单 ORD-1002",
            trace_id="tr_recover_2",
            executor=recover_exec,
        )
        assert recovered.status == "completed"
        assert recovered.replayed is False
        assert recover_exec.call_count == 1

        async with factory() as session:
            user_rows = (
                (
                    await session.execute(
                        select(Message).where(
                            Message.conversation_id == c1.conversation_id,
                            Message.client_message_id == cmid_2,
                            Message.role == "user",
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(user_rows) == 1
            assert user_rows[0].turn_status == "completed"

        # 4. Terminal failure is persisted and replayed without re-running executor
        cmid_3 = str(uuid.uuid4())
        term_exec = _ControllableExecutor(error=TerminalTurnError("policy_blocked"))
        term_res = await chat_svc.execute_turn(
            principal=principal_a,
            conversation_id=c1.conversation_id,
            client_message_id=cmid_3,
            raw_content="终止性错误测试",
            trace_id="tr_term_1",
            executor=term_exec,
        )
        assert term_res.status == "failed"
        assert term_res.result_code == "policy_blocked"
        assert term_exec.call_count == 1

        term_replay = await chat_svc.execute_turn(
            principal=principal_a,
            conversation_id=c1.conversation_id,
            client_message_id=cmid_3,
            raw_content="终止性错误测试",
            trace_id="tr_term_2",
            executor=term_exec,
        )
        assert term_replay.status == "failed"
        assert term_replay.replayed is True
        assert term_exec.call_count == 1
    finally:
        await _cleanup(migration_db_session, conv_ids, thread_ids)


async def test_pr05_expired_lease_fencing_blocks_old_owner_writes_and_release(
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    migration_db_session: AsyncSession,
) -> None:
    factory = create_session_factory(app_db_engine)
    cipher = AddressCipher.from_settings(test_settings)
    lease_mgr = ThreadLeaseManager(factory, ttl_seconds=0.35, renew_interval_seconds=0.1)
    principal_a = Principal(user_id="USER-A", role="customer", scope="demo-store")

    conv_ids: list[str] = []
    thread_ids: list[str] = []

    try:
        async with factory() as session:
            await seed_users(session, cipher)
            conv_svc = ConversationService(
                ConversationRepository(session),
                hmac_secret=test_settings.hmac_signing_secret.get_secret_value(),
            )
            c1 = await conv_svc.create_conversation(principal_a)
            conv_ids.append(c1.conversation_id)
            thread_ids.append(c1.thread_id)

        # Old owner acquires short lease, then pauses without renewing until PG clock expires it
        old_lease = await lease_mgr.acquire(c1.thread_id, owner="worker-old", ttl_seconds=0.3)
        assert old_lease is not None

        await asyncio.sleep(0.45)

        # New owner atomically takes over with a fresh random lease_token
        new_lease = await lease_mgr.acquire(c1.thread_id, owner="worker-new", ttl_seconds=30.0)
        assert new_lease is not None
        assert new_lease.lease_token != old_lease.lease_token

        # Old owner MUST fail to renew, release, fence-write message, or fence-write audit
        assert await lease_mgr.renew(old_lease) is None
        assert await lease_mgr.release(old_lease) is False
        assert await lease_mgr.verify_held(new_lease) is True

        async with factory() as session:
            with pytest.raises(LeaseLostError):
                await assert_lease_held_in_tx(session, old_lease)
            await session.rollback()

            with pytest.raises(LeaseLostError):
                await append_fenced_audit_log(
                    session,
                    old_lease,
                    actor_type="agent",
                    actor_id="stale-worker",
                    action="stale_write",
                    resource_type="conversation",
                    resource_id=c1.conversation_id,
                    trace_id="tr_stale",
                    detail={"attempt": 1},
                )
            await session.rollback()

        # Confirm zero stale audit rows were committed
        async with factory() as session:
            stale_audits = (
                (
                    await session.execute(
                        select(AuditLog).where(
                            AuditLog.resource_id == c1.conversation_id,
                            AuditLog.action == "stale_write",
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert stale_audits == []

        # New owner can still cleanly release its own lease
        assert await lease_mgr.release(new_lease) is True
    finally:
        await _cleanup(migration_db_session, conv_ids, thread_ids)
