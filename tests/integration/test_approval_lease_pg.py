"""Real PostgreSQL 16 integration tests for M3 PR-05 approval & dual-lease fencing.

Covers SPEC §5.2, §6.2 and M3_PLAN PR-05 acceptance criteria:
- Normal resume claim vs terminal reconcile claim (mutually exclusive, attempt tracking).
- Acquisition order (approval first, then thread) and pre-graph thread-busy attempt refund.
- FencedAsyncPostgresSaver dual-lease protection (aput, aput_writes, no chat downgrade,
  tokens never persisted to checkpoints/metadata).
- Pause P1, expire thread-only / approval-only / both, P2 takes over, wake P1 ->
  P1 cannot renew, mutate state, write business/audit, aput, aput_writes, or delete P2's lease.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Literal

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import empty_checkpoint
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.after_sales import AfterSalesTicket, RiskAssessment
from ecommerce_customer_agent.db.models.approval import ApprovalRequest
from ecommerce_customer_agent.db.models.conversation import Conversation
from ecommerce_customer_agent.db.seed import seed_all_m1
from ecommerce_customer_agent.db.session import create_session_factory
from ecommerce_customer_agent.graph.checkpoint_schema import setup_checkpoint_tables
from ecommerce_customer_agent.graph.checkpointer import (
    APPROVAL_LEASE_CONFIG_KEY,
    THREAD_LEASE_CONFIG_KEY,
    FencedAsyncPostgresSaver,
)
from ecommerce_customer_agent.services.approval_lease import (
    ApprovalLeaseLostError,
    ApprovalLeaseManager,
    append_dual_fenced_audit_log,
)
from ecommerce_customer_agent.services.thread_lease import (
    LeaseLostError,
    ThreadLeaseManager,
)
from tests.integration._db_cleanup import cleanup_m1_test_tables


def _psycopg_dsn(sqlalchemy_url: str) -> str:
    return sqlalchemy_url.replace("postgresql+psycopg://", "postgresql://", 1)


async def _seed_ready_decided_approval(
    app_session: AsyncSession,
    migration_session: AsyncSession,
    settings: Settings,
    *,
    interrupt_ready: bool = True,
    resume_attempts: int = 0,
    resume_status: str = "not_started",
) -> tuple[str, str, str]:
    await seed_all_m1(migration_session, AddressCipher.from_settings(settings))
    conv_id = f"conv_al_{uuid.uuid4().hex[:10]}"
    thread_id = f"thr_al_{uuid.uuid4().hex[:10]}"
    tkt_id = f"tkt_al_{uuid.uuid4().hex[:10]}"
    asm_id = f"asm_al_{uuid.uuid4().hex[:10]}"
    apr_id = f"apr_al_{uuid.uuid4().hex[:10]}"
    act_id = f"act_al_{uuid.uuid4().hex[:10]}"
    now = datetime.now(UTC)

    app_session.add(
        Conversation(
            conversation_id=conv_id,
            thread_id=thread_id,
            user_id="USER-A",
            status="awaiting_approval",
        )
    )
    await app_session.flush()
    app_session.add(
        AfterSalesTicket(
            ticket_id=tkt_id,
            order_id="ORD-1002",
            order_item_id="ITEM-1002-1",
            user_id="USER-A",
            action_id=act_id,
            ticket_type="return_refund",
            status="pending_review",
            refund_amount=Decimal("4299.00"),
            reason="屏幕异常",
            reason_code="quality",
            idempotency_key=f"as:{act_id}",
        )
    )
    await app_session.flush()
    app_session.add(
        RiskAssessment(
            assessment_id=asm_id,
            ticket_id=tkt_id,
            user_id="USER-A",
            order_item_id="ITEM-1002-1",
            action_id=act_id,
            stage="authoritative",
            policy_version="2026.12.v1",
            hit_rules=["R1_HIGH_AMOUNT"],
            refund_requests_30d=1,
            risk_level="high",
            decision="require_review",
        )
    )
    await app_session.flush()
    app_session.add(
        ApprovalRequest(
            approval_id=apr_id,
            ticket_id=tkt_id,
            assessment_id=asm_id,
            conversation_id=conv_id,
            thread_id=thread_id,
            action_id=act_id,
            pending_actor="reviewer",
            review_scope="demo-store",
            origin_client_message_id="cmsg_origin_1",
            action_payload={"ticket_id": tkt_id},
            payload_hash="hash_al_1",
            policy_version="2026.12.v1",
            risk_reasons=["R1_HIGH_AMOUNT"],
            status="approved",
            resume_status=resume_status,
            resume_attempts=resume_attempts,
            expires_at=now + timedelta(hours=24),
            decided_at=now,
            interrupt_ready_at=now if interrupt_ready else None,
        )
    )
    await app_session.commit()
    return conv_id, thread_id, apr_id


async def test_approval_lease_claim_reconcile_mutually_exclusive_and_thread_busy_refund(
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Verify claim_for_resume vs claim_for_reconcile exclusivity and pre-graph attempt refund."""
    await cleanup_m1_test_tables(migration_db_session)
    factory = create_session_factory(app_db_engine)
    apr_mgr = ApprovalLeaseManager(factory, worker_id="worker-1", ttl_seconds=60.0)
    thr_mgr = ThreadLeaseManager(factory, ttl_seconds=60.0)

    try:
        # 1. Not ready (interrupt_ready_at IS NULL) -> cannot claim for resume
        _, _, not_ready_id = await _seed_ready_decided_approval(
            app_db_session,
            migration_db_session,
            test_settings,
            interrupt_ready=False,
        )
        await app_db_session.close()
        assert await apr_mgr.claim_for_resume(approval_id=not_ready_id) is None

        # 2. Thread busy before entering graph -> refunds resume_attempts back to 0!
        await cleanup_m1_test_tables(migration_db_session)
        _, thread_id, apr_id = await _seed_ready_decided_approval(
            app_db_session,
            migration_db_session,
            test_settings,
            interrupt_ready=True,
        )
        await app_db_session.close()

        chat_lease = await thr_mgr.acquire(thread_id=thread_id, operation_type="chat")
        assert chat_lease is not None
        bundle = await apr_mgr.acquire_dual_leases(
            approval_id=apr_id,
            thread_lease_manager=thr_mgr,
            mode="resume",
        )
        assert bundle is None

        row = (
            await app_db_session.execute(
                select(ApprovalRequest).where(ApprovalRequest.approval_id == apr_id)
            )
        ).scalar_one()
        assert row.resume_attempts == 0
        assert row.resume_status == "failed"
        await app_db_session.close()
        await thr_mgr.release(chat_lease)

        # 3. Normal claim succeeds (< 5), increments attempts, cannot claim_for_reconcile
        c1 = await apr_mgr.claim_for_resume(approval_id=apr_id, max_resume_attempts=5)
        assert c1 is not None and c1.resume_attempts == 1
        assert await apr_mgr.claim_for_reconcile(approval_id=apr_id, max_resume_attempts=5) is None
        await apr_mgr.mark_failed(c1, error_message="transient_error")

        # 4. At attempt 5 (max) -> normal claim refused, reconcile succeeds without increment
        await migration_db_session.execute(
            text("UPDATE approval_requests SET resume_attempts = 5 WHERE approval_id = :aid"),
            {"aid": apr_id},
        )
        await migration_db_session.commit()

        assert await apr_mgr.claim_for_resume(approval_id=apr_id, max_resume_attempts=5) is None
        rec = await apr_mgr.claim_for_reconcile(approval_id=apr_id, max_resume_attempts=5)
        assert rec is not None
        assert rec.expected_resume_status == "reconciling"
        assert rec.resume_attempts == 5
        assert rec.lease_token != c1.lease_token
    finally:
        await app_db_session.close()
        await cleanup_m1_test_tables(migration_db_session)


async def test_dual_lease_saver_rejects_missing_approval_lease_and_hides_tokens(
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Recovery context missing approval_lease MUST fail; tokens never stored in checkpoints."""
    await setup_checkpoint_tables(
        test_settings.sqlalchemy_migration_database_url,
        app_role=test_settings.db_app_role,
    )
    await cleanup_m1_test_tables(migration_db_session)
    factory = create_session_factory(app_db_engine)
    apr_mgr = ApprovalLeaseManager(factory, worker_id="worker-saver", ttl_seconds=60.0)
    thr_mgr = ThreadLeaseManager(factory, ttl_seconds=60.0)
    dsn = _psycopg_dsn(test_settings.sqlalchemy_database_url)

    try:
        _, thread_id, apr_id = await _seed_ready_decided_approval(
            app_db_session,
            migration_db_session,
            test_settings,
            interrupt_ready=True,
        )
        await app_db_session.close()

        bundle = await apr_mgr.acquire_dual_leases(
            approval_id=apr_id,
            thread_lease_manager=thr_mgr,
            mode="resume",
        )
        assert bundle is not None

        async with await AsyncConnection.connect(
            dsn, autocommit=True, row_factory=dict_row
        ) as conn:
            saver = FencedAsyncPostgresSaver(conn)
            cp = empty_checkpoint()
            cp["channel_values"] = {"messages": ["recovery step 1"]}

            # Missing approval_lease on approval_resume thread lease -> REJECTED (no chat downgrade)
            bad_cfg: RunnableConfig = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": "",
                    THREAD_LEASE_CONFIG_KEY: bundle.thread_lease,
                }
            }
            with pytest.raises(ApprovalLeaseLostError):
                await saver.aput(bad_cfg, cp, {"source": "loop", "step": 1, "parents": {}}, {})

            # Valid dual leases -> aput & aput_writes succeed
            good_cfg: RunnableConfig = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": "",
                    THREAD_LEASE_CONFIG_KEY: bundle.thread_lease,
                    APPROVAL_LEASE_CONFIG_KEY: bundle.approval_lease,
                }
            }
            saved_cfg = await saver.aput(
                good_cfg,
                cp,
                {"source": "loop", "step": 1, "parents": {}},
                {},
            )
            write_cfg: RunnableConfig = {
                "configurable": {
                    **saved_cfg["configurable"],
                    THREAD_LEASE_CONFIG_KEY: bundle.thread_lease,
                    APPROVAL_LEASE_CONFIG_KEY: bundle.approval_lease,
                }
            }
            await saver.aput_writes(write_cfg, [("status", "resumed_step")], task_id="task_1")

        # Assert neither lease token appears in checkpoints metadata or payload
        cp_rows = (
            await migration_db_session.execute(
                text(
                    "SELECT checkpoint::text, metadata::text FROM checkpoints WHERE thread_id = :t"
                ),
                {"t": thread_id},
            )
        ).all()
        assert len(cp_rows) == 1
        combined = " ".join(f"{r[0]} {r[1]}" for r in cp_rows)
        assert bundle.thread_lease.lease_token not in combined
        assert bundle.approval_lease.lease_token not in combined

        await thr_mgr.release(bundle.thread_lease)
    finally:
        await app_db_session.close()
        await cleanup_m1_test_tables(migration_db_session)


@pytest.mark.parametrize("expiry_mode", ["thread_only", "approval_only", "both"])
async def test_dual_lease_takeover_blocks_stale_p1_across_all_three_expiry_modes(
    expiry_mode: Literal["thread_only", "approval_only", "both"],
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """PR-05 acceptance: expire thread-only, approval-only, or both -> P2 takes over, P1 fenced."""
    await setup_checkpoint_tables(
        test_settings.sqlalchemy_migration_database_url,
        app_role=test_settings.db_app_role,
    )
    await cleanup_m1_test_tables(migration_db_session)
    factory = create_session_factory(app_db_engine)
    p1_apr_mgr = ApprovalLeaseManager(factory, worker_id="P1", ttl_seconds=60.0)
    p1_thr_mgr = ThreadLeaseManager(factory, ttl_seconds=60.0)
    p2_apr_mgr = ApprovalLeaseManager(factory, worker_id="P2", ttl_seconds=60.0)
    p2_thr_mgr = ThreadLeaseManager(factory, ttl_seconds=60.0)
    dsn = _psycopg_dsn(test_settings.sqlalchemy_database_url)

    try:
        _, thread_id, apr_id = await _seed_ready_decided_approval(
            app_db_session,
            migration_db_session,
            test_settings,
            interrupt_ready=True,
        )
        await app_db_session.close()

        # P1 acquires dual leases and writes initial checkpoint
        p1 = await p1_apr_mgr.acquire_dual_leases(
            approval_id=apr_id,
            thread_lease_manager=p1_thr_mgr,
            mode="resume",
        )
        assert p1 is not None

        async with await AsyncConnection.connect(
            dsn, autocommit=True, row_factory=dict_row
        ) as conn:
            saver = FencedAsyncPostgresSaver(conn)
            cp1 = empty_checkpoint()
            cp1["channel_values"] = {"step_owner": "P1"}
            p1_cfg: RunnableConfig = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": "",
                    THREAD_LEASE_CONFIG_KEY: p1.thread_lease,
                    APPROVAL_LEASE_CONFIG_KEY: p1.approval_lease,
                }
            }
            p1_saved = await saver.aput(
                p1_cfg, cp1, {"source": "loop", "step": 1, "parents": {}}, {}
            )

            # Expire according to parametrized mode
            if expiry_mode in ("thread_only", "both"):
                await migration_db_session.execute(
                    text(
                        "UPDATE thread_execution_leases "
                        "SET lease_expires_at = clock_timestamp() - INTERVAL '5 seconds' "
                        "WHERE thread_id = :tid"
                    ),
                    {"tid": thread_id},
                )
            if expiry_mode in ("approval_only", "both"):
                await migration_db_session.execute(
                    text(
                        "UPDATE approval_requests "
                        "SET lease_expires_at = clock_timestamp() - INTERVAL '5 seconds' "
                        "WHERE approval_id = :aid"
                    ),
                    {"aid": apr_id},
                )
            await migration_db_session.commit()

            # P2 takes over the expired lease(s)
            if expiry_mode == "thread_only":
                p2_thr = await p2_thr_mgr.acquire(thread_id=thread_id, operation_type="chat")
                assert p2_thr is not None and p2_thr.lease_token != p1.thread_lease.lease_token
            elif expiry_mode == "approval_only":
                p2_apr = await p2_apr_mgr.claim_for_resume(approval_id=apr_id)
                assert p2_apr is not None and p2_apr.lease_token != p1.approval_lease.lease_token
            else:
                p2 = await p2_apr_mgr.acquire_dual_leases(
                    approval_id=apr_id,
                    thread_lease_manager=p2_thr_mgr,
                    mode="resume",
                )
                assert p2 is not None
                cp2 = empty_checkpoint()
                cp2["channel_values"] = {"step_owner": "P2"}
                p2_cfg: RunnableConfig = {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": "",
                        THREAD_LEASE_CONFIG_KEY: p2.thread_lease,
                        APPROVAL_LEASE_CONFIG_KEY: p2.approval_lease,
                    }
                }
                await saver.aput(p2_cfg, cp2, {"source": "loop", "step": 2, "parents": {}}, {})

            # Wake P1: EVERY fenced operation MUST fail!
            if expiry_mode in ("thread_only", "both"):
                assert await p1_thr_mgr.renew(p1.thread_lease) is None
            if expiry_mode in ("approval_only", "both"):
                with pytest.raises(ApprovalLeaseLostError):
                    await p1_apr_mgr.renew(p1.approval_lease)
                with pytest.raises(ApprovalLeaseLostError):
                    await p1_apr_mgr.mark_failed(p1.approval_lease, error_message="stale_p1")

            # Stale P1 cannot write dual-fenced business/audit row
            async with factory() as p1_sess:
                with pytest.raises(LeaseLostError):
                    async with p1_sess.begin():
                        await append_dual_fenced_audit_log(
                            p1_sess,
                            thread_lease=p1.thread_lease,
                            approval_lease=p1.approval_lease,
                            actor_type="system",
                            actor_id="P1",
                            action="stale_write",
                            resource_type="approval_request",
                            resource_id=apr_id,
                            trace_id="tr_stale_p1",
                        )

            # Stale P1 cannot aput or aput_writes
            cp_stale = empty_checkpoint()
            cp_stale["channel_values"] = {"step_owner": "STALE_P1"}
            with pytest.raises(LeaseLostError):
                await saver.aput(p1_cfg, cp_stale, {"source": "loop", "step": 9, "parents": {}}, {})

            stale_write_cfg: RunnableConfig = {
                "configurable": {
                    **p1_saved["configurable"],
                    THREAD_LEASE_CONFIG_KEY: p1.thread_lease,
                    APPROVAL_LEASE_CONFIG_KEY: p1.approval_lease,
                }
            }
            with pytest.raises(LeaseLostError):
                await saver.aput_writes(stale_write_cfg, [("stale", "bad")], task_id="task_stale")

            # Stale P1 releasing thread lease MUST NOT delete P2's thread lease
            if expiry_mode in ("thread_only", "both"):
                released = await p1_thr_mgr.release(p1.thread_lease)
                assert released is False
                active_token = (
                    await migration_db_session.execute(
                        text(
                            "SELECT lease_token FROM thread_execution_leases WHERE thread_id = :tid"
                        ),
                        {"tid": thread_id},
                    )
                ).scalar_one()
                assert active_token != p1.thread_lease.lease_token
    finally:
        await app_db_session.close()
        await cleanup_m1_test_tables(migration_db_session)
