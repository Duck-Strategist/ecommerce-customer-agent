"""Real PostgreSQL 16 integration tests for M2 PR-09 address change execution & replay."""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

import pytest
from sqlalchemy import event, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

import ecommerce_customer_agent.services.address_change as address_change_module
from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.audit_log import AuditLog
from ecommerce_customer_agent.db.models.confirmation import UserConfirmation
from ecommerce_customer_agent.db.models.order import Order
from ecommerce_customer_agent.db.models.user import User
from ecommerce_customer_agent.db.repositories.conversations import ConversationRepository
from ecommerce_customer_agent.db.seed import seed_all_m1
from ecommerce_customer_agent.db.session import create_session_factory
from ecommerce_customer_agent.services.address_change import (
    AddressChangeExecutionService,
    AddressChangePreparationService,
    LocalAddressIntakeService,
    compute_canonical_params_digest,
)
from ecommerce_customer_agent.services.conversation_service import ConversationService
from ecommerce_customer_agent.services.thread_lease import LeaseLostError, ThreadLeaseManager
from ecommerce_customer_agent.tools.address_change import execute_address_change

_CUSTOMER_A = Principal(user_id="USER-A", role="customer", scope="demo-store")
_CUSTOMER_B = Principal(user_id="USER-B", role="customer", scope="demo-store")

_M3_TABLES = (
    "after_sales_tickets",
    "risk_assessments",
    "approval_requests",
    "approval_decisions",
    "handoff_tickets",
)


async def _create_conversation(
    session: AsyncSession,
    principal: Principal,
    settings: Settings,
) -> tuple[str, str]:
    conv_svc = ConversationService(
        ConversationRepository(session),
        hmac_secret=settings.hmac_signing_secret.get_secret_value(),
    )
    conv = await conv_svc.create_conversation(principal)
    await session.commit()
    return conv.conversation_id, conv.thread_id


async def _cleanup_execution_test_rows(
    migration_session: AsyncSession,
    *,
    conversation_ids: list[str],
    thread_ids: list[str],
    trace_ids: list[str],
    restore_order_id: str | None = None,
    restore_order_status: str | None = None,
    restore_order_address: str | None = None,
) -> None:
    if restore_order_id is not None and restore_order_status is not None and restore_order_address:
        await migration_session.execute(
            text(
                """
                UPDATE orders
                SET status = :status,
                    shipping_address = :addr,
                    updated_at = clock_timestamp()
                WHERE order_id = :order_id
                """
            ),
            {
                "status": restore_order_status,
                "addr": restore_order_address,
                "order_id": restore_order_id,
            },
        )
    if conversation_ids:
        await migration_session.execute(
            text("DELETE FROM user_confirmations WHERE conversation_id = ANY(:cids)"),
            {"cids": conversation_ids},
        )
        await migration_session.execute(
            text("DELETE FROM messages WHERE conversation_id = ANY(:cids)"),
            {"cids": conversation_ids},
        )
    if thread_ids:
        await migration_session.execute(
            text("DELETE FROM thread_execution_leases WHERE thread_id = ANY(:tids)"),
            {"tids": thread_ids},
        )
    if conversation_ids:
        await migration_session.execute(
            text("DELETE FROM conversations WHERE conversation_id = ANY(:cids)"),
            {"cids": conversation_ids},
        )
    if trace_ids:
        await migration_session.execute(
            text("DELETE FROM audit_logs WHERE trace_id = ANY(:trids)"),
            {"trids": trace_ids},
        )
    await migration_session.commit()


async def test_concurrent_sessions_racing_on_same_order_at_most_one_succeeds(
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
) -> None:
    """Two concurrent sessions with the same original address digest race on ORD-1001."""
    cipher = AddressCipher.from_settings(test_settings)
    await seed_all_m1(app_db_session, cipher)

    orig_order = (
        await app_db_session.execute(select(Order).where(Order.order_id == "ORD-1001"))
    ).scalar_one()
    orig_status = orig_order.status
    orig_shipping_ct = orig_order.shipping_address

    orig_user = (
        await app_db_session.execute(select(User).where(User.user_id == "USER-A"))
    ).scalar_one()
    orig_default_address_ct = orig_user.default_address

    conv_1, thread_1 = await _create_conversation(app_db_session, _CUSTOMER_A, test_settings)
    conv_2, thread_2 = await _create_conversation(app_db_session, _CUSTOMER_A, test_settings)
    trace_ids = [f"trace-pr09-race-{i}-{uuid.uuid4().hex[:6]}" for i in range(4)]

    factory = create_session_factory(app_db_engine)
    lease_mgr = ThreadLeaseManager(factory)
    lease_1 = await lease_mgr.acquire(thread_1, owner="worker-race-1")
    lease_2 = await lease_mgr.acquire(thread_2, owner="worker-race-2")
    assert lease_1 is not None and lease_2 is not None

    raw_street_1 = "科技园南区8栋1203室"
    raw_street_2 = "张江高科技园区科苑路88号A座601室"
    raw_phone_1 = "13800138001"
    raw_phone_2 = "13900139002"

    executed_sql: list[str] = []

    def _capture_sql(_conn: object, _cursor: object, statement: str, *_args: object) -> None:
        executed_sql.append(statement.lower())

    event.listen(app_db_engine.sync_engine, "before_cursor_execute", _capture_sql)
    try:
        intake_svc = LocalAddressIntakeService.from_settings(test_settings)
        prep_svc = AddressChangePreparationService.from_settings(factory, test_settings)
        exec_svc = AddressChangeExecutionService.from_settings(factory, test_settings)

        intake_1 = intake_svc.parse_user_message(
            f"把 ORD-1001 改到广东省深圳市南山区{raw_street_1}，电话{raw_phone_1}"
        )
        intake_2 = intake_svc.parse_user_message(
            f"把 ORD-1001 改到上海市浦东新区{raw_street_2}，电话{raw_phone_2}"
        )

        prep_1 = await prep_svc.prepare_confirmation(
            principal=_CUSTOMER_A,
            conversation_id=conv_1,
            source_client_message_id="race-prep-1",
            lease=lease_1,
            order_id="ORD-1001",
            intake=intake_1,
            trace_id=trace_ids[0],
        )
        prep_2 = await prep_svc.prepare_confirmation(
            principal=_CUSTOMER_A,
            conversation_id=conv_2,
            source_client_message_id="race-prep-2",
            lease=lease_2,
            order_id="ORD-1001",
            intake=intake_2,
            trace_id=trace_ids[1],
        )
        assert prep_1.ok and prep_1.confirmation_id is not None
        assert prep_2.ok and prep_2.confirmation_id is not None

        # Race both executions concurrently against real PostgreSQL 16
        res_1, res_2 = await asyncio.gather(
            exec_svc.execute_address_change(
                principal=_CUSTOMER_A,
                conversation_id=conv_1,
                consumed_client_message_id="race-confirm-1",
                lease=lease_1,
                trace_id=trace_ids[2],
                confirmation_id=prep_1.confirmation_id,
            ),
            exec_svc.execute_address_change(
                principal=_CUSTOMER_A,
                conversation_id=conv_2,
                consumed_client_message_id="race-confirm-2",
                lease=lease_2,
                trace_id=trace_ids[3],
                confirmation_id=prep_2.confirmation_id,
            ),
        )

        winners = [r for r in (res_1, res_2) if r.ok]
        losers = [r for r in (res_1, res_2) if not r.ok]
        assert len(winners) == 1, f"Expected exactly 1 winner, got {res_1}, {res_2}"
        assert len(losers) == 1

        winner = winners[0]
        loser = losers[0]
        assert winner.confirmation_status == "confirmed"
        assert winner.replayed is False
        assert winner.audit_id is not None

        assert loser.error_code == "original_address_changed"
        assert loser.confirmation_status == "invalidated"
        assert loser.requires_reconfirmation is True

        # Verify DB state: order updated to winner's address, users.default_address UNCHANGED
        async with factory() as verify_session:
            updated_order = (
                await verify_session.execute(select(Order).where(Order.order_id == "ORD-1001"))
            ).scalar_one()
            decrypted_order_addr = cipher.decrypt(updated_order.shipping_address)
            if winner.confirmation_id == prep_1.confirmation_id:
                assert raw_street_1 in decrypted_order_addr
                assert raw_street_2 not in decrypted_order_addr
            else:
                assert raw_street_2 in decrypted_order_addr
                assert raw_street_1 not in decrypted_order_addr

            user_after = (
                await verify_session.execute(select(User).where(User.user_id == "USER-A"))
            ).scalar_one()
            assert user_after.default_address == orig_default_address_ct

            # Exactly 1 address_change_executed audit row across both traces, with zero raw PII
            exec_audits = (
                (
                    await verify_session.execute(
                        select(AuditLog).where(
                            AuditLog.action == "address_change_executed",
                            AuditLog.trace_id.in_(trace_ids),
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(exec_audits) == 1
            audit_dump = json.dumps(exec_audits[0].detail, ensure_ascii=False)
            for secret in (raw_street_1, raw_street_2, raw_phone_1, raw_phone_2, "enc:v1:"):
                assert secret not in audit_dump

        # Zero queries to unmigrated M3 tables
        for stmt in executed_sql:
            for m3_table in _M3_TABLES:
                assert m3_table not in stmt, f"Unexpected M3 table query: {m3_table}"
    finally:
        event.remove(app_db_engine.sync_engine, "before_cursor_execute", _capture_sql)
        await lease_mgr.release(lease_1)
        await lease_mgr.release(lease_2)
        await _cleanup_execution_test_rows(
            migration_db_session,
            conversation_ids=[conv_1, conv_2],
            thread_ids=[thread_1, thread_2],
            trace_ids=trace_ids,
            restore_order_id="ORD-1001",
            restore_order_status=orig_status,
            restore_order_address=orig_shipping_ct,
        )


async def test_expiry_shipped_param_change_and_tampering_reject_without_updating_order(
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
) -> None:
    """Verify expiry, shipped order, parameter mismatch, HMAC & ciphertext tampering."""
    cipher = AddressCipher.from_settings(test_settings)
    await seed_all_m1(app_db_session, cipher)

    orig_order = (
        await app_db_session.execute(select(Order).where(Order.order_id == "ORD-1001"))
    ).scalar_one()
    orig_status = orig_order.status
    orig_shipping_ct = orig_order.shipping_address

    conv_id, thread_id = await _create_conversation(app_db_session, _CUSTOMER_A, test_settings)
    trace_ids = [f"trace-pr09-guard-{i}-{uuid.uuid4().hex[:6]}" for i in range(12)]

    factory = create_session_factory(app_db_engine)
    lease_mgr = ThreadLeaseManager(factory)
    lease = await lease_mgr.acquire(thread_id, owner="worker-guards")
    assert lease is not None

    try:
        intake_svc = LocalAddressIntakeService.from_settings(test_settings)
        prep_svc = AddressChangePreparationService.from_settings(factory, test_settings)
        exec_svc = AddressChangeExecutionService.from_settings(factory, test_settings)
        intake = intake_svc.parse_user_message(
            "把 ORD-1001 改到广东省深圳市南山区科技园南区8栋1203室"
        )
        assert intake.normalized_address is not None

        # 1. Expired confirmation -> transitioned to status='expired', order unchanged
        p_exp = await prep_svc.prepare_confirmation(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            source_client_message_id="guard-prep-exp",
            lease=lease,
            order_id="ORD-1001",
            intake=intake,
            trace_id=trace_ids[0],
        )
        assert p_exp.ok and p_exp.confirmation_id is not None
        await migration_db_session.execute(
            text(
                """
                UPDATE user_confirmations
                SET expires_at = clock_timestamp() - INTERVAL '5 seconds'
                WHERE confirmation_id = :cid
                """
            ),
            {"cid": p_exp.confirmation_id},
        )
        await migration_db_session.commit()

        # Re-sign payload_hash for the new expires_at so HMAC passes and expiry check runs
        # (Alternatively: verify that even if expires_at was already in the past from prep,
        #  we test expiry cleanly with a short-lived TTL or by re-computing HMAC.)
        async with factory() as s:
            row = (
                await s.execute(
                    select(UserConfirmation).where(
                        UserConfirmation.confirmation_id == p_exp.confirmation_id
                    )
                )
            ).scalar_one()
            dec = prep_svc.decrypt_pending_address(row)
            snap = address_change_module.build_confirmation_snapshot(
                user_id=row.user_id,
                conversation_id=row.conversation_id,
                action_id=row.action_id,
                action_type=row.action_type,
                order_id="ORD-1001",
                original_address_digest=str(row.action_payload["original_address_digest"]),
                new_address_params=dec.canonical_params(),
                policy_version=str(row.action_payload["policy_version"]),
                expires_at=row.expires_at,
            )
            new_hmac = address_change_module.compute_confirmation_snapshot_hmac(
                snap,
                hmac_secret=test_settings.hmac_signing_secret.get_secret_value(),
            )
        await migration_db_session.execute(
            text("UPDATE user_confirmations SET payload_hash = :h WHERE confirmation_id = :cid"),
            {"h": new_hmac, "cid": p_exp.confirmation_id},
        )
        await migration_db_session.commit()

        res_exp = await exec_svc.execute_address_change(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            consumed_client_message_id="guard-exec-exp",
            lease=lease,
            trace_id=trace_ids[1],
            confirmation_id=p_exp.confirmation_id,
        )
        assert not res_exp.ok
        assert res_exp.error_code == "confirmation_expired"
        assert res_exp.confirmation_status == "expired"

        async with factory() as s:
            row_after = (
                await s.execute(
                    select(UserConfirmation).where(
                        UserConfirmation.confirmation_id == p_exp.confirmation_id
                    )
                )
            ).scalar_one()
            assert row_after.status == "expired"

        # 2. HMAC signature tampering -> rejected, order unchanged
        p_hmac = await prep_svc.prepare_confirmation(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            source_client_message_id="guard-prep-hmac",
            lease=lease,
            order_id="ORD-1001",
            intake=intake,
            trace_id=trace_ids[2],
        )
        assert p_hmac.ok and p_hmac.confirmation_id is not None
        await migration_db_session.execute(
            text("UPDATE user_confirmations SET payload_hash = :h WHERE confirmation_id = :cid"),
            {"h": "f" * 64, "cid": p_hmac.confirmation_id},
        )
        await migration_db_session.commit()

        res_hmac = await exec_svc.execute_address_change(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            consumed_client_message_id="guard-exec-hmac",
            lease=lease,
            trace_id=trace_ids[3],
            confirmation_id=p_hmac.confirmation_id,
        )
        assert not res_hmac.ok
        assert res_hmac.error_code == "confirmation_integrity_failed"

        # 3. Ciphertext tampering -> rejected, order unchanged
        p_ct = await prep_svc.prepare_confirmation(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            source_client_message_id="guard-prep-ct",
            lease=lease,
            order_id="ORD-1001",
            intake=intake,
            trace_id=trace_ids[4],
        )
        assert p_ct.ok and p_ct.confirmation_id is not None
        await migration_db_session.execute(
            text(
                """
                UPDATE user_confirmations
                SET action_payload = jsonb_set(
                    action_payload,
                    '{new_address_ciphertext}',
                    '"enc:v1:corrupted-token"'::jsonb
                )
                WHERE confirmation_id = :cid
                """
            ),
            {"cid": p_ct.confirmation_id},
        )
        await migration_db_session.commit()

        res_ct = await exec_svc.execute_address_change(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            consumed_client_message_id="guard-exec-ct",
            lease=lease,
            trace_id=trace_ids[5],
            confirmation_id=p_ct.confirmation_id,
        )
        assert not res_ct.ok
        assert res_ct.error_code == "confirmation_integrity_failed"

        # 4. Parameter digest changed -> invalidated & requires reconfirmation
        p_param = await prep_svc.prepare_confirmation(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            source_client_message_id="guard-prep-param",
            lease=lease,
            order_id="ORD-1001",
            intake=intake,
            trace_id=trace_ids[6],
        )
        assert p_param.ok and p_param.confirmation_id is not None
        different_digest = compute_canonical_params_digest(
            {**intake.normalized_address.canonical_params(), "detail": "科技园南区9栋999室"}
        )
        res_param = await exec_svc.execute_address_change(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            consumed_client_message_id="guard-exec-param",
            lease=lease,
            trace_id=trace_ids[7],
            confirmation_id=p_param.confirmation_id,
            expected_new_address_digest=different_digest,
        )
        assert not res_param.ok
        assert res_param.error_code == "parameters_changed"
        assert res_param.confirmation_status == "invalidated"
        assert res_param.requires_reconfirmation is True

        # 5. Order shipped before confirmation -> invalidated with carrier guidance
        p_ship = await prep_svc.prepare_confirmation(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            source_client_message_id="guard-prep-ship",
            lease=lease,
            order_id="ORD-1001",
            intake=intake,
            trace_id=trace_ids[8],
        )
        assert p_ship.ok and p_ship.confirmation_id is not None
        await migration_db_session.execute(
            text("UPDATE orders SET status = 'shipped' WHERE order_id = 'ORD-1001'")
        )
        await migration_db_session.commit()

        res_ship = await exec_svc.execute_address_change(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            consumed_client_message_id="guard-exec-ship",
            lease=lease,
            trace_id=trace_ids[9],
            confirmation_id=p_ship.confirmation_id,
        )
        assert not res_ship.ok
        assert res_ship.error_code == "order_already_shipped"
        assert res_ship.confirmation_status == "invalidated"
        assert "承运商" in res_ship.summary

        # Verify order shipping_address remained untouched throughout all 5 rejection cases
        async with factory() as s:
            order_after = (
                await s.execute(select(Order).where(Order.order_id == "ORD-1001"))
            ).scalar_one()
            assert order_after.shipping_address == orig_shipping_ct

            exec_audits = (
                (
                    await s.execute(
                        select(AuditLog).where(
                            AuditLog.action == "address_change_executed",
                            AuditLog.trace_id.in_(trace_ids),
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(exec_audits) == 0
    finally:
        await lease_mgr.release(lease)
        await _cleanup_execution_test_rows(
            migration_db_session,
            conversation_ids=[conv_id],
            thread_ids=[thread_id],
            trace_ids=trace_ids,
            restore_order_id="ORD-1001",
            restore_order_status=orig_status,
            restore_order_address=orig_shipping_ct,
        )


async def test_audit_write_exception_rolls_back_entire_transaction_and_lease_loss_blocks_write(
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inject audit exception -> full rollback; then simulate lease takeover -> LeaseLostError."""
    cipher = AddressCipher.from_settings(test_settings)
    await seed_all_m1(app_db_session, cipher)

    orig_order = (
        await app_db_session.execute(select(Order).where(Order.order_id == "ORD-1001"))
    ).scalar_one()
    orig_status = orig_order.status
    orig_shipping_ct = orig_order.shipping_address

    conv_id, thread_id = await _create_conversation(app_db_session, _CUSTOMER_A, test_settings)
    trace_ids = [f"trace-pr09-rb-{i}-{uuid.uuid4().hex[:6]}" for i in range(4)]

    factory = create_session_factory(app_db_engine)
    lease_mgr = ThreadLeaseManager(factory)
    lease_1 = await lease_mgr.acquire(thread_id, owner="worker-1")
    assert lease_1 is not None
    lease_2 = None

    try:
        intake_svc = LocalAddressIntakeService.from_settings(test_settings)
        prep_svc = AddressChangePreparationService.from_settings(factory, test_settings)
        exec_svc = AddressChangeExecutionService.from_settings(factory, test_settings)
        intake = intake_svc.parse_user_message(
            "把 ORD-1001 改到广东省深圳市南山区科技园南区8栋1203室"
        )
        prep = await prep_svc.prepare_confirmation(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            source_client_message_id="rb-prep-1",
            lease=lease_1,
            order_id="ORD-1001",
            intake=intake,
            trace_id=trace_ids[0],
        )
        assert prep.ok and prep.confirmation_id is not None

        # 1. Inject exception during audit write -> entire tx rolls back!
        original_append = address_change_module.append_fenced_audit_log

        async def _failing_audit(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("injected audit write failure")

        monkeypatch.setattr(address_change_module, "append_fenced_audit_log", _failing_audit)
        with pytest.raises(RuntimeError, match="injected audit write failure"):
            await exec_svc.execute_address_change(
                principal=_CUSTOMER_A,
                conversation_id=conv_id,
                consumed_client_message_id="rb-confirm-1",
                lease=lease_1,
                trace_id=trace_ids[1],
                confirmation_id=prep.confirmation_id,
            )
        monkeypatch.setattr(address_change_module, "append_fenced_audit_log", original_append)

        # Verify rollback: confirmation still pending, order unchanged, 0 success audits
        async with factory() as s:
            conf_row = (
                await s.execute(
                    select(UserConfirmation).where(
                        UserConfirmation.confirmation_id == prep.confirmation_id
                    )
                )
            ).scalar_one()
            assert conf_row.status == "pending"
            assert conf_row.consumed_client_message_id is None
            assert conf_row.confirmed_at is None

            order_row = (
                await s.execute(select(Order).where(Order.order_id == "ORD-1001"))
            ).scalar_one()
            assert order_row.shipping_address == orig_shipping_ct

            audits = (
                (
                    await s.execute(
                        select(AuditLog).where(
                            AuditLog.action == "address_change_executed",
                            AuditLog.trace_id == trace_ids[1],
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(audits) == 0

        # 2. Simulate lease takeover by worker-2 -> old worker-1 gets LeaseLostError
        await migration_db_session.execute(
            text(
                """
                UPDATE thread_execution_leases
                SET lease_expires_at = clock_timestamp() - INTERVAL '1 second'
                WHERE thread_id = :tid
                """
            ),
            {"tid": thread_id},
        )
        await migration_db_session.commit()
        lease_2 = await lease_mgr.acquire(thread_id, owner="worker-2")
        assert lease_2 is not None
        assert lease_2.lease_token != lease_1.lease_token

        with pytest.raises(LeaseLostError):
            await exec_svc.execute_address_change(
                principal=_CUSTOMER_A,
                conversation_id=conv_id,
                consumed_client_message_id="rb-confirm-2",
                lease=lease_1,
                trace_id=trace_ids[2],
                confirmation_id=prep.confirmation_id,
            )

        # Confirm stale worker did not mutate DB
        async with factory() as s:
            conf_row = (
                await s.execute(
                    select(UserConfirmation).where(
                        UserConfirmation.confirmation_id == prep.confirmation_id
                    )
                )
            ).scalar_one()
            assert conf_row.status == "pending"
            order_row = (
                await s.execute(select(Order).where(Order.order_id == "ORD-1001"))
            ).scalar_one()
            assert order_row.shipping_address == orig_shipping_ct
    finally:
        await lease_mgr.release(lease_1)
        if lease_2 is not None:
            await lease_mgr.release(lease_2)
        await _cleanup_execution_test_rows(
            migration_db_session,
            conversation_ids=[conv_id],
            thread_ids=[thread_id],
            trace_ids=trace_ids,
            restore_order_id="ORD-1001",
            restore_order_status=orig_status,
            restore_order_address=orig_shipping_ct,
        )


async def test_explicit_decline_and_post_commit_crash_replay_after_subsequent_mutation(
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
) -> None:
    """Verify explicit decline and exact business replay even after a 2nd address change."""
    cipher = AddressCipher.from_settings(test_settings)
    await seed_all_m1(app_db_session, cipher)

    orig_order = (
        await app_db_session.execute(select(Order).where(Order.order_id == "ORD-1001"))
    ).scalar_one()
    orig_status = orig_order.status
    orig_shipping_ct = orig_order.shipping_address

    conv_id, thread_id = await _create_conversation(app_db_session, _CUSTOMER_A, test_settings)
    trace_ids = [f"trace-pr09-replay-{i}-{uuid.uuid4().hex[:6]}" for i in range(10)]

    factory = create_session_factory(app_db_engine)
    lease_mgr = ThreadLeaseManager(factory)
    lease = await lease_mgr.acquire(thread_id, owner="worker-replay")
    assert lease is not None

    try:
        intake_svc = LocalAddressIntakeService.from_settings(test_settings)
        prep_svc = AddressChangePreparationService.from_settings(factory, test_settings)
        exec_svc = AddressChangeExecutionService.from_settings(factory, test_settings)

        # 1. Explicit decline flow: marks status='declined', NEVER updates order
        intake_decline = intake_svc.parse_user_message(
            "把 ORD-1001 改到浙江省杭州市西湖区文三路100号501室"
        )
        p_dec = await prep_svc.prepare_confirmation(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            source_client_message_id="turn-prep-decline",
            lease=lease,
            order_id="ORD-1001",
            intake=intake_decline,
            trace_id=trace_ids[0],
        )
        assert p_dec.ok and p_dec.confirmation_id is not None

        dec_res = await exec_svc.decline_address_change_confirmation(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            consumed_client_message_id="turn-decline-1",
            lease=lease,
            trace_id=trace_ids[1],
        )
        assert dec_res.ok
        assert dec_res.confirmation_status == "declined"
        assert dec_res.replayed is False
        assert dec_res.audit_id is not None

        # Same turn replay of decline is idempotent
        dec_replay = await exec_svc.decline_address_change_confirmation(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            consumed_client_message_id="turn-decline-1",
            lease=lease,
            trace_id=trace_ids[2],
            confirmation_id=p_dec.confirmation_id,
        )
        assert dec_replay.ok and dec_replay.replayed is True

        async with factory() as s:
            order_after_decline = (
                await s.execute(select(Order).where(Order.order_id == "ORD-1001"))
            ).scalar_one()
            assert order_after_decline.shipping_address == orig_shipping_ct

        # 2. First address change: A -> B (Shenzhen) via tool wrapper
        intake_b = intake_svc.parse_user_message(
            "把 ORD-1001 改到广东省深圳市南山区科技园南区8栋1203室"
        )
        p1 = await prep_svc.prepare_confirmation(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            source_client_message_id="turn-prep-1",
            lease=lease,
            order_id="ORD-1001",
            intake=intake_b,
            trace_id=trace_ids[3],
        )
        assert p1.ok and p1.confirmation_id is not None and p1.action_id is not None

        tool_res_1 = await execute_address_change(
            {"confirmation_id": p1.confirmation_id},
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            consumed_client_message_id="turn-confirm-1",
            lease=lease,
            trace_id=trace_ids[4],
            server_verified_confirmation=True,
            service=exec_svc,
        )
        assert tool_res_1.ok and tool_res_1.data is not None
        assert tool_res_1.data["replayed"] is False
        first_orig_masked = tool_res_1.data["original_address_masked"]
        first_new_masked = tool_res_1.data["new_address_masked"]
        first_audit_id = tool_res_1.data["audit_id"]
        assert "深圳市南山区***" in first_new_masked

        # 3. Second address change: B -> C (Shanghai), mutating orders.shipping_address AGAIN
        intake_c = intake_svc.parse_user_message("再把 ORD-1001 改到上海市浦东新区张江路99号601室")
        p2 = await prep_svc.prepare_confirmation(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            source_client_message_id="turn-prep-2",
            lease=lease,
            order_id="ORD-1001",
            intake=intake_c,
            trace_id=trace_ids[5],
        )
        assert p2.ok and p2.confirmation_id is not None

        res_2 = await exec_svc.execute_address_change(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            consumed_client_message_id="turn-confirm-2",
            lease=lease,
            trace_id=trace_ids[6],
            confirmation_id=p2.confirmation_id,
        )
        assert res_2.ok and res_2.replayed is False
        assert res_2.new_address_masked == "上海市浦东新区***"

        # 4. Post-commit crash & replay of ORIGINAL consuming turn ("turn-confirm-1"):
        #    MUST reconstruct exact result of execution #1 (A -> B, NOT C!), zero new audits!
        recovered = await exec_svc.recover_committed_address_change(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            action_id=p1.action_id,
            consumed_client_message_id="turn-confirm-1",
        )
        assert recovered is not None
        assert recovered.ok is True
        assert recovered.replayed is True
        assert recovered.audit_id == first_audit_id
        assert recovered.original_address_masked == first_orig_masked
        assert recovered.new_address_masked == first_new_masked
        assert "上海" not in (recovered.new_address_masked or "")

        replayed_via_exec = await exec_svc.execute_address_change(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            consumed_client_message_id="turn-confirm-1",
            lease=lease,
            trace_id=trace_ids[7],
            confirmation_id=p1.confirmation_id,
        )
        assert replayed_via_exec.ok is True
        assert replayed_via_exec.replayed is True
        assert replayed_via_exec.audit_id == first_audit_id
        assert replayed_via_exec.original_address_masked == first_orig_masked
        assert replayed_via_exec.new_address_masked == first_new_masked

        # 5. Different turn MUST NOT replay or consume already-confirmed action_id
        other_recover = await exec_svc.recover_committed_address_change(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            action_id=p1.action_id,
            consumed_client_message_id="turn-other-99",
        )
        assert other_recover is None

        other_exec = await exec_svc.execute_address_change(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            consumed_client_message_id="turn-other-99",
            lease=lease,
            trace_id=trace_ids[8],
            confirmation_id=p1.confirmation_id,
        )
        assert not other_exec.ok
        assert other_exec.error_code == "confirmation_already_consumed"

        # 6. Verify DB invariants: order stays at C, only 2 executed audit rows total
        async with factory() as s:
            final_order = (
                await s.execute(select(Order).where(Order.order_id == "ORD-1001"))
            ).scalar_one()
            assert "张江路99号601室" in cipher.decrypt(final_order.shipping_address)

            exec_audits = (
                (
                    await s.execute(
                        select(AuditLog).where(
                            AuditLog.action == "address_change_executed",
                            AuditLog.trace_id.in_(trace_ids),
                        )
                    )
                )
                .scalars()
                .all()
            )
            assert len(exec_audits) == 2
    finally:
        await lease_mgr.release(lease)
        await _cleanup_execution_test_rows(
            migration_db_session,
            conversation_ids=[conv_id],
            thread_ids=[thread_id],
            trace_ids=trace_ids,
            restore_order_id="ORD-1001",
            restore_order_status=orig_status,
            restore_order_address=orig_shipping_ct,
        )
