"""Real PostgreSQL 16 integration tests for M2 PR-08 address change confirmations."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import event, select, text
from sqlalchemy.exc import IntegrityError, ProgrammingError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher, AddressCipherError
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.m2_shipment_seed import seed_m2_shipment_samples
from ecommerce_customer_agent.db.models.audit_log import AuditLog
from ecommerce_customer_agent.db.models.confirmation import UserConfirmation
from ecommerce_customer_agent.db.models.order import Order
from ecommerce_customer_agent.db.repositories.conversations import ConversationRepository
from ecommerce_customer_agent.db.seed import seed_all_m1
from ecommerce_customer_agent.db.session import create_session_factory
from ecommerce_customer_agent.services.address_change import (
    AddressChangePreparationService,
    ConfirmationIdempotencyConflictError,
    ConversationNotFoundError,
    LocalAddressIntakeService,
    UnsupportedConfirmationActionError,
)
from ecommerce_customer_agent.services.conversation_service import ConversationService
from ecommerce_customer_agent.services.thread_lease import LeaseLostError, ThreadLeaseManager
from ecommerce_customer_agent.tools.address_change import prepare_address_change_confirmation

_CUSTOMER_A = Principal(user_id="USER-A", role="customer", scope="demo-store")
_CUSTOMER_B = Principal(user_id="USER-B", role="customer", scope="demo-store")
_REVIEWER = Principal(user_id="REV-1", role="reviewer", scope="demo-store")

_M3_TABLES = (
    "after_sales_tickets",
    "risk_assessments",
    "approval_requests",
    "approval_decisions",
    "handoff_tickets",
)


async def _cleanup_confirmation_test_rows(
    migration_session: AsyncSession,
    *,
    conversation_ids: list[str],
    thread_ids: list[str],
    trace_ids: list[str],
) -> None:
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


async def test_user_confirmations_constraints_least_privilege_and_zero_m3_queries(
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
) -> None:
    cipher = AddressCipher.from_settings(test_settings)
    await seed_all_m1(app_db_session, cipher)
    conv_id, thread_id = await _create_conversation(app_db_session, _CUSTOMER_A, test_settings)
    trace_id = f"trace-pr08-{uuid.uuid4().hex[:8]}"

    factory = create_session_factory(app_db_engine)
    lease_mgr = ThreadLeaseManager(factory)
    lease = await lease_mgr.acquire(thread_id, owner="test-pr08-schema")
    assert lease is not None

    executed_sql: list[str] = []

    def _capture_sql(_conn: object, _cursor: object, statement: str, *_args: object) -> None:
        executed_sql.append(statement.lower())

    event.listen(app_db_engine.sync_engine, "before_cursor_execute", _capture_sql)
    try:
        prep_svc = AddressChangePreparationService.from_settings(factory, test_settings)
        intake_svc = LocalAddressIntakeService.from_settings(test_settings)
        intake = intake_svc.parse_user_message(
            "帮我把 ORD-1001 改到广东省深圳市南山区科技园南区8栋1203室，电话13800138000"
        )
        res = await prep_svc.prepare_confirmation(
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            source_client_message_id="turn-schema-1",
            lease=lease,
            order_id="ORD-1001",
            intake=intake,
            trace_id=trace_id,
        )
        assert res.ok and res.confirmation_id is not None

        # 1. Zero queries to unmigrated M3 tables
        for stmt in executed_sql:
            for m3_table in _M3_TABLES:
                assert m3_table not in stmt, f"Unexpected M3 table query: {m3_table}"

        # 2. Least-privilege check: db_app_role cannot DELETE from user_confirmations
        with pytest.raises(ProgrammingError):
            await app_db_session.execute(
                text("DELETE FROM user_confirmations WHERE confirmation_id = :cid"),
                {"cid": res.confirmation_id},
            )
        await app_db_session.rollback()

        # 3. Unique constraint on (conversation_id, source_client_message_id)
        dup_source = UserConfirmation(
            confirmation_id=f"CNF-{uuid.uuid4().hex[:12]}",
            conversation_id=conv_id,
            user_id="USER-A",
            action_id=f"ACT-{uuid.uuid4().hex[:12]}",
            action_type="address_change",
            source_client_message_id="turn-schema-1",
            action_payload={"order_id": "ORD-1001"},
            payload_hash="h" * 64,
            status="pending",
            expires_at=datetime.now(UTC) + timedelta(minutes=10),
        )
        app_db_session.add(dup_source)
        with pytest.raises(IntegrityError):
            await app_db_session.flush()
        await app_db_session.rollback()

        # 4. Unique constraint on action_id
        dup_action = UserConfirmation(
            confirmation_id=f"CNF-{uuid.uuid4().hex[:12]}",
            conversation_id=conv_id,
            user_id="USER-A",
            action_id=res.action_id or "",
            action_type="address_change",
            source_client_message_id="turn-schema-2",
            action_payload={"order_id": "ORD-1001"},
            payload_hash="h" * 64,
            status="pending",
            expires_at=datetime.now(UTC) + timedelta(minutes=10),
        )
        app_db_session.add(dup_action)
        with pytest.raises(IntegrityError):
            await app_db_session.flush()
        await app_db_session.rollback()
    finally:
        event.remove(app_db_engine.sync_engine, "before_cursor_execute", _capture_sql)
        await lease_mgr.release(lease)
        await _cleanup_confirmation_test_rows(
            migration_db_session,
            conversation_ids=[conv_id],
            thread_ids=[thread_id],
            trace_ids=[trace_id],
        )


async def test_idempotency_conflict_replacement_and_encryption_on_pg(
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
) -> None:
    cipher = AddressCipher.from_settings(test_settings)
    await seed_all_m1(app_db_session, cipher)
    conv_id, thread_id = await _create_conversation(app_db_session, _CUSTOMER_A, test_settings)
    trace_ids = [f"trace-pr08-{i}-{uuid.uuid4().hex[:6]}" for i in range(4)]

    # Capture original order shipping_address ciphertext before any preparation
    orig_order = (
        await app_db_session.execute(select(Order).where(Order.order_id == "ORD-1001"))
    ).scalar_one()
    original_order_shipping_ciphertext = orig_order.shipping_address

    factory = create_session_factory(app_db_engine)
    lease_mgr = ThreadLeaseManager(factory)
    lease = await lease_mgr.acquire(thread_id, owner="test-pr08-idem")
    assert lease is not None

    raw_street_1 = "科技园南区8栋1203室"
    raw_phone_1 = "13800138000"
    raw_street_2 = "张江高科技园区科苑路88号A座601室"

    try:
        prep_svc = AddressChangePreparationService.from_settings(factory, test_settings)
        intake_svc = LocalAddressIntakeService.from_settings(test_settings)

        # 1. Initial preparation for ORD-1001
        intake_1 = intake_svc.parse_user_message(
            f"请把订单 ORD-1001 改到广东省深圳市南山区{raw_street_1}，收件人张三，电话{raw_phone_1}"
        )
        tool_res_1 = await prepare_address_change_confirmation(
            {"order_id": "ORD-1001"},
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            source_client_message_id="turn-idem-1",
            lease=lease,
            intake=intake_1,
            trace_id=trace_ids[0],
            service=prep_svc,
        )
        assert tool_res_1.ok
        assert tool_res_1.data is not None
        first_conf_id = tool_res_1.data["confirmation_id"]
        first_action_id = tool_res_1.data["action_id"]
        first_expires_at = tool_res_1.data["expires_at"]
        assert tool_res_1.data["replayed"] is False

        # Tool output MUST NOT contain raw address, phone, or ciphertext
        tool_dump = json.dumps(tool_res_1.model_dump(mode="json"), ensure_ascii=False)
        assert raw_street_1 not in tool_dump
        assert raw_phone_1 not in tool_dump
        assert "enc:v1:" not in tool_dump

        # Verify stored row in PG: ciphertext decrypts cleanly & HMAC verifies
        stored_1 = (
            await app_db_session.execute(
                select(UserConfirmation).where(UserConfirmation.confirmation_id == first_conf_id)
            )
        ).scalar_one()
        assert stored_1.status == "pending"
        assert stored_1.action_payload["new_address_ciphertext"].startswith("enc:v1:")
        # Ensure plaintext street/phone do NOT appear anywhere in action_payload JSON
        payload_json = json.dumps(stored_1.action_payload, ensure_ascii=False)
        assert raw_street_1 not in payload_json
        assert raw_phone_1 not in payload_json

        # Authorized decryption & HMAC verification succeed
        decrypted = prep_svc.decrypt_pending_address(stored_1)
        assert decrypted.detail == raw_street_1
        assert decrypted.recipient_phone == raw_phone_1
        assert prep_svc.verify_confirmation_hmac(stored_1)

        # Expiration is ~10 minutes from created_at (PG clock_timestamp)
        delta_seconds = (stored_1.expires_at - stored_1.created_at).total_seconds()
        assert 595 <= delta_seconds <= 605

        # Audit log contains ONLY masked values (zero raw address/phone/ciphertext)
        audit_row = (
            await app_db_session.execute(select(AuditLog).where(AuditLog.trace_id == trace_ids[0]))
        ).scalar_one()
        audit_json = json.dumps(audit_row.detail, ensure_ascii=False)
        assert raw_street_1 not in audit_json
        assert raw_phone_1 not in audit_json
        assert "enc:v1:" not in audit_json

        # 2. Same source_client_message_id retry (with equivalent fullwidth/spaced address)
        intake_1_retry = intake_svc.parse_user_message(
            "请把订单 ORD-1001 改到 广东 深圳市 南山区 "
            "科技园南区８栋１２０３室，收件人张三，电话13800138000"
        )
        tool_res_retry = await prepare_address_change_confirmation(
            {"order_id": "ORD-1001"},
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            source_client_message_id="turn-idem-1",
            lease=lease,
            intake=intake_1_retry,
            trace_id=trace_ids[1],
            service=prep_svc,
        )
        assert tool_res_retry.ok
        assert tool_res_retry.data is not None
        assert tool_res_retry.data["confirmation_id"] == first_conf_id
        assert tool_res_retry.data["action_id"] == first_action_id
        assert tool_res_retry.data["expires_at"] == first_expires_at
        assert tool_res_retry.data["replayed"] is True

        # 3. Same source_client_message_id with modified address -> 409 idempotency_conflict
        intake_2 = intake_svc.parse_user_message(
            f"请把订单 ORD-1001 改到上海市浦东新区{raw_street_2}"
        )
        with pytest.raises(ConfirmationIdempotencyConflictError) as exc_info:
            await prep_svc.prepare_confirmation(
                principal=_CUSTOMER_A,
                conversation_id=conv_id,
                source_client_message_id="turn-idem-1",
                lease=lease,
                order_id="ORD-1001",
                intake=intake_2,
                trace_id=trace_ids[2],
            )
        assert exc_info.value.status_code == 409
        assert exc_info.value.code == "idempotency_conflict"

        # Tool also maps conflict to structured idempotency_conflict
        tool_res_conflict = await prepare_address_change_confirmation(
            {"order_id": "ORD-1001"},
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            source_client_message_id="turn-idem-1",
            lease=lease,
            intake=intake_2,
            trace_id=trace_ids[2],
            service=prep_svc,
        )
        assert not tool_res_conflict.ok
        assert tool_res_conflict.error_code == "idempotency_conflict"

        # 4. New turn replacing parameters invalidates old confirmation and creates a new one
        tool_res_replace = await prepare_address_change_confirmation(
            {"order_id": "ORD-1001"},
            principal=_CUSTOMER_A,
            conversation_id=conv_id,
            source_client_message_id="turn-idem-2",
            lease=lease,
            intake=intake_2,
            trace_id=trace_ids[3],
            service=prep_svc,
        )
        assert tool_res_replace.ok
        assert tool_res_replace.data is not None
        second_conf_id = tool_res_replace.data["confirmation_id"]
        assert second_conf_id != first_conf_id
        assert tool_res_replace.data["invalidated_confirmation_ids"] == [first_conf_id]

        # Re-read both rows from DB
        app_db_session.expire_all()
        old_row = (
            await app_db_session.execute(
                select(UserConfirmation).where(UserConfirmation.confirmation_id == first_conf_id)
            )
        ).scalar_one()
        new_row = (
            await app_db_session.execute(
                select(UserConfirmation).where(UserConfirmation.confirmation_id == second_conf_id)
            )
        ).scalar_one()
        assert old_row.status == "invalidated"
        assert new_row.status == "pending"
        assert prep_svc.verify_confirmation_hmac(new_row)

        # Order's shipping_address MUST remain completely untouched!
        refreshed_order = (
            await app_db_session.execute(select(Order).where(Order.order_id == "ORD-1001"))
        ).scalar_one()
        assert refreshed_order.shipping_address == original_order_shipping_ciphertext
    finally:
        await lease_mgr.release(lease)
        await _cleanup_confirmation_test_rows(
            migration_db_session,
            conversation_ids=[conv_id],
            thread_ids=[thread_id],
            trace_ids=trace_ids,
        )


async def test_ownership_shipped_ambiguous_lease_loss_and_corrupted_ciphertext_on_pg(
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
) -> None:
    cipher = AddressCipher.from_settings(test_settings)
    await seed_all_m1(app_db_session, cipher)
    await seed_m2_shipment_samples(app_db_session, cipher)

    conv_a, thread_a = await _create_conversation(app_db_session, _CUSTOMER_A, test_settings)
    conv_b, thread_b = await _create_conversation(app_db_session, _CUSTOMER_B, test_settings)
    trace_id = f"trace-pr08-neg-{uuid.uuid4().hex[:8]}"

    factory = create_session_factory(app_db_engine)
    lease_mgr = ThreadLeaseManager(factory)
    lease_a = await lease_mgr.acquire(thread_a, owner="test-pr08-a")
    lease_b = await lease_mgr.acquire(thread_b, owner="test-pr08-b")
    assert lease_a is not None and lease_b is not None

    prep_svc = AddressChangePreparationService.from_settings(factory, test_settings)
    intake_svc = LocalAddressIntakeService.from_settings(test_settings)
    valid_intake = intake_svc.parse_user_message(
        "改到广东省深圳市南山区科技园南区8栋1203室，电话13800138000"
    )

    try:
        # 1. Cross-user order denial matches non-existent order identically
        res_other_order = await prepare_address_change_confirmation(
            {"order_id": "ORD-2001"},
            principal=_CUSTOMER_A,
            conversation_id=conv_a,
            source_client_message_id="turn-neg-1",
            lease=lease_a,
            intake=valid_intake,
            trace_id=trace_id,
            service=prep_svc,
        )
        res_missing_order = await prepare_address_change_confirmation(
            {"order_id": "ORD-NONEXISTENT"},
            principal=_CUSTOMER_A,
            conversation_id=conv_a,
            source_client_message_id="turn-neg-2",
            lease=lease_a,
            intake=valid_intake,
            trace_id=trace_id,
            service=prep_svc,
        )
        assert not res_other_order.ok and not res_missing_order.ok
        assert res_other_order.error_code == "order_not_found"
        assert res_other_order.error_code == res_missing_order.error_code
        assert res_other_order.summary == res_missing_order.summary

        # 2. Cross-user conversation ownership denial
        with pytest.raises(ConversationNotFoundError):
            await prep_svc.prepare_confirmation(
                principal=_CUSTOMER_A,
                conversation_id=conv_b,
                source_client_message_id="turn-neg-3",
                lease=lease_b,
                order_id="ORD-1001",
                intake=valid_intake,
                trace_id=trace_id,
            )

        # 3. Shipped order (ORD-1003 for A, ORD-2001 for B) rejected with carrier guidance
        res_shipped_a = await prepare_address_change_confirmation(
            {"order_id": "ORD-1003"},
            principal=_CUSTOMER_A,
            conversation_id=conv_a,
            source_client_message_id="turn-neg-4",
            lease=lease_a,
            intake=valid_intake,
            trace_id=trace_id,
            service=prep_svc,
        )
        assert not res_shipped_a.ok
        assert res_shipped_a.error_code == "order_already_shipped"
        assert "承运商" in res_shipped_a.summary

        res_shipped_b = await prepare_address_change_confirmation(
            {"order_id": "ORD-2001"},
            principal=_CUSTOMER_B,
            conversation_id=conv_b,
            source_client_message_id="turn-neg-5",
            lease=lease_b,
            intake=valid_intake,
            trace_id=trace_id,
            service=prep_svc,
        )
        assert not res_shipped_b.ok
        assert res_shipped_b.error_code == "order_already_shipped"

        # 4. Delivered order (ORD-1002) rejected
        res_delivered = await prepare_address_change_confirmation(
            {"order_id": "ORD-1002"},
            principal=_CUSTOMER_A,
            conversation_id=conv_a,
            source_client_message_id="turn-neg-6",
            lease=lease_a,
            intake=valid_intake,
            trace_id=trace_id,
            service=prep_svc,
        )
        assert not res_delivered.ok
        assert res_delivered.error_code == "order_status_not_modifiable"

        # 5. Ambiguous address returns clarification without writing any row
        ambiguous_intake = intake_svc.parse_user_message(
            "改到广东省深圳市南山区科技园南区8栋1203室或者上海市浦东新区张江路99号601室"
        )
        res_ambiguous = await prepare_address_change_confirmation(
            {"order_id": "ORD-1001"},
            principal=_CUSTOMER_A,
            conversation_id=conv_a,
            source_client_message_id="turn-neg-7",
            lease=lease_a,
            intake=ambiguous_intake,
            trace_id=trace_id,
            service=prep_svc,
        )
        assert not res_ambiguous.ok
        assert res_ambiguous.error_code == "address_ambiguous"

        # 6. Unsupported M3 action_type rejected
        with pytest.raises(UnsupportedConfirmationActionError):
            await prep_svc.prepare_confirmation(
                principal=_CUSTOMER_A,
                conversation_id=conv_a,
                source_client_message_id="turn-neg-8",
                lease=lease_a,
                order_id="ORD-1001",
                intake=valid_intake,
                trace_id=trace_id,
                action_type="after_sales_submit",
            )

        # 7. Reviewer role rejected
        res_reviewer = await prepare_address_change_confirmation(
            {"order_id": "ORD-1001"},
            principal=_REVIEWER,
            conversation_id=conv_a,
            source_client_message_id="turn-neg-9",
            lease=lease_a,
            intake=valid_intake,
            trace_id=trace_id,
            service=prep_svc,
        )
        assert not res_reviewer.ok
        assert res_reviewer.error_code == "forbidden_role"

        # 8. Corrupted ciphertext on orders.shipping_address handled safely
        orig_order = (
            await migration_db_session.execute(select(Order).where(Order.order_id == "ORD-1001"))
        ).scalar_one()
        saved_shipping = orig_order.shipping_address
        try:
            await migration_db_session.execute(
                text(
                    "UPDATE orders SET shipping_address = 'enc:v1:CORRUPTED_CIPHERTEXT_TOKEN' "
                    "WHERE order_id = 'ORD-1001'"
                )
            )
            await migration_db_session.commit()

            with pytest.raises(AddressCipherError):
                await prep_svc.prepare_confirmation(
                    principal=_CUSTOMER_A,
                    conversation_id=conv_a,
                    source_client_message_id="turn-neg-10",
                    lease=lease_a,
                    order_id="ORD-1001",
                    intake=valid_intake,
                    trace_id=trace_id,
                )

            res_corrupted = await prepare_address_change_confirmation(
                {"order_id": "ORD-1001"},
                principal=_CUSTOMER_A,
                conversation_id=conv_a,
                source_client_message_id="turn-neg-10",
                lease=lease_a,
                intake=valid_intake,
                trace_id=trace_id,
                service=prep_svc,
            )
            assert not res_corrupted.ok
            assert res_corrupted.error_code == "address_encryption_error"
            assert "CORRUPTED_CIPHERTEXT_TOKEN" not in res_corrupted.summary
        finally:
            await migration_db_session.execute(
                text("UPDATE orders SET shipping_address = :addr WHERE order_id = 'ORD-1001'"),
                {"addr": saved_shipping},
            )
            await migration_db_session.commit()

        # 9. Lost / expired thread lease rejected
        await lease_mgr.release(lease_a)
        with pytest.raises(LeaseLostError):
            await prep_svc.prepare_confirmation(
                principal=_CUSTOMER_A,
                conversation_id=conv_a,
                source_client_message_id="turn-neg-11",
                lease=lease_a,
                order_id="ORD-1001",
                intake=valid_intake,
                trace_id=trace_id,
            )

        res_lost = await prepare_address_change_confirmation(
            {"order_id": "ORD-1001"},
            principal=_CUSTOMER_A,
            conversation_id=conv_a,
            source_client_message_id="turn-neg-11",
            lease=lease_a,
            intake=valid_intake,
            trace_id=trace_id,
            service=prep_svc,
        )
        assert not res_lost.ok
        assert res_lost.error_code == "lease_lost"

        # Confirm ZERO user_confirmations rows were written across all negative cases
        rows = (
            (
                await app_db_session.execute(
                    select(UserConfirmation).where(
                        UserConfirmation.conversation_id.in_([conv_a, conv_b])
                    )
                )
            )
            .scalars()
            .all()
        )
        assert rows == []
    finally:
        await lease_mgr.release(lease_a)
        await lease_mgr.release(lease_b)
        await _cleanup_confirmation_test_rows(
            migration_db_session,
            conversation_ids=[conv_a, conv_b],
            thread_ids=[thread_a, thread_b],
            trace_ids=[trace_id],
        )
        # Clean up M2 shipment seed rows so M1 order tests remain isolated
        await migration_db_session.execute(
            text("DELETE FROM shipments WHERE order_id IN ('ORD-1003', 'ORD-2001')")
        )
        await migration_db_session.execute(
            text("DELETE FROM order_items WHERE order_id = 'ORD-1003'")
        )
        await migration_db_session.execute(text("DELETE FROM orders WHERE order_id = 'ORD-1003'"))
        await migration_db_session.commit()
