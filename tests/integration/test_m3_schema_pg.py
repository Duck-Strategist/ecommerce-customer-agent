"""Real PostgreSQL 16 integration tests for M3 PR-01 schema, permissions, and scenarios.

Covers SPEC §5.1, §8.1, §10.2 and M3_PLAN PR-01 acceptance criteria.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError, IntegrityError, ProgrammingError
from sqlalchemy.ext.asyncio import AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.after_sales import AfterSalesTicket, RiskAssessment
from ecommerce_customer_agent.db.models.approval import ApprovalDecision, ApprovalRequest
from ecommerce_customer_agent.db.models.audit_log import AuditLog
from ecommerce_customer_agent.db.models.confirmation import UserConfirmation
from ecommerce_customer_agent.db.models.conversation import Conversation, Message
from ecommerce_customer_agent.db.models.handoff import HandoffTicket
from ecommerce_customer_agent.db.models.order import Order, OrderItem
from ecommerce_customer_agent.db.seed import seed_all_m1
from tests.integration._db_cleanup import cleanup_m1_test_tables
from tests.integration._m3_scenarios import (
    SHANGHAI_TZ,
    seed_m3_synthetic_scenarios,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC_INI = REPO_ROOT / "alembic.ini"


def _alembic_config(migration_db_url: str) -> Config:
    # env.py loads fileConfig for a CLI ini, which disables existing app loggers
    # for every subsequent test. Keep migration settings but let pytest own logging.
    cli = Config(str(ALEMBIC_INI))
    cfg = Config()
    cfg.set_main_option(
        "script_location", str(REPO_ROOT / cli.get_main_option("script_location", ""))
    )
    cfg.set_main_option("path_separator", "os")
    cfg.set_main_option("sqlalchemy.url", migration_db_url.replace("%", "%%"))
    return cfg


async def _run_alembic(fn_name: str, migration_db_url: str, target: str) -> None:
    cfg = _alembic_config(migration_db_url)
    fn = getattr(command, fn_name)
    await asyncio.to_thread(fn, cfg, target)


async def test_m3_catalog_columns_types_fks_and_indexes(
    migration_db_session: AsyncSession,
) -> None:
    """Verify PG catalog metadata for all 5 M3 tables, precision, tz, FK, and partial indexes."""
    tables = set(
        (
            await migration_db_session.execute(
                text(
                    "SELECT tablename FROM pg_tables "
                    "WHERE schemaname = 'public' AND tablename = ANY(:names)"
                ),
                {
                    "names": [
                        "after_sales_tickets",
                        "risk_assessments",
                        "approval_requests",
                        "approval_decisions",
                        "handoff_tickets",
                    ]
                },
            )
        )
        .scalars()
        .all()
    )
    assert tables == {
        "after_sales_tickets",
        "risk_assessments",
        "approval_requests",
        "approval_decisions",
        "handoff_tickets",
    }

    # Check refund_amount precision NUMERIC(12, 2)
    refund_col = (
        await migration_db_session.execute(
            text(
                "SELECT data_type, numeric_precision, numeric_scale "
                "FROM information_schema.columns "
                "WHERE table_schema = 'public' "
                "AND table_name = 'after_sales_tickets' "
                "AND column_name = 'refund_amount'"
            )
        )
    ).one()
    assert refund_col == ("numeric", 12, 2)

    # Check risk_assessments.refund_requests_30d is nullable with NO server default (SPEC §6.1)
    r30d_col = (
        await migration_db_session.execute(
            text(
                "SELECT is_nullable, column_default "
                "FROM information_schema.columns "
                "WHERE table_schema = 'public' "
                "AND table_name = 'risk_assessments' "
                "AND column_name = 'refund_requests_30d'"
            )
        )
    ).one()
    assert r30d_col == ("YES", None)

    # Check all timestamp columns in M3 tables are timestamptz
    ts_cols = (
        await migration_db_session.execute(
            text(
                "SELECT table_name, column_name, data_type "
                "FROM information_schema.columns "
                "WHERE table_schema = 'public' "
                "AND table_name = ANY(:names) "
                "AND column_name LIKE '%_at'"
            ),
            {
                "names": [
                    "after_sales_tickets",
                    "risk_assessments",
                    "approval_requests",
                    "approval_decisions",
                    "handoff_tickets",
                ]
            },
        )
    ).all()
    assert len(ts_cols) >= 12
    for table_name, col_name, data_type in ts_cols:
        assert data_type == "timestamp with time zone", (
            f"{table_name}.{col_name} expected timestamptz, got {data_type}"
        )

    # Check conversations.active_pending_approval_id nullable column and FK
    conv_fk = (
        await migration_db_session.execute(
            text(
                "SELECT conname, pg_get_constraintdef(oid) "
                "FROM pg_constraint "
                "WHERE conrelid = 'conversations'::regclass "
                "AND conname = 'fk_conversations_active_pending_approval_id_approval_requests'"
            )
        )
    ).one()
    assert "FOREIGN KEY (active_pending_approval_id)" in conv_fk[1]
    assert "REFERENCES approval_requests(approval_id)" in conv_fk[1]

    # Check exact columns, uniqueness, and predicates for all 5 specified indexes
    idx_rows = (
        await migration_db_session.execute(
            text(
                "SELECT indexname, indexdef "
                "FROM pg_indexes "
                "WHERE schemaname = 'public' "
                "AND indexname = ANY(:names)"
            ),
            {
                "names": [
                    "uq_active_after_sales_item",
                    "idx_after_sales_user_created",
                    "uq_pending_approval_per_ticket",
                    "idx_approval_resume_claimable",
                    "idx_pending_approval_expiry",
                ]
            },
        )
    ).all()
    idx_map = {name: definition for name, definition in idx_rows}
    assert set(idx_map.keys()) == {
        "uq_active_after_sales_item",
        "idx_after_sales_user_created",
        "uq_pending_approval_per_ticket",
        "idx_approval_resume_claimable",
        "idx_pending_approval_expiry",
    }

    assert "CREATE UNIQUE INDEX uq_active_after_sales_item" in idx_map["uq_active_after_sales_item"]
    assert "(order_item_id)" in idx_map["uq_active_after_sales_item"]
    for st in ("submitted", "pending_review", "approved", "processing"):
        assert st in idx_map["uq_active_after_sales_item"]

    assert "user_id, created_at DESC" in idx_map["idx_after_sales_user_created"]

    assert (
        "CREATE UNIQUE INDEX uq_pending_approval_per_ticket"
        in idx_map["uq_pending_approval_per_ticket"]
    )
    assert "(ticket_id)" in idx_map["uq_pending_approval_per_ticket"]
    assert "WHERE ((status)::text = 'pending'::text)" in idx_map["uq_pending_approval_per_ticket"]

    claimable_def = idx_map["idx_approval_resume_claimable"]
    assert "(resume_status, lease_expires_at, updated_at)" in claimable_def
    for st in ("approved", "rejected", "expired", "cancelled", "invalidated"):
        assert st in claimable_def
    for rs in ("not_started", "failed", "resuming", "reconciling"):
        assert rs in claimable_def

    expiry_def = idx_map["idx_pending_approval_expiry"]
    assert "(expires_at)" in expiry_def
    assert "WHERE ((status)::text = 'pending'::text)" in expiry_def


async def test_m3_migration_roundtrip_preserves_m2_data(
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
    test_migration_database_url: str,
    test_settings: Settings,
) -> None:
    """Downgrade 20261213_0008 -> 20261213_0007 and upgrade back while preserving M2 rows."""
    await cleanup_m1_test_tables(migration_db_session)
    await seed_all_m1(migration_db_session, AddressCipher.from_settings(test_settings))

    conv_id = f"conv_rt_{uuid.uuid4().hex[:10]}"
    thread_id = f"thr_rt_{uuid.uuid4().hex[:10]}"
    msg_id = f"msg_rt_{uuid.uuid4().hex[:10]}"
    conf_id = f"conf_rt_{uuid.uuid4().hex[:10]}"
    audit_id = f"aud_rt_{uuid.uuid4().hex[:10]}"

    try:
        app_db_session.add(
            Conversation(
                conversation_id=conv_id,
                thread_id=thread_id,
                user_id="USER-A",
                status="active",
            )
        )
        await app_db_session.flush()
        app_db_session.add(
            Message(
                message_id=msg_id,
                conversation_id=conv_id,
                role="user",
                content="请帮我查一下 ORD-1001",
                trace_id="tr_roundtrip_1",
                idempotency_key=f"idem_rt_{uuid.uuid4().hex[:10]}",
                client_message_id="cmsg_rt_1",
                turn_status="completed",
            )
        )
        app_db_session.add(
            UserConfirmation(
                confirmation_id=conf_id,
                conversation_id=conv_id,
                user_id="USER-A",
                action_id=f"act_rt_{uuid.uuid4().hex[:10]}",
                action_type="address_change",
                source_client_message_id="cmsg_rt_1",
                action_payload={"order_id": "ORD-1001", "masked_address": "上海市***"},
                payload_hash="hmac_rt_hash",
                status="pending",
                expires_at=datetime.now(UTC) + timedelta(minutes=10),
            )
        )
        app_db_session.add(
            AuditLog(
                audit_id=audit_id,
                actor_type="user",
                actor_id="USER-A",
                action="address_change_prepared",
                resource_type="order",
                resource_id="ORD-1001",
                trace_id="tr_roundtrip_1",
                detail={"confirmation_id": conf_id},
            )
        )
        await app_db_session.commit()
        await app_db_session.close()
        await migration_db_session.close()

        # Downgrade to 20261213_0007
        await _run_alembic("downgrade", test_migration_database_url, "20261213_0007")

        remaining_m3 = (
            (
                await migration_db_session.execute(
                    text(
                        "SELECT tablename FROM pg_tables "
                        "WHERE schemaname = 'public' AND tablename = ANY(:names)"
                    ),
                    {
                        "names": [
                            "after_sales_tickets",
                            "risk_assessments",
                            "approval_requests",
                            "approval_decisions",
                            "handoff_tickets",
                        ]
                    },
                )
            )
            .scalars()
            .all()
        )
        assert remaining_m3 == []

        col_exists = (
            await migration_db_session.execute(
                text(
                    "SELECT count(*) FROM information_schema.columns "
                    "WHERE table_schema = 'public' AND table_name = 'conversations' "
                    "AND column_name = 'active_pending_approval_id'"
                )
            )
        ).scalar_one()
        assert col_exists == 0

        # M2 records remain readable while at 20261213_0007
        msg_content = (
            await app_db_session.execute(
                text("SELECT content FROM messages WHERE message_id = :mid"),
                {"mid": msg_id},
            )
        ).scalar_one()
        assert "ORD-1001" in msg_content
        conf_status = (
            await app_db_session.execute(
                text("SELECT status FROM user_confirmations WHERE confirmation_id = :cid"),
                {"cid": conf_id},
            )
        ).scalar_one()
        assert conf_status == "pending"

        await app_db_session.close()
        await migration_db_session.close()

        # Re-upgrade to head (20261213_0008)
        await _run_alembic("upgrade", test_migration_database_url, "head")

        # Verify M2 data still readable via ORM after re-upgrade
        conv = (
            await app_db_session.execute(
                select(Conversation).where(Conversation.conversation_id == conv_id)
            )
        ).scalar_one()
        assert conv.active_pending_approval_id is None
        msg = (
            await app_db_session.execute(select(Message).where(Message.message_id == msg_id))
        ).scalar_one()
        assert msg.content == "请帮我查一下 ORD-1001"
        conf = (
            await app_db_session.execute(
                select(UserConfirmation).where(UserConfirmation.confirmation_id == conf_id)
            )
        ).scalar_one()
        assert conf.status == "pending"
        aud = (
            await app_db_session.execute(select(AuditLog).where(AuditLog.audit_id == audit_id))
        ).scalar_one()
        assert aud.resource_id == "ORD-1001"
    finally:
        await app_db_session.close()
        await migration_db_session.close()
        await _run_alembic("upgrade", test_migration_database_url, "head")
        await cleanup_m1_test_tables(migration_db_session)


async def test_m3_migration_from_empty_database(
    migration_db_session: AsyncSession,
    test_migration_database_url: str,
) -> None:
    """Verify full upgrade from an empty database (base -> head) succeeds cleanly."""
    await cleanup_m1_test_tables(migration_db_session)
    await migration_db_session.close()
    try:
        await _run_alembic("downgrade", test_migration_database_url, "base")
        await _run_alembic("upgrade", test_migration_database_url, "head")

        ver = (
            await migration_db_session.execute(text("SELECT version_num FROM alembic_version"))
        ).scalar_one()
        assert ver == "20261213_0009"
    finally:
        await migration_db_session.close()
        await _run_alembic("upgrade", test_migration_database_url, "head")


async def test_m3_after_sales_and_risk_assessment_constraints(
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Verify partial unique active ticket index, resubmission rules, and assessment constraints."""
    await cleanup_m1_test_tables(migration_db_session)
    await seed_all_m1(migration_db_session, AddressCipher.from_settings(test_settings))

    try:
        t1 = AfterSalesTicket(
            ticket_id="tkt_active_1",
            order_id="ORD-1002",
            order_item_id="ITEM-1002-1",
            user_id="USER-A",
            action_id="act_t1",
            ticket_type="return_refund",
            status="pending_review",
            refund_amount=Decimal("4299.00"),
            reason="屏幕色偏",
            reason_code="quality",
            idempotency_key="idem_t1",
        )
        app_db_session.add(t1)
        await app_db_session.commit()

        # Duplicate active ticket on same order_item_id MUST fail (even with different action/type)
        app_db_session.add(
            AfterSalesTicket(
                ticket_id="tkt_active_dup",
                order_id="ORD-1002",
                order_item_id="ITEM-1002-1",
                user_id="USER-A",
                action_id="act_t1_dup",
                ticket_type="exchange",
                status="submitted",
                refund_amount=Decimal("0.00"),
                reason="换货冲突测试",
                reason_code="quality",
                idempotency_key="idem_t1_dup",
            )
        )
        with pytest.raises(IntegrityError):
            await app_db_session.commit()
        await app_db_session.rollback()

        # Duplicate action_id or idempotency_key MUST fail even on different item
        app_db_session.add(
            AfterSalesTicket(
                ticket_id="tkt_dup_action",
                order_id="ORD-1002",
                order_item_id="ITEM-1002-2",
                user_id="USER-A",
                action_id="act_t1",
                ticket_type="refund",
                status="submitted",
                refund_amount=Decimal("4999.00"),
                reason="重复动作测试",
                reason_code="normal",
                idempotency_key="idem_t_other",
            )
        )
        with pytest.raises(IntegrityError):
            await app_db_session.commit()
        await app_db_session.rollback()

        # Non-zero refund_amount for exchange MUST fail
        app_db_session.add(
            AfterSalesTicket(
                ticket_id="tkt_bad_exchange_amt",
                order_id="ORD-1002",
                order_item_id="ITEM-1002-2",
                user_id="USER-A",
                action_id="act_bad_exch",
                ticket_type="exchange",
                status="submitted",
                refund_amount=Decimal("100.00"),
                reason="换货不应有退款金额",
                reason_code="quality",
                idempotency_key="idem_bad_exch",
            )
        )
        with pytest.raises(IntegrityError):
            await app_db_session.commit()
        await app_db_session.rollback()

        # After ticket transitions to rejected/cancelled/failed, resubmission MUST succeed
        for terminal_status, idx in (("rejected", 2), ("cancelled", 3), ("failed", 4)):
            prev_id = f"tkt_active_{idx - 1}"
            await app_db_session.execute(
                text(
                    "UPDATE after_sales_tickets SET status = :st, outcome_reason = :reason "
                    "WHERE ticket_id = :tid"
                ),
                {"st": terminal_status, "reason": terminal_status, "tid": prev_id},
            )
            await app_db_session.commit()

            app_db_session.add(
                AfterSalesTicket(
                    ticket_id=f"tkt_active_{idx}",
                    order_id="ORD-1002",
                    order_item_id="ITEM-1002-1",
                    user_id="USER-A",
                    action_id=f"act_t{idx}",
                    ticket_type="return_refund",
                    status="processing",
                    refund_amount=Decimal("4299.00"),
                    reason=f"重提_{terminal_status}",
                    reason_code="normal",
                    idempotency_key=f"idem_t{idx}",
                )
            )
            await app_db_session.commit()

        # risk_assessments: reject rows allow NULL ticket_id, risk_level, and refund_requests_30d
        for i in (1, 2):
            app_db_session.add(
                RiskAssessment(
                    assessment_id=f"asm_rej_{i}",
                    ticket_id=None,
                    user_id="USER-A",
                    order_item_id="ITEM-1002-2",
                    action_id=f"act_rej_{i}",
                    policy_version="policy-v1",
                    hit_rules=[],
                    risk_level=None,
                    decision="reject",
                )
            )
        await app_db_session.commit()
        rej_row = (
            await app_db_session.execute(
                select(RiskAssessment).where(RiskAssessment.assessment_id == "asm_rej_1")
            )
        ).scalar_one()
        assert rej_row.refund_requests_30d is None

        # risk_assessments: negative refund_requests_30d MUST still fail check constraint
        app_db_session.add(
            RiskAssessment(
                assessment_id="asm_neg_r30d",
                ticket_id=None,
                user_id="USER-A",
                order_item_id="ITEM-1002-2",
                action_id="act_neg_r30d",
                policy_version="policy-v1",
                hit_rules=[],
                refund_requests_30d=-1,
                risk_level=None,
                decision="reject",
            )
        )
        with pytest.raises(IntegrityError):
            await app_db_session.commit()
        await app_db_session.rollback()

        # risk_assessments: reject with non-NULL ticket_id or risk_level MUST fail
        app_db_session.add(
            RiskAssessment(
                assessment_id="asm_bad_rej",
                ticket_id="tkt_active_1",
                user_id="USER-A",
                order_item_id="ITEM-1002-1",
                action_id="act_bad_rej",
                policy_version="policy-v1",
                hit_rules=[],
                refund_requests_30d=0,
                risk_level=None,
                decision="reject",
            )
        )
        with pytest.raises(IntegrityError):
            await app_db_session.commit()
        await app_db_session.rollback()

        # risk_assessments: auto_approve with high risk_level MUST fail
        app_db_session.add(
            RiskAssessment(
                assessment_id="asm_bad_auto",
                ticket_id="tkt_active_1",
                user_id="USER-A",
                order_item_id="ITEM-1002-1",
                action_id="act_bad_auto",
                policy_version="policy-v1",
                hit_rules=[],
                refund_requests_30d=0,
                risk_level="high",
                decision="auto_approve",
            )
        )
        with pytest.raises(IntegrityError):
            await app_db_session.commit()
        await app_db_session.rollback()

        # risk_assessments: require_review with valid ticket_id and high risk_level succeeds
        app_db_session.add(
            RiskAssessment(
                assessment_id="asm_req_1",
                ticket_id="tkt_active_1",
                user_id="USER-A",
                order_item_id="ITEM-1002-1",
                action_id="act_t1",
                policy_version="policy-v1",
                hit_rules=["R1_HIGH_AMOUNT", "R2_ACTIVATED_RETURN"],
                refund_requests_30d=1,
                risk_level="high",
                decision="require_review",
            )
        )
        await app_db_session.commit()

        # Duplicate ticket_id on risk_assessments MUST fail
        app_db_session.add(
            RiskAssessment(
                assessment_id="asm_req_dup_ticket",
                ticket_id="tkt_active_1",
                user_id="USER-A",
                order_item_id="ITEM-1002-1",
                action_id="act_other_unique",
                policy_version="policy-v1",
                hit_rules=["R1_HIGH_AMOUNT"],
                refund_requests_30d=1,
                risk_level="high",
                decision="require_review",
            )
        )
        with pytest.raises(IntegrityError):
            await app_db_session.commit()
        await app_db_session.rollback()
    finally:
        await app_db_session.close()
        await cleanup_m1_test_tables(migration_db_session)


async def test_m3_approval_decision_handoff_and_role_permissions(
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Verify approval/decision/handoff uniqueness, app_role least privilege, and write-once."""
    await cleanup_m1_test_tables(migration_db_session)
    await seed_all_m1(migration_db_session, AddressCipher.from_settings(test_settings))

    try:
        conv = Conversation(
            conversation_id="conv_m3_perm",
            thread_id="thr_m3_perm",
            user_id="USER-A",
            status="active",
        )
        app_db_session.add(conv)
        await app_db_session.flush()

        tkt = AfterSalesTicket(
            ticket_id="tkt_m3_perm",
            order_id="ORD-1002",
            order_item_id="ITEM-1002-1",
            user_id="USER-A",
            action_id="act_m3_perm",
            ticket_type="return_refund",
            status="pending_review",
            refund_amount=Decimal("4299.00"),
            reason="设备屏幕异常",
            reason_code="quality",
            idempotency_key="idem_m3_perm",
        )
        app_db_session.add(tkt)
        await app_db_session.flush()

        asm1 = RiskAssessment(
            assessment_id="asm_m3_perm_1",
            ticket_id="tkt_m3_perm",
            user_id="USER-A",
            order_item_id="ITEM-1002-1",
            action_id="act_m3_perm",
            policy_version="policy-v1",
            hit_rules=["R1_HIGH_AMOUNT"],
            refund_requests_30d=0,
            risk_level="high",
            decision="require_review",
        )
        app_db_session.add(asm1)
        await app_db_session.flush()

        appr1 = ApprovalRequest(
            approval_id="appr_m3_perm_1",
            ticket_id="tkt_m3_perm",
            assessment_id="asm_m3_perm_1",
            conversation_id="conv_m3_perm",
            thread_id="thr_m3_perm",
            action_id="act_m3_perm",
            review_scope="demo-store",
            origin_client_message_id="cmsg_m3_1",
            action_payload={"ticket_id": "tkt_m3_perm", "refund_amount": "4299.00"},
            payload_hash="hash_m3_1",
            policy_version="policy-v1",
            risk_reasons=["R1_HIGH_AMOUNT"],
            expires_at=datetime.now(UTC) + timedelta(hours=24),
        )
        app_db_session.add(appr1)
        await app_db_session.flush()

        # Verify defaults on approval_requests
        await app_db_session.refresh(appr1)
        assert appr1.status == "pending"
        assert appr1.resume_status == "not_started"
        assert appr1.resume_attempts == 0
        assert appr1.pending_actor == "reviewer"

        # Link conversation.active_pending_approval_id -> appr_m3_perm_1
        conv.status = "awaiting_approval"
        conv.active_pending_approval_id = "appr_m3_perm_1"
        await app_db_session.commit()

        # Second pending approval for the same ticket MUST fail via uq_pending_approval_per_ticket
        tkt2_asm = RiskAssessment(
            assessment_id="asm_m3_perm_2",
            ticket_id=None,
            user_id="USER-A",
            order_item_id="ITEM-1002-2",
            action_id="act_m3_perm_2",
            policy_version="policy-v1",
            hit_rules=[],
            refund_requests_30d=0,
            risk_level=None,
            decision="reject",
        )
        app_db_session.add(tkt2_asm)
        await app_db_session.flush()
        app_db_session.add(
            ApprovalRequest(
                approval_id="appr_m3_dup_pending",
                ticket_id="tkt_m3_perm",
                assessment_id="asm_m3_perm_2",
                conversation_id="conv_m3_perm",
                thread_id="thr_m3_perm",
                action_id="act_m3_dup_pending",
                review_scope="demo-store",
                origin_client_message_id="cmsg_m3_2",
                action_payload={"ticket_id": "tkt_m3_perm"},
                payload_hash="hash_m3_2",
                policy_version="policy-v1",
                risk_reasons=["R1_HIGH_AMOUNT"],
                expires_at=datetime.now(UTC) + timedelta(hours=24),
            )
        )
        with pytest.raises(IntegrityError):
            await app_db_session.commit()
        await app_db_session.rollback()

        # Insert approval decision
        dec1 = ApprovalDecision(
            decision_id="dec_m3_1",
            approval_id="appr_m3_perm_1",
            reviewer_id="REV-01",
            decision="approved",
            comment="核实情况属实，同意处理",
        )
        app_db_session.add(dec1)
        await app_db_session.commit()

        # Duplicate decision for same approval_id MUST fail
        app_db_session.add(
            ApprovalDecision(
                decision_id="dec_m3_dup",
                approval_id="appr_m3_perm_1",
                reviewer_id="REV-02",
                decision="rejected",
                comment="重复决策应拒绝",
            )
        )
        with pytest.raises(IntegrityError):
            await app_db_session.commit()
        await app_db_session.rollback()

        # Handoff ticket uniqueness on (conversation_id, source_client_message_id)
        app_db_session.add(
            HandoffTicket(
                handoff_id="hof_m3_1",
                user_id="USER-A",
                conversation_id="conv_m3_perm",
                thread_id="thr_m3_perm",
                source_client_message_id="cmsg_hof_1",
                review_scope="demo-store",
                trigger_reason="user_request",
                structured_summary={"customer_intent": "要求人工介入"},
            )
        )
        await app_db_session.commit()

        app_db_session.add(
            HandoffTicket(
                handoff_id="hof_m3_dup",
                user_id="USER-A",
                conversation_id="conv_m3_perm",
                thread_id="thr_m3_perm",
                source_client_message_id="cmsg_hof_1",
                review_scope="demo-store",
                trigger_reason="user_request",
                structured_summary={"customer_intent": "同轮重复交接"},
            )
        )
        with pytest.raises(IntegrityError):
            await app_db_session.commit()
        await app_db_session.rollback()

        # --- Role Permission & Immutability Checks (app_role) ---
        # 1. risk_assessments is append-only (no UPDATE, DELETE, TRUNCATE)
        with pytest.raises(ProgrammingError):
            await app_db_session.execute(
                text(
                    "UPDATE risk_assessments SET decision = 'auto_approve' "
                    "WHERE assessment_id = 'asm_m3_perm_1'"
                )
            )
        await app_db_session.rollback()

        with pytest.raises(ProgrammingError):
            await app_db_session.execute(
                text("DELETE FROM risk_assessments WHERE assessment_id = 'asm_m3_perm_1'")
            )
        await app_db_session.rollback()

        # 2. approval_decisions: cannot UPDATE core fields, DELETE, or TRUNCATE
        with pytest.raises(ProgrammingError):
            await app_db_session.execute(
                text(
                    "UPDATE approval_decisions SET decision = 'rejected' "
                    "WHERE decision_id = 'dec_m3_1'"
                )
            )
        await app_db_session.rollback()

        with pytest.raises(ProgrammingError):
            await app_db_session.execute(
                text(
                    "UPDATE approval_decisions SET comment = 'tampered' "
                    "WHERE decision_id = 'dec_m3_1'"
                )
            )
        await app_db_session.rollback()

        with pytest.raises(ProgrammingError):
            await app_db_session.execute(
                text("DELETE FROM approval_decisions WHERE decision_id = 'dec_m3_1'")
            )
        await app_db_session.rollback()

        # 3. approval_decisions: revalidation fields CAN be written ONCE from NULL
        await app_db_session.execute(
            text(
                "UPDATE approval_decisions "
                "SET revalidation_passed = TRUE, "
                "revalidation_detail = '{\"checked\": true}'::jsonb "
                "WHERE decision_id = 'dec_m3_1'"
            )
        )
        await app_db_session.commit()

        # Second attempt to overwrite or clear revalidation fields MUST fail via trigger
        with pytest.raises(DBAPIError, match="can only be written once"):
            await app_db_session.execute(
                text(
                    "UPDATE approval_decisions "
                    "SET revalidation_passed = FALSE "
                    "WHERE decision_id = 'dec_m3_1'"
                )
            )
        await app_db_session.rollback()

        with pytest.raises(DBAPIError, match="can only be written once"):
            await app_db_session.execute(
                text(
                    "UPDATE approval_decisions "
                    "SET revalidation_passed = NULL, revalidation_detail = NULL "
                    "WHERE decision_id = 'dec_m3_1'"
                )
            )
        await app_db_session.rollback()

        # 4. No DELETE/TRUNCATE on after_sales_tickets, approval_requests, handoff, audit_logs
        for tbl in (
            "after_sales_tickets",
            "approval_requests",
            "handoff_tickets",
            "audit_logs",
        ):
            with pytest.raises(ProgrammingError):
                await app_db_session.execute(text(f"DELETE FROM {tbl}"))
            await app_db_session.rollback()

            with pytest.raises(ProgrammingError):
                await app_db_session.execute(text(f"TRUNCATE TABLE {tbl}"))
            await app_db_session.rollback()
    finally:
        await app_db_session.close()
        await cleanup_m1_test_tables(migration_db_session)


async def test_m3_synthetic_scenario_factory(
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
    test_settings: Settings,
) -> None:
    """Verify M3 synthetic scenario factory builds relative dates, controls, and multi-scope IDs."""
    await cleanup_m1_test_tables(migration_db_session)
    ref_time = datetime(2026, 12, 20, 6, 0, 0, tzinfo=UTC)  # 2026-12-20 14:00 Asia/Shanghai
    try:
        handles = await seed_m3_synthetic_scenarios(
            migration_db_session,
            settings=test_settings,
            reference_time=ref_time,
        )

        # 1. ORD-1002 dual-device structure preserved
        ord1002_items = (
            (
                await app_db_session.execute(
                    select(OrderItem)
                    .where(OrderItem.order_id == handles.dual_device_order_id)
                    .order_by(OrderItem.order_item_id)
                )
            )
            .scalars()
            .all()
        )
        assert len(ord1002_items) == 2
        assert ord1002_items[0].is_activated is True
        assert ord1002_items[1].is_activated is False

        # 2. Low-price activation control (<= 500.00): activated vs opened-unactivated
        low_act = (
            await app_db_session.execute(
                select(OrderItem).where(
                    OrderItem.order_item_id == handles.low_price_activated_item_id
                )
            )
        ).scalar_one()
        low_unact = (
            await app_db_session.execute(
                select(OrderItem).where(
                    OrderItem.order_item_id == handles.low_price_opened_unactivated_item_id
                )
            )
        ).scalar_one()
        assert low_act.unit_price == Decimal("399.00")
        assert low_act.is_activated is True and low_act.is_opened is True
        assert low_unact.unit_price == Decimal("399.00")
        assert low_unact.is_activated is False and low_unact.is_opened is True

        # 3. Single-rule R1 boundary (500.00 vs 500.01)
        r1_below = (
            await app_db_session.execute(
                select(OrderItem).where(OrderItem.order_item_id == handles.r1_below_item_id)
            )
        ).scalar_one()
        r1_above = (
            await app_db_session.execute(
                select(OrderItem).where(OrderItem.order_item_id == handles.r1_above_item_id)
            )
        ).scalar_one()
        assert r1_below.unit_price == Decimal("500.00")
        assert r1_above.unit_price == Decimal("500.01")

        # 4. Relative Asia/Shanghai delivery dates (D7, D8, D15, D16, 1y, 1y+1d)
        ref_date_sh = ref_time.astimezone(SHANGHAI_TZ).date()
        for oid, expected_days in (
            (handles.d7_order_id, 7),
            (handles.d8_order_id, 8),
            (handles.d15_order_id, 15),
            (handles.d16_order_id, 16),
        ):
            order = (
                await app_db_session.execute(select(Order).where(Order.order_id == oid))
            ).scalar_one()
            assert order.delivered_at is not None
            assert (ref_date_sh - order.delivered_at.astimezone(SHANGHAI_TZ).date()).days == (
                expected_days
            )

        # 5. R4 historical refund ticket inside 720h window + 2 concurrent candidate orders
        hist_tkt = (
            await app_db_session.execute(
                select(AfterSalesTicket).where(
                    AfterSalesTicket.ticket_id == handles.r4_history_ticket_id
                )
            )
        ).scalar_one()
        assert hist_tkt.user_id == "USER-A"
        assert hist_tkt.status == "completed"
        assert ref_time - hist_tkt.created_at < timedelta(hours=720)

        # 6. Cross-customer same model (Customer B owning NOVA-X1-PRO)
        b_order = (
            await app_db_session.execute(
                select(Order).where(Order.order_id == handles.other_customer_same_model_order_id)
            )
        ).scalar_one()
        b_item = (
            await app_db_session.execute(
                select(OrderItem).where(
                    OrderItem.order_item_id == handles.other_customer_same_model_item_id
                )
            )
        ).scalar_one()
        assert b_order.user_id == "USER-B"
        assert b_item.product_model_snapshot == "NOVA-X1-PRO"

        # 7. Distinct review scopes defined
        assert handles.primary_review_scope != handles.secondary_review_scope
    finally:
        await app_db_session.close()
        await cleanup_m1_test_tables(migration_db_session)
