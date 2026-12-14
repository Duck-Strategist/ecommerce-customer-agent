"""Create M3 after-sales, risk assessment, approval and handoff tables.

Revision ID: 20261213_0008
Revises: 20261213_0007
Create Date: 2026-12-13 21:00:00+00:00
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

from ecommerce_customer_agent.config import Settings

revision: str = "20261213_0008"
down_revision: str | Sequence[str] | None = "20261213_0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_RW_TABLES = (
    "after_sales_tickets",
    "approval_requests",
    "handoff_tickets",
)
_ALL_M3_TABLES = (
    "after_sales_tickets",
    "risk_assessments",
    "approval_requests",
    "approval_decisions",
    "handoff_tickets",
)


def upgrade() -> None:
    # 1. after_sales_tickets
    op.create_table(
        "after_sales_tickets",
        sa.Column("ticket_id", sa.String(length=64), nullable=False),
        sa.Column("order_id", sa.String(length=64), nullable=False),
        sa.Column("order_item_id", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.String(length=64), nullable=False),
        sa.Column("action_id", sa.String(length=64), nullable=False),
        sa.Column("ticket_type", sa.String(length=32), nullable=False),
        sa.Column(
            "status",
            sa.String(length=32),
            server_default=sa.text("'submitted'"),
            nullable=False,
        ),
        sa.Column(
            "refund_amount",
            sa.Numeric(precision=12, scale=2),
            server_default=sa.text("0.00"),
            nullable=False,
        ),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("reason_code", sa.String(length=32), nullable=False),
        sa.Column("outcome_reason", sa.Text(), nullable=True),
        sa.Column("idempotency_key", sa.String(length=160), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("clock_timestamp()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("clock_timestamp()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "ticket_type IN ('refund', 'return_refund', 'exchange', 'warranty')",
            name=op.f("ck_after_sales_tickets_ticket_type_valid"),
        ),
        sa.CheckConstraint(
            "status IN ('submitted', 'pending_review', 'approved', 'rejected', "
            "'processing', 'completed', 'cancelled', 'failed')",
            name=op.f("ck_after_sales_tickets_status_valid"),
        ),
        sa.CheckConstraint(
            "reason_code IN ('normal', 'quality', 'exception')",
            name=op.f("ck_after_sales_tickets_reason_code_valid"),
        ),
        sa.CheckConstraint(
            "refund_amount >= 0",
            name=op.f("ck_after_sales_tickets_refund_amount_non_negative"),
        ),
        sa.CheckConstraint(
            "ticket_type NOT IN ('exchange', 'warranty') OR refund_amount = 0",
            name=op.f("ck_after_sales_tickets_zero_refund_for_non_refund_types"),
        ),
        sa.ForeignKeyConstraint(
            ["order_id"],
            ["orders.order_id"],
            name=op.f("fk_after_sales_tickets_order_id_orders"),
        ),
        sa.ForeignKeyConstraint(
            ["order_item_id"],
            ["order_items.order_item_id"],
            name=op.f("fk_after_sales_tickets_order_item_id_order_items"),
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.user_id"],
            name=op.f("fk_after_sales_tickets_user_id_users"),
        ),
        sa.PrimaryKeyConstraint("ticket_id", name=op.f("pk_after_sales_tickets")),
        sa.UniqueConstraint("action_id", name=op.f("uq_after_sales_tickets_action_id")),
        sa.UniqueConstraint(
            "idempotency_key",
            name=op.f("uq_after_sales_tickets_idempotency_key"),
        ),
    )
    op.create_index(
        "uq_active_after_sales_item",
        "after_sales_tickets",
        ["order_item_id"],
        unique=True,
        postgresql_where=sa.text(
            "status IN ('submitted', 'pending_review', 'approved', 'processing')"
        ),
    )
    op.create_index(
        "idx_after_sales_user_created",
        "after_sales_tickets",
        ["user_id", sa.text("created_at DESC")],
        unique=False,
    )

    # 2. risk_assessments
    op.create_table(
        "risk_assessments",
        sa.Column("assessment_id", sa.String(length=64), nullable=False),
        sa.Column("ticket_id", sa.String(length=64), nullable=True),
        sa.Column("user_id", sa.String(length=64), nullable=False),
        sa.Column("order_item_id", sa.String(length=64), nullable=False),
        sa.Column("action_id", sa.String(length=64), nullable=False),
        sa.Column(
            "stage",
            sa.String(length=32),
            server_default=sa.text("'authoritative'"),
            nullable=False,
        ),
        sa.Column("policy_version", sa.String(length=64), nullable=False),
        sa.Column(
            "hit_rules",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "refund_requests_30d",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column("risk_level", sa.String(length=16), nullable=True),
        sa.Column("decision", sa.String(length=32), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("clock_timestamp()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "stage = 'authoritative'",
            name=op.f("ck_risk_assessments_stage_valid"),
        ),
        sa.CheckConstraint(
            "risk_level IS NULL OR risk_level IN ('low', 'high')",
            name=op.f("ck_risk_assessments_risk_level_valid"),
        ),
        sa.CheckConstraint(
            "decision IN ('auto_approve', 'require_review', 'reject')",
            name=op.f("ck_risk_assessments_decision_valid"),
        ),
        sa.CheckConstraint(
            "refund_requests_30d >= 0",
            name=op.f("ck_risk_assessments_refund_requests_30d_non_negative"),
        ),
        sa.CheckConstraint(
            "jsonb_typeof(hit_rules) = 'array'",
            name=op.f("ck_risk_assessments_hit_rules_is_array"),
        ),
        sa.CheckConstraint(
            "(decision = 'reject' AND ticket_id IS NULL AND risk_level IS NULL) "
            "OR (decision = 'auto_approve' AND ticket_id IS NOT NULL AND risk_level = 'low') "
            "OR (decision = 'require_review' AND ticket_id IS NOT NULL AND risk_level = 'high')",
            name=op.f("ck_risk_assessments_decision_ticket_risk_consistency"),
        ),
        sa.ForeignKeyConstraint(
            ["ticket_id"],
            ["after_sales_tickets.ticket_id"],
            name=op.f("fk_risk_assessments_ticket_id_after_sales_tickets"),
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.user_id"],
            name=op.f("fk_risk_assessments_user_id_users"),
        ),
        sa.ForeignKeyConstraint(
            ["order_item_id"],
            ["order_items.order_item_id"],
            name=op.f("fk_risk_assessments_order_item_id_order_items"),
        ),
        sa.PrimaryKeyConstraint("assessment_id", name=op.f("pk_risk_assessments")),
        sa.UniqueConstraint("ticket_id", name=op.f("uq_risk_assessments_ticket_id")),
        sa.UniqueConstraint("action_id", name=op.f("uq_risk_assessments_action_id")),
    )

    # 3. approval_requests
    op.create_table(
        "approval_requests",
        sa.Column("approval_id", sa.String(length=64), nullable=False),
        sa.Column("ticket_id", sa.String(length=64), nullable=False),
        sa.Column("assessment_id", sa.String(length=64), nullable=False),
        sa.Column("conversation_id", sa.String(length=64), nullable=False),
        sa.Column("thread_id", sa.String(length=64), nullable=False),
        sa.Column("action_id", sa.String(length=64), nullable=False),
        sa.Column(
            "pending_actor",
            sa.String(length=32),
            server_default=sa.text("'reviewer'"),
            nullable=False,
        ),
        sa.Column("review_scope", sa.String(length=64), nullable=False),
        sa.Column("origin_client_message_id", sa.String(length=128), nullable=False),
        sa.Column(
            "action_payload",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column("payload_hash", sa.String(length=128), nullable=False),
        sa.Column("policy_version", sa.String(length=64), nullable=False),
        sa.Column(
            "risk_reasons",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "status",
            sa.String(length=32),
            server_default=sa.text("'pending'"),
            nullable=False,
        ),
        sa.Column(
            "resume_status",
            sa.String(length=32),
            server_default=sa.text("'not_started'"),
            nullable=False,
        ),
        sa.Column(
            "resume_attempts",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
        sa.Column("lease_owner", sa.String(length=128), nullable=True),
        sa.Column("lease_token", sa.String(length=128), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_resume_error", sa.Text(), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("interrupt_ready_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("business_applied_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("resolution_reason", sa.String(length=128), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("clock_timestamp()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("clock_timestamp()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "pending_actor = 'reviewer'",
            name=op.f("ck_approval_requests_pending_actor_valid"),
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'approved', 'rejected', 'expired', 'invalidated', 'cancelled')",
            name=op.f("ck_approval_requests_status_valid"),
        ),
        sa.CheckConstraint(
            "resume_status IN ('not_started', 'resuming', 'resumed', 'failed', "
            "'reconciling', 'exhausted')",
            name=op.f("ck_approval_requests_resume_status_valid"),
        ),
        sa.CheckConstraint(
            "resume_attempts >= 0",
            name=op.f("ck_approval_requests_resume_attempts_non_negative"),
        ),
        sa.CheckConstraint(
            "jsonb_typeof(action_payload) = 'object'",
            name=op.f("ck_approval_requests_action_payload_is_object"),
        ),
        sa.CheckConstraint(
            "jsonb_typeof(risk_reasons) = 'array'",
            name=op.f("ck_approval_requests_risk_reasons_is_array"),
        ),
        sa.ForeignKeyConstraint(
            ["ticket_id"],
            ["after_sales_tickets.ticket_id"],
            name=op.f("fk_approval_requests_ticket_id_after_sales_tickets"),
        ),
        sa.ForeignKeyConstraint(
            ["assessment_id"],
            ["risk_assessments.assessment_id"],
            name=op.f("fk_approval_requests_assessment_id_risk_assessments"),
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.conversation_id"],
            name=op.f("fk_approval_requests_conversation_id_conversations"),
        ),
        sa.PrimaryKeyConstraint("approval_id", name=op.f("pk_approval_requests")),
        sa.UniqueConstraint("assessment_id", name=op.f("uq_approval_requests_assessment_id")),
        sa.UniqueConstraint("action_id", name=op.f("uq_approval_requests_action_id")),
    )
    op.create_index(
        "uq_pending_approval_per_ticket",
        "approval_requests",
        ["ticket_id"],
        unique=True,
        postgresql_where=sa.text("status = 'pending'"),
    )
    op.create_index(
        "idx_approval_resume_claimable",
        "approval_requests",
        ["resume_status", "lease_expires_at", "updated_at"],
        unique=False,
        postgresql_where=sa.text(
            "status IN ('approved', 'rejected', 'expired', 'cancelled', 'invalidated') "
            "AND resume_status IN ('not_started', 'failed', 'resuming', 'reconciling')"
        ),
    )
    op.create_index(
        "idx_pending_approval_expiry",
        "approval_requests",
        ["expires_at"],
        unique=False,
        postgresql_where=sa.text("status = 'pending'"),
    )

    # 4. approval_decisions
    op.create_table(
        "approval_decisions",
        sa.Column("decision_id", sa.String(length=64), nullable=False),
        sa.Column("approval_id", sa.String(length=64), nullable=False),
        sa.Column("reviewer_id", sa.String(length=64), nullable=False),
        sa.Column("decision", sa.String(length=32), nullable=False),
        sa.Column("comment", sa.Text(), nullable=True),
        sa.Column("revalidation_passed", sa.Boolean(), nullable=True),
        sa.Column(
            "revalidation_detail",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("clock_timestamp()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "decision IN ('approved', 'rejected')",
            name=op.f("ck_approval_decisions_decision_valid"),
        ),
        sa.CheckConstraint(
            "revalidation_detail IS NULL OR jsonb_typeof(revalidation_detail) = 'object'",
            name=op.f("ck_approval_decisions_revalidation_detail_is_object"),
        ),
        sa.ForeignKeyConstraint(
            ["approval_id"],
            ["approval_requests.approval_id"],
            name=op.f("fk_approval_decisions_approval_id_approval_requests"),
        ),
        sa.PrimaryKeyConstraint("decision_id", name=op.f("pk_approval_decisions")),
        sa.UniqueConstraint("approval_id", name=op.f("uq_approval_decisions_approval_id")),
    )
    op.execute(
        """
        CREATE OR REPLACE FUNCTION fn_approval_decisions_immutable()
        RETURNS TRIGGER AS $$
        BEGIN
            IF NEW.decision_id IS DISTINCT FROM OLD.decision_id
               OR NEW.approval_id IS DISTINCT FROM OLD.approval_id
               OR NEW.reviewer_id IS DISTINCT FROM OLD.reviewer_id
               OR NEW.decision IS DISTINCT FROM OLD.decision
               OR NEW.comment IS DISTINCT FROM OLD.comment
               OR NEW.created_at IS DISTINCT FROM OLD.created_at THEN
                RAISE EXCEPTION 'approval_decisions core fields are immutable';
            END IF;
            IF (OLD.revalidation_passed IS NOT NULL OR OLD.revalidation_detail IS NOT NULL)
               AND (
                   NEW.revalidation_passed IS DISTINCT FROM OLD.revalidation_passed
                   OR NEW.revalidation_detail IS DISTINCT FROM OLD.revalidation_detail
               ) THEN
                RAISE EXCEPTION
                    'approval_decisions revalidation fields can only be written once from NULL';
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """
    )
    op.execute(
        """
        CREATE TRIGGER trg_approval_decisions_immutable
        BEFORE UPDATE ON approval_decisions
        FOR EACH ROW
        EXECUTE FUNCTION fn_approval_decisions_immutable();
        """
    )

    # 5. handoff_tickets
    op.create_table(
        "handoff_tickets",
        sa.Column("handoff_id", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.String(length=64), nullable=False),
        sa.Column("conversation_id", sa.String(length=64), nullable=False),
        sa.Column("thread_id", sa.String(length=64), nullable=False),
        sa.Column("source_client_message_id", sa.String(length=128), nullable=False),
        sa.Column("review_scope", sa.String(length=64), nullable=False),
        sa.Column("trigger_reason", sa.String(length=32), nullable=False),
        sa.Column(
            "structured_summary",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "status",
            sa.String(length=32),
            server_default=sa.text("'open'"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("clock_timestamp()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("clock_timestamp()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "trigger_reason IN ('negative_sentiment', 'user_request', "
            "'tool_failure', 'policy_dispute')",
            name=op.f("ck_handoff_tickets_trigger_reason_valid"),
        ),
        sa.CheckConstraint(
            "status IN ('open', 'resolved')",
            name=op.f("ck_handoff_tickets_status_valid"),
        ),
        sa.CheckConstraint(
            "jsonb_typeof(structured_summary) = 'object'",
            name=op.f("ck_handoff_tickets_structured_summary_is_object"),
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.user_id"],
            name=op.f("fk_handoff_tickets_user_id_users"),
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.conversation_id"],
            name=op.f("fk_handoff_tickets_conversation_id_conversations"),
        ),
        sa.PrimaryKeyConstraint("handoff_id", name=op.f("pk_handoff_tickets")),
        sa.UniqueConstraint(
            "conversation_id",
            "source_client_message_id",
            name=op.f("uq_handoff_tickets_conv_source_msg"),
        ),
    )

    # 6. Add nullable FK conversations.active_pending_approval_id -> approval_requests.approval_id
    op.add_column(
        "conversations",
        sa.Column("active_pending_approval_id", sa.String(length=64), nullable=True),
    )
    op.create_foreign_key(
        "fk_conversations_active_pending_approval_id_approval_requests",
        "conversations",
        "approval_requests",
        ["active_pending_approval_id"],
        ["approval_id"],
    )

    # 7. Restricted application role permissions (SPEC §5.1, §8.1)
    app_role = Settings().db_app_role
    for table_name in _ALL_M3_TABLES:
        op.execute(f"REVOKE ALL ON TABLE {table_name} FROM PUBLIC")

    for table_name in _RW_TABLES:
        op.execute(
            f"""
            DO $$
            BEGIN
                IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{app_role}') THEN
                    EXECUTE format('REVOKE ALL ON TABLE {table_name} FROM %I', '{app_role}');
                    EXECUTE format(
                        'GRANT SELECT, INSERT, UPDATE ON TABLE {table_name} TO %I',
                        '{app_role}'
                    );
                END IF;
            END
            $$;
            """
        )

    # risk_assessments: append-only (no UPDATE, DELETE, TRUNCATE)
    op.execute(
        f"""
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{app_role}') THEN
                EXECUTE format('REVOKE ALL ON TABLE risk_assessments FROM %I', '{app_role}');
                EXECUTE format(
                    'GRANT SELECT, INSERT ON TABLE risk_assessments TO %I',
                    '{app_role}'
                );
            END IF;
        END
        $$;
        """
    )

    # approval_decisions: immutable core columns; only revalidation fields writable once from NULL
    op.execute(
        f"""
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{app_role}') THEN
                EXECUTE format('REVOKE ALL ON TABLE approval_decisions FROM %I', '{app_role}');
                EXECUTE format(
                    'GRANT SELECT, INSERT, UPDATE (revalidation_passed, revalidation_detail) '
                    'ON TABLE approval_decisions TO %I',
                    '{app_role}'
                );
            END IF;
        END
        $$;
        """
    )


def downgrade() -> None:
    op.drop_constraint(
        "fk_conversations_active_pending_approval_id_approval_requests",
        "conversations",
        type_="foreignkey",
    )
    op.drop_column("conversations", "active_pending_approval_id")

    op.drop_table("handoff_tickets")

    op.execute("DROP TRIGGER IF EXISTS trg_approval_decisions_immutable ON approval_decisions")
    op.execute("DROP FUNCTION IF EXISTS fn_approval_decisions_immutable()")
    op.drop_table("approval_decisions")

    op.drop_index("idx_pending_approval_expiry", table_name="approval_requests")
    op.drop_index("idx_approval_resume_claimable", table_name="approval_requests")
    op.drop_index("uq_pending_approval_per_ticket", table_name="approval_requests")
    op.drop_table("approval_requests")

    op.drop_table("risk_assessments")

    op.drop_index("idx_after_sales_user_created", table_name="after_sales_tickets")
    op.drop_index("uq_active_after_sales_item", table_name="after_sales_tickets")
    op.drop_table("after_sales_tickets")
