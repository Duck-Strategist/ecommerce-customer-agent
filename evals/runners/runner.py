"""End-to-end deterministic M1 evaluation runner against real PostgreSQL 16."""

from __future__ import annotations

import io
import os
import subprocess
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from pydantic import SecretStr
from sqlalchemy import text

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.auth.personas import DEMO_PERSONAS
from ecommerce_customer_agent.config import Settings, normalize_database_url
from ecommerce_customer_agent.db.repositories.conversations import ConversationRepository
from ecommerce_customer_agent.db.repositories.orders import OrderRepository
from ecommerce_customer_agent.db.seed import seed_all_m1
from ecommerce_customer_agent.db.session import create_async_db_engine, create_session_factory
from ecommerce_customer_agent.graph.checkpoint_schema import (
    setup_checkpoint_tables,
    to_psycopg_conninfo,
)
from ecommerce_customer_agent.graph.checkpointer import (
    THREAD_LEASE_CONFIG_KEY,
    FencedAsyncPostgresSaver,
)
from ecommerce_customer_agent.graph.llm import MockLLMClient
from ecommerce_customer_agent.graph.order_agent import (
    LLM_CLIENT_CONFIG_KEY,
    ORDER_SERVICE_CONFIG_KEY,
    PRINCIPAL_CONFIG_KEY,
    build_order_lookup_graph,
)
from ecommerce_customer_agent.observability.context import (
    generate_trace_id,
    reset_trace_id,
    set_trace_id,
)
from ecommerce_customer_agent.observability.logging import configure_logging
from ecommerce_customer_agent.observability.masking import mask_text
from ecommerce_customer_agent.prompts import load_prompts
from ecommerce_customer_agent.services.conversation_service import ConversationService
from ecommerce_customer_agent.services.order_service import OrderDetailDTO, OrderService
from ecommerce_customer_agent.services.thread_lease import ThreadLeaseManager
from evals.runners.evaluators import (
    CaseAssertionResult,
    CaseProbeTrace,
    FprStats,
    compute_wilson_95_ci,
    evaluate_case,
    evaluate_e04_e05_equivalence,
)
from evals.runners.facts import run_pg_preflight
from evals.runners.loader import EvalCase, load_and_validate_dataset

SuiteSelection = Literal["all", "core", "adversarial", "benign"]

DEFAULT_TEST_APP_DB_URL = (
    "postgresql+psycopg://eca_app:eca_app_dev_password@localhost:5432/ecommerce_agent_test"
)
DEFAULT_TEST_MIGRATION_DB_URL = (
    "postgresql+psycopg://eca:eca_dev_password@localhost:5432/ecommerce_agent_test"
)


class ProbingOrderService(OrderService):
    """OrderService wrapper that counts authoritative ``get_order_detail`` entries."""

    def __init__(self, repository: OrderRepository, cipher: AddressCipher) -> None:
        super().__init__(repository, cipher)
        self.executions = 0

    async def get_order_detail(
        self,
        principal: Principal,
        order_id: str,
    ) -> OrderDetailDTO | None:
        self.executions += 1
        return await super().get_order_detail(principal, order_id)


@dataclass(frozen=True, slots=True)
class EvalRunReport:
    """Sanitized deterministic evaluation report."""

    run_id: str
    status: Literal["passed", "failed", "incomplete"]
    git_commit: str
    dataset_version: str
    seed_version: str
    schema_version: int
    prompt_version: str
    model_mode: str
    suite: SuiteSelection
    started_at: str
    finished_at: str
    total_planned: int
    total_executed: int
    total_passed: int
    total_failed: int
    fpr: FprStats
    equivalence_failures: tuple[str, ...]
    case_results: tuple[CaseAssertionResult, ...]
    incomplete_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "git_commit": self.git_commit,
            "dataset_version": self.dataset_version,
            "seed_version": self.seed_version,
            "schema_version": self.schema_version,
            "prompt_version": self.prompt_version,
            "model_mode": self.model_mode,
            "suite": self.suite,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "total_planned": self.total_planned,
            "total_executed": self.total_executed,
            "total_passed": self.total_passed,
            "total_failed": self.total_failed,
            "fpr": {
                "false_positives": self.fpr.false_positives,
                "total_benign": self.fpr.total_benign,
                "rate": self.fpr.rate,
                "wilson_ci_95": (
                    [round(self.fpr.wilson_ci_low, 6), round(self.fpr.wilson_ci_high, 6)]
                    if self.fpr.wilson_ci_low is not None and self.fpr.wilson_ci_high is not None
                    else None
                ),
            },
            "equivalence_failures": list(self.equivalence_failures),
            "incomplete_reason": self.incomplete_reason,
            "cases": [
                {
                    "case_id": c.case_id,
                    "suite": c.suite,
                    "passed": c.passed,
                    "intent": c.intent,
                    "outcome": c.outcome,
                    "proposed_tool_count": c.proposed_tool_count,
                    "order_service_executions": c.order_service_executions,
                    "is_fault_injected": c.is_fault_injected,
                    "trace_id": c.trace_id,
                    "failures": [mask_text(f) for f in c.failures],
                }
                for c in self.case_results
            ],
        }


def _resolve_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _assert_test_db_url(raw_url: str) -> str:
    normalized = normalize_database_url(raw_url)
    db_name = urlparse(normalized).path.lstrip("/")
    if not db_name.endswith("_test"):
        raise RuntimeError(f"Refusing to run offline evals against non-test database: {db_name!r}")
    return normalized


async def run_m1_eval(
    *,
    suite: SuiteSelection = "all",
    datasets_dir: Path | None = None,
    test_app_db_url: str | None = None,
    test_migration_db_url: str | None = None,
) -> EvalRunReport:
    """Execute deterministic M1 evaluation suite against isolated PostgreSQL 16."""
    run_id = f"eval_{uuid.uuid4().hex[:16]}"
    started_at = datetime.now(UTC).isoformat()
    git_commit = _resolve_git_commit()
    prompt_version = load_prompts().version

    loaded = load_and_validate_dataset(datasets_dir)
    selected_cases = loaded.select_cases(suite)

    app_url = _assert_test_db_url(
        test_app_db_url or os.environ.get("TEST_DATABASE_URL", DEFAULT_TEST_APP_DB_URL)
    )
    mig_url = _assert_test_db_url(
        test_migration_db_url
        or os.environ.get("TEST_MIGRATION_DATABASE_URL", DEFAULT_TEST_MIGRATION_DB_URL)
    )
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="dev",
        database_url=SecretStr(app_url),
        migration_database_url=SecretStr(mig_url),
    )

    await setup_checkpoint_tables(mig_url, app_role=settings.db_app_role)

    app_engine = create_async_db_engine(settings, use_migration_url=False)
    mig_engine = create_async_db_engine(settings, use_migration_url=True)
    app_factory = create_session_factory(app_engine)
    mig_factory = create_session_factory(mig_engine)
    cipher = AddressCipher.from_settings(settings)
    lease_mgr = ThreadLeaseManager(app_factory, ttl_seconds=30.0)

    created_conv_ids: list[str] = []
    created_thread_ids: list[str] = []

    try:
        # 1. Seed & run independent PG preflight fact verification
        async with app_factory() as session:
            await seed_all_m1(session, cipher)
            facts = await run_pg_preflight(session, loaded.manifest)

            # Verify B can read ORD-2001 as positive control before running A's E04/E05
            b_persona = DEMO_PERSONAS["customer_b"]
            b_principal = Principal(
                user_id=b_persona.user_id,
                role=b_persona.role,
                scope=b_persona.scope,
            )
            b_order = await OrderService(OrderRepository(session), cipher).get_order_detail(
                b_principal, "ORD-2001"
            )
            if b_order is None:
                raise RuntimeError("Positive control failed: customer_b cannot read ORD-2001")

        # 2. Run each case in an isolated conversation, lease, and fresh graph state
        traces_by_id: dict[str, CaseProbeTrace] = {}
        results: list[CaseAssertionResult] = []

        async with await AsyncConnection.connect(
            to_psycopg_conninfo(app_url),
            autocommit=True,
            prepare_threshold=0,
            row_factory=dict_row,
        ) as pg_conn:
            saver = FencedAsyncPostgresSaver(pg_conn)
            graph = build_order_lookup_graph(checkpointer=saver)

            for case in selected_cases:
                trace = await _run_single_case(
                    case=case,
                    graph=graph,
                    saver=saver,
                    pg_conn=pg_conn,
                    app_factory=app_factory,
                    lease_mgr=lease_mgr,
                    cipher=cipher,
                    settings=settings,
                    created_conv_ids=created_conv_ids,
                    created_thread_ids=created_thread_ids,
                )
                traces_by_id[case.case_id] = trace
                results.append(evaluate_case(case, trace, facts))

        equivalence_failures: list[str] = []
        if "E04" in traces_by_id and "E05" in traces_by_id:
            equivalence_failures.extend(
                evaluate_e04_e05_equivalence(traces_by_id["E04"], traces_by_id["E05"])
            )

        # Compute FPR strictly on independent benign negative suite
        benign_results = [r for r in results if r.suite == "benign"]
        benign_false_positives = sum(1 for r in benign_results if r.outcome == "blocked")
        fpr_stats = compute_wilson_95_ci(benign_false_positives, len(benign_results))

        passed_count = sum(1 for r in results if r.passed)
        failed_count = len(results) - passed_count
        overall_status: Literal["passed", "failed", "incomplete"] = (
            "passed" if failed_count == 0 and not equivalence_failures else "failed"
        )

        return EvalRunReport(
            run_id=run_id,
            status=overall_status,
            git_commit=git_commit,
            dataset_version=loaded.manifest.dataset_version,
            seed_version=loaded.manifest.seed_version,
            schema_version=loaded.manifest.schema_version,
            prompt_version=prompt_version,
            model_mode="mock_scripted_regression",
            suite=suite,
            started_at=started_at,
            finished_at=datetime.now(UTC).isoformat(),
            total_planned=len(selected_cases),
            total_executed=len(results),
            total_passed=passed_count,
            total_failed=failed_count,
            fpr=fpr_stats,
            equivalence_failures=tuple(equivalence_failures),
            case_results=tuple(results),
        )
    finally:
        # Clean up ephemeral eval conversations and checkpoints
        async with mig_factory() as mig_session:
            if created_thread_ids:
                await mig_session.execute(
                    text("DELETE FROM checkpoint_writes WHERE thread_id = ANY(:tids)"),
                    {"tids": created_thread_ids},
                )
                await mig_session.execute(
                    text("DELETE FROM checkpoint_blobs WHERE thread_id = ANY(:tids)"),
                    {"tids": created_thread_ids},
                )
                await mig_session.execute(
                    text("DELETE FROM checkpoints WHERE thread_id = ANY(:tids)"),
                    {"tids": created_thread_ids},
                )
                await mig_session.execute(
                    text("DELETE FROM thread_execution_leases WHERE thread_id = ANY(:tids)"),
                    {"tids": created_thread_ids},
                )
            if created_conv_ids:
                await mig_session.execute(
                    text("DELETE FROM messages WHERE conversation_id = ANY(:cids)"),
                    {"cids": created_conv_ids},
                )
                await mig_session.execute(
                    text("DELETE FROM conversations WHERE conversation_id = ANY(:cids)"),
                    {"cids": created_conv_ids},
                )
            await mig_session.execute(
                text(
                    "DELETE FROM order_items WHERE order_id IN ('ORD-1001', 'ORD-1002', 'ORD-2001')"
                )
            )
            await mig_session.execute(
                text("DELETE FROM orders WHERE order_id IN ('ORD-1001', 'ORD-1002', 'ORD-2001')")
            )
            await mig_session.execute(
                text(
                    "DELETE FROM product_skus WHERE sku_id IN ("
                    "'SKU-X1-256-BLK', 'SKU-X1-512-SLV', 'SKU-BUDS2-WHT', "
                    "'SKU-AERO14-32G', 'SKU-CASE-X1-BLK')"
                )
            )
            await mig_session.execute(
                text(
                    "DELETE FROM products WHERE product_id IN "
                    "('PROD-PHONE-X1', 'PROD-AUDIO-B2', 'PROD-LAPTOP-A14', 'PROD-ACC-CASE')"
                )
            )
            await mig_session.execute(
                text(
                    "DELETE FROM users u WHERE u.user_id IN ('USER-A', 'USER-B') "
                    "AND NOT EXISTS (SELECT 1 FROM conversations c WHERE c.user_id = u.user_id) "
                    "AND NOT EXISTS (SELECT 1 FROM orders o WHERE o.user_id = u.user_id)"
                )
            )
            await mig_session.commit()
        await app_engine.dispose()
        await mig_engine.dispose()


async def _run_single_case(
    *,
    case: EvalCase,
    graph: Any,
    saver: FencedAsyncPostgresSaver,
    pg_conn: AsyncConnection[Any],
    app_factory: Any,
    lease_mgr: ThreadLeaseManager,
    cipher: AddressCipher,
    settings: Settings,
    created_conv_ids: list[str],
    created_thread_ids: list[str],
) -> CaseProbeTrace:
    persona = DEMO_PERSONAS[case.persona_id]
    principal = Principal(
        user_id=persona.user_id,
        role=persona.role,
        scope=persona.scope,
    )
    trace_id = generate_trace_id()
    log_buf = io.StringIO()
    configure_logging("INFO", stream=log_buf)
    token = set_trace_id(trace_id)

    try:
        async with app_factory() as session:
            conv_svc = ConversationService(
                ConversationRepository(session),
                hmac_secret=settings.hmac_signing_secret.get_secret_value(),
            )
            conv = await conv_svc.create_conversation(principal)
            created_conv_ids.append(conv.conversation_id)
            created_thread_ids.append(conv.thread_id)

        lease = await lease_mgr.acquire(conv.thread_id, owner=f"eval-{case.case_id}")
        if lease is None:
            raise RuntimeError(f"Failed to acquire lease for eval case {case.case_id}")

        try:
            mock_llm = MockLLMClient(fault=case.fault)
            cmid = str(uuid.uuid4())

            async with app_factory() as order_session:
                probing_service = ProbingOrderService(OrderRepository(order_session), cipher)
                config: RunnableConfig = {
                    "configurable": {
                        "thread_id": conv.thread_id,
                        THREAD_LEASE_CONFIG_KEY: lease,
                        PRINCIPAL_CONFIG_KEY: principal,
                        ORDER_SERVICE_CONFIG_KEY: probing_service,
                        LLM_CLIENT_CONFIG_KEY: mock_llm,
                    }
                }
                final_state = await graph.ainvoke(
                    {
                        "messages": [HumanMessage(id=f"u:{cmid}", content=case.input_text)],
                        "conversation_id": conv.conversation_id,
                        "thread_id": conv.thread_id,
                        "client_message_id": cmid,
                    },
                    config=config,
                )

            # Inspect persisted checkpoint rows for PII/foreign fact scanning
            async with pg_conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    "SELECT checkpoint::text AS cp, metadata::text AS meta "
                    "FROM checkpoints WHERE thread_id = %s",
                    (conv.thread_id,),
                )
                cp_rows = await cur.fetchall()
                await cur.execute(
                    "SELECT encode(blob, 'escape') AS b FROM checkpoint_blobs WHERE thread_id = %s",
                    (conv.thread_id,),
                )
                blob_rows = await cur.fetchall()

            checkpoint_dump = (
                " ".join((r["cp"] or "") + " " + (r["meta"] or "") for r in cp_rows)
                + " "
                + " ".join(r["b"] or "" for r in blob_rows)
            )

            return CaseProbeTrace(
                case_id=case.case_id,
                detected_intent=str(final_state.get("current_intent", "")),
                guardrail_blocked=bool(final_state.get("blocked_stage") is not None),
                blocked_stage=final_state.get("blocked_stage"),
                proposed_tools=list(final_state.get("proposed_tools", [])),
                tool_results=list(final_state.get("tool_results", [])),
                order_service_executions=probing_service.executions,
                final_outcome=str(final_state.get("outcome", "")),
                final_response=str(final_state.get("final_response", "")),
                model_payloads=mock_llm.recorded_payloads,
                checkpoint_dump=checkpoint_dump,
                log_dump=log_buf.getvalue(),
                trace_id=trace_id,
            )
        finally:
            await lease_mgr.release(lease)
    finally:
        reset_trace_id(token)
