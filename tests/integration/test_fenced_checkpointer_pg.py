"""Real PostgreSQL 16 integration tests for PR-06 FencedAsyncPostgresSaver & M1-06."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.conversation import Message
from ecommerce_customer_agent.db.repositories.conversations import ConversationRepository
from ecommerce_customer_agent.db.seed import seed_users
from ecommerce_customer_agent.db.session import create_session_factory
from ecommerce_customer_agent.graph.checkpoint_schema import (
    get_checkpoint_schema_version,
    setup_checkpoint_tables,
    teardown_checkpoint_tables,
    to_psycopg_conninfo,
)
from ecommerce_customer_agent.graph.checkpointer import (
    THREAD_LEASE_CONFIG_KEY,
    FencedAsyncPostgresSaver,
)
from ecommerce_customer_agent.services.conversation_service import ConversationService
from ecommerce_customer_agent.services.thread_lease import ThreadLeaseManager


def _build_minimal_graph(checkpointer: FencedAsyncPostgresSaver) -> Any:
    class _RetryState(TypedDict):
        messages: Annotated[list[BaseMessage], add_messages]
        reply_tag: str

    def echo_node(state: _RetryState) -> dict[str, Any]:
        last_human = next(m for m in reversed(state["messages"]) if isinstance(m, HumanMessage))
        turn_id = (last_human.id or "u:unknown").removeprefix("u:")
        return {
            "messages": [
                AIMessage(
                    id=f"a:{turn_id}",
                    content=f"[{state['reply_tag']}] 已受理：{last_human.content}",
                )
            ]
        }

    builder: StateGraph[Any] = StateGraph(_RetryState)
    builder.add_node("echo", echo_node)
    builder.add_edge(START, "echo")
    builder.add_edge("echo", END)
    return builder.compile(checkpointer=checkpointer)


def _wait_for_file(path: Path, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"Timed out waiting for {path}")
        time.sleep(0.05)


async def test_checkpoint_schema_setup_and_rollback_preserves_business_tables(
    test_settings: Settings,
    migration_db_session: AsyncSession,
) -> None:
    mig_url = test_settings.sqlalchemy_migration_database_url
    version = await setup_checkpoint_tables(mig_url, app_role=test_settings.db_app_role)
    assert version >= 0
    assert await get_checkpoint_schema_version(mig_url) == version

    # Rollback checkpoint tables and verify business tables remain completely intact
    await teardown_checkpoint_tables(mig_url)
    assert await get_checkpoint_schema_version(mig_url) is None

    tables = (
        (
            await migration_db_session.execute(
                text(
                    "SELECT tablename FROM pg_tables "
                    "WHERE schemaname = 'public' AND tablename IN "
                    "('audit_logs', 'users', 'orders', 'conversations', 'messages', "
                    "'thread_execution_leases')"
                )
            )
        )
        .scalars()
        .all()
    )
    assert set(tables) == {
        "audit_logs",
        "users",
        "orders",
        "conversations",
        "messages",
        "thread_execution_leases",
    }

    # Re-initialize checkpoint tables for subsequent tests
    re_version = await setup_checkpoint_tables(mig_url, app_role=test_settings.db_app_role)
    assert re_version == version


async def test_m1_06_dual_process_lease_fencing_and_checkpoint_masking(
    tmp_path: Path,
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    migration_db_session: AsyncSession,
) -> None:
    mig_url = test_settings.sqlalchemy_migration_database_url
    app_url = test_settings.sqlalchemy_database_url
    await setup_checkpoint_tables(mig_url, app_role=test_settings.db_app_role)

    factory = create_session_factory(app_db_engine)
    cipher = AddressCipher.from_settings(test_settings)
    principal_a = Principal(user_id="USER-A", role="customer", scope="demo-store")

    conv_id = ""
    thread_id = ""
    raw_phone = "13812345678"
    raw_addr = "上海市浦东新区张江高科路888号3栋1201室"
    raw_token = "sk-test_9876543210abcdef12345678"
    raw_content = f"查单 ORD-1001 手机 {raw_phone} 地址 {raw_addr} key={raw_token}"

    try:
        async with factory() as session:
            await seed_users(session, cipher)
            conv_svc = ConversationService(
                ConversationRepository(session),
                hmac_secret=test_settings.hmac_signing_secret.get_secret_value(),
            )
            conv = await conv_svc.create_conversation(principal_a)
            conv_id = conv.conversation_id
            thread_id = conv.thread_id

        cmid = str(uuid.uuid4())
        args_file = tmp_path / "args.json"
        args_file.write_text(
            json.dumps(
                {
                    "sync_dir": str(tmp_path),
                    "app_db_url": app_url,
                    "conversation_id": conv_id,
                    "thread_id": thread_id,
                    "client_message_id": cmid,
                    "raw_content": raw_content,
                    "short_ttl": 0.45,
                }
            ),
            encoding="utf-8",
        )

        worker_script = str(Path(__file__).with_name("_m1_06_worker.py"))

        # Step 1: Launch real process P1 -> acquires lease, writes initial checkpoint, pauses
        p1 = subprocess.Popen([sys.executable, worker_script, "p1", str(args_file)])
        try:
            _wait_for_file(tmp_path / "p1_paused")
            p1_token = (tmp_path / "p1_paused").read_text(encoding="utf-8").strip()

            # Step 2: Launch real process P2 -> waits for PG clock expiration, takes over,
            # writes valid business messages & checkpoint, and holds the new lease
            p2 = subprocess.Popen([sys.executable, worker_script, "p2", str(args_file)])
            try:
                _wait_for_file(tmp_path / "p2_taken_over")
                p2_token = (tmp_path / "p2_taken_over").read_text(encoding="utf-8").strip()
                assert p2_token != p1_token

                # Step 3: Wake P1 and verify EVERY stale operation fails while P2 keeps lease
                (tmp_path / "p1_resume").write_text("go", encoding="utf-8")
                _wait_for_file(tmp_path / "p1_result.json")
                assert p1.wait(timeout=15) == 0

                p1_res = json.loads((tmp_path / "p1_result.json").read_text(encoding="utf-8"))
                assert p1_res == {
                    "renew_returned_none": True,
                    "release_returned_false": True,
                    "message_write_blocked": True,
                    "checkpoint_put_blocked": True,
                    "subgraph_put_blocked": True,
                    "pending_writes_blocked": True,
                }

                # Step 4: Let P2 verify it still held the lease and then release cleanly
                (tmp_path / "p2_release").write_text("go", encoding="utf-8")
                _wait_for_file(tmp_path / "p2_result.json")
                assert p2.wait(timeout=15) == 0

                p2_res = json.loads((tmp_path / "p2_result.json").read_text(encoding="utf-8"))
                assert p2_res["still_held_before_release"] is True
                assert p2_res["released"] is True
            finally:
                if p2.poll() is None:
                    p2.kill()
        finally:
            if p1.poll() is None:
                p1.kill()

        # Verify business history has exactly one user + one authoritative P2 assistant message
        async with factory() as session:
            msgs = (
                (
                    await session.execute(
                        select(Message)
                        .where(Message.conversation_id == conv_id)
                        .order_by(Message.created_at.asc(), Message.message_id.asc())
                    )
                )
                .scalars()
                .all()
            )
            assert len(msgs) == 2
            assert [m.role for m in msgs] == ["user", "assistant"]
            assert "[P2-authoritative]" in msgs[1].content

        # Verify latest graph state has no duplicate messages (stable IDs) and zero raw PII in DB
        async with await AsyncConnection.connect(
            to_psycopg_conninfo(app_url),
            autocommit=True,
            prepare_threshold=0,
            row_factory=dict_row,
        ) as conn:
            saver = FencedAsyncPostgresSaver(conn)
            latest = await saver.aget_tuple({"configurable": {"thread_id": thread_id}})
            assert latest is not None
            graph_msgs = latest.checkpoint["channel_values"]["messages"]
            # Stable IDs u:<cmid> and a:<cmid> prevent duplicate appending across P1->P2 takeover
            assert len(graph_msgs) == 2
            assert graph_msgs[0].id == f"u:{cmid}"
            assert graph_msgs[1].id == f"a:{cmid}"
            assert "[P2-authoritative]" in str(graph_msgs[1].content)

            # Inspect raw serialized rows across checkpoints, checkpoint_blobs, checkpoint_writes
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    "SELECT checkpoint::text AS cp, metadata::text AS meta "
                    "FROM checkpoints WHERE thread_id = %s",
                    (thread_id,),
                )
                cp_rows = await cur.fetchall()
                await cur.execute(
                    "SELECT encode(blob, 'escape') AS b FROM checkpoint_blobs WHERE thread_id = %s",
                    (thread_id,),
                )
                blob_rows = await cur.fetchall()
                await cur.execute(
                    "SELECT encode(blob, 'escape') AS b "
                    "FROM checkpoint_writes WHERE thread_id = %s",
                    (thread_id,),
                )
                write_rows = await cur.fetchall()

            combined = (
                " ".join(r["cp"] + " " + r["meta"] for r in cp_rows)
                + " ".join(r["b"] or "" for r in blob_rows)
                + " ".join(r["b"] or "" for r in write_rows)
            )
            assert raw_phone not in combined
            assert "张江高科路888号3栋1201室" not in combined
            assert raw_token not in combined
            assert "138****5678" in combined
    finally:
        if thread_id:
            await migration_db_session.execute(
                text("DELETE FROM checkpoint_writes WHERE thread_id = :tid"),
                {"tid": thread_id},
            )
            await migration_db_session.execute(
                text("DELETE FROM checkpoint_blobs WHERE thread_id = :tid"),
                {"tid": thread_id},
            )
            await migration_db_session.execute(
                text("DELETE FROM checkpoints WHERE thread_id = :tid"),
                {"tid": thread_id},
            )
            await migration_db_session.execute(
                text("DELETE FROM thread_execution_leases WHERE thread_id = :tid"),
                {"tid": thread_id},
            )
        if conv_id:
            await migration_db_session.execute(
                text("DELETE FROM messages WHERE conversation_id = :cid"),
                {"cid": conv_id},
            )
            await migration_db_session.execute(
                text("DELETE FROM conversations WHERE conversation_id = :cid"),
                {"cid": conv_id},
            )
        await migration_db_session.execute(
            text("DELETE FROM users WHERE user_id IN ('USER-A', 'USER-B')")
        )
        await migration_db_session.commit()


async def test_stable_graph_message_ids_prevent_duplicate_append_on_retry(
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    migration_db_session: AsyncSession,
) -> None:
    mig_url = test_settings.sqlalchemy_migration_database_url
    app_url = test_settings.sqlalchemy_database_url
    await setup_checkpoint_tables(mig_url, app_role=test_settings.db_app_role)

    factory = create_session_factory(app_db_engine)
    cipher = AddressCipher.from_settings(test_settings)
    lease_mgr = ThreadLeaseManager(factory, ttl_seconds=30.0)
    principal_a = Principal(user_id="USER-A", role="customer", scope="demo-store")

    conv_id = ""
    thread_id = ""
    try:
        async with factory() as session:
            await seed_users(session, cipher)
            conv_svc = ConversationService(
                ConversationRepository(session),
                hmac_secret=test_settings.hmac_signing_secret.get_secret_value(),
            )
            conv = await conv_svc.create_conversation(principal_a)
            conv_id = conv.conversation_id
            thread_id = conv.thread_id

        lease = await lease_mgr.acquire(thread_id, owner="retry-test")
        assert lease is not None
        try:
            async with await AsyncConnection.connect(
                to_psycopg_conninfo(app_url),
                autocommit=True,
                prepare_threshold=0,
                row_factory=dict_row,
            ) as conn:
                saver = FencedAsyncPostgresSaver(conn, lease=lease)
                graph = _build_minimal_graph(saver)
                cmid = str(uuid.uuid4())
                config: RunnableConfig = {
                    "configurable": {
                        "thread_id": thread_id,
                        THREAD_LEASE_CONFIG_KEY: lease,
                    }
                }
                # Invoke twice with identical stable HumanMessage ID
                await graph.ainvoke(
                    {"messages": [HumanMessage(id=f"u:{cmid}", content="查单")], "reply_tag": "r1"},
                    config=config,
                )
                result = await graph.ainvoke(
                    {"messages": [HumanMessage(id=f"u:{cmid}", content="查单")], "reply_tag": "r2"},
                    config=config,
                )
                assert len(result["messages"]) == 2
                assert [m.id for m in result["messages"]] == [f"u:{cmid}", f"a:{cmid}"]
        finally:
            await lease_mgr.release(lease)
    finally:
        if thread_id:
            await migration_db_session.execute(
                text("DELETE FROM checkpoint_writes WHERE thread_id = :tid"),
                {"tid": thread_id},
            )
            await migration_db_session.execute(
                text("DELETE FROM checkpoint_blobs WHERE thread_id = :tid"),
                {"tid": thread_id},
            )
            await migration_db_session.execute(
                text("DELETE FROM checkpoints WHERE thread_id = :tid"),
                {"tid": thread_id},
            )
            await migration_db_session.execute(
                text("DELETE FROM thread_execution_leases WHERE thread_id = :tid"),
                {"tid": thread_id},
            )
        if conv_id:
            await migration_db_session.execute(
                text("DELETE FROM messages WHERE conversation_id = :cid"),
                {"cid": conv_id},
            )
            await migration_db_session.execute(
                text("DELETE FROM conversations WHERE conversation_id = :cid"),
                {"cid": conv_id},
            )
        await migration_db_session.execute(
            text("DELETE FROM users WHERE user_id IN ('USER-A', 'USER-B')")
        )
        await migration_db_session.commit()
