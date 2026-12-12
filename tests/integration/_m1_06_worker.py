"""Real subprocess worker for the M1-06 dual-process lease fencing experiment."""

from __future__ import annotations

import asyncio
import json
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
from pydantic import SecretStr

from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.conversation import Message
from ecommerce_customer_agent.db.session import create_async_db_engine, create_session_factory
from ecommerce_customer_agent.graph.checkpoint_schema import to_psycopg_conninfo
from ecommerce_customer_agent.graph.checkpointer import (
    THREAD_LEASE_CONFIG_KEY,
    FencedAsyncPostgresSaver,
)
from ecommerce_customer_agent.services.conversation_service import (
    compute_request_digest,
    derive_turn_idempotency_key,
)
from ecommerce_customer_agent.services.thread_lease import (
    LeaseLostError,
    ThreadLeaseManager,
    assert_lease_held_in_tx,
)


class _MinimalState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    reply_tag: str


def _build_minimal_graph(checkpointer: FencedAsyncPostgresSaver) -> Any:
    def echo_node(state: _MinimalState) -> dict[str, Any]:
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

    builder: StateGraph[Any] = StateGraph(_MinimalState)
    builder.add_node("echo", echo_node)
    builder.add_edge(START, "echo")
    builder.add_edge("echo", END)
    return builder.compile(checkpointer=checkpointer)


def _wait_for_file(path: Path, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"Timed out waiting for signal file {path}")
        time.sleep(0.05)


async def _run_p1(args: dict[str, Any]) -> None:
    sync_dir = Path(args["sync_dir"])
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=SecretStr(args["app_db_url"]),
    )
    engine = create_async_db_engine(settings)
    factory = create_session_factory(engine)
    lease_mgr = ThreadLeaseManager(factory, ttl_seconds=float(args["short_ttl"]))

    try:
        lease = await lease_mgr.acquire(
            args["thread_id"],
            owner="process-P1",
            ttl_seconds=float(args["short_ttl"]),
        )
        if lease is None:
            raise RuntimeError("P1 failed to acquire initial lease")

        conninfo = to_psycopg_conninfo(args["app_db_url"])
        async with await AsyncConnection.connect(
            conninfo,
            autocommit=True,
            prepare_threshold=0,
            row_factory=dict_row,
        ) as conn:
            saver = FencedAsyncPostgresSaver(conn, lease=lease)
            graph = _build_minimal_graph(saver)
            config: RunnableConfig = {
                "configurable": {
                    "thread_id": args["thread_id"],
                    THREAD_LEASE_CONFIG_KEY: lease,
                }
            }
            # 1. P1 writes initial checkpoint cleanly, holding no DB row lock afterwards
            await graph.ainvoke(
                {
                    "messages": [
                        HumanMessage(
                            id=f"u:{args['client_message_id']}",
                            content=args["raw_content"],
                        )
                    ],
                    "reply_tag": "P1-init",
                },
                config=config,
            )
            latest = await saver.aget_tuple(config)
            assert latest is not None

            # Signal main test that P1 is paused with no heartbeat and no held row lock
            (sync_dir / "p1_paused").write_text(lease.lease_token, encoding="utf-8")

            # Wait until P2 has taken over and main test wakes P1
            _wait_for_file(sync_dir / "p1_resume")

            # 3. P1 wakes up and attempts every forbidden operation
            results: dict[str, Any] = {}
            results["renew_returned_none"] = (await lease_mgr.renew(lease)) is None
            results["release_returned_false"] = (await lease_mgr.release(lease)) is False

            # Attempt fenced business message write
            try:
                async with factory() as session:
                    await assert_lease_held_in_tx(session, lease)
                    session.add(
                        Message(
                            message_id=f"msg_p1_stale_{uuid.uuid4().hex[:12]}",
                            conversation_id=args["conversation_id"],
                            role="assistant",
                            content="stale p1 answer",
                            trace_id="tr_p1_stale",
                            idempotency_key=f"stale:{uuid.uuid4().hex}",
                            client_message_id=args["client_message_id"],
                        )
                    )
                    await session.commit()
                results["message_write_blocked"] = False
            except LeaseLostError:
                results["message_write_blocked"] = True

            # Attempt fenced checkpoint write (aput)
            try:
                stale_cp = dict(latest.checkpoint)
                stale_cp["id"] = f"cp_stale_{uuid.uuid4().hex[:12]}"
                await saver.aput(
                    {
                        "configurable": {
                            "thread_id": args["thread_id"],
                            "checkpoint_ns": "",
                            "checkpoint_id": latest.checkpoint["id"],
                            THREAD_LEASE_CONFIG_KEY: lease,
                        }
                    },
                    stale_cp,  # type: ignore[arg-type]
                    {"source": "loop", "step": 99, "parents": {}},
                    {},
                )
                results["checkpoint_put_blocked"] = False
            except LeaseLostError:
                results["checkpoint_put_blocked"] = True

            # Attempt fenced subgraph checkpoint write (aput with non-empty checkpoint_ns)
            try:
                sub_cp = dict(latest.checkpoint)
                sub_cp["id"] = f"cp_sub_stale_{uuid.uuid4().hex[:12]}"
                await saver.aput(
                    {
                        "configurable": {
                            "thread_id": args["thread_id"],
                            "checkpoint_ns": "subgraph:order_agent",
                            "checkpoint_id": None,
                            THREAD_LEASE_CONFIG_KEY: lease,
                        }
                    },
                    sub_cp,  # type: ignore[arg-type]
                    {"source": "loop", "step": 1, "parents": {}},
                    {},
                )
                results["subgraph_put_blocked"] = False
            except LeaseLostError:
                results["subgraph_put_blocked"] = True

            # Attempt fenced pending writes (aput_writes)
            try:
                await saver.aput_writes(
                    {
                        "configurable": {
                            "thread_id": args["thread_id"],
                            "checkpoint_ns": "",
                            "checkpoint_id": latest.checkpoint["id"],
                            THREAD_LEASE_CONFIG_KEY: lease,
                        }
                    },
                    [("messages", "stale pending write")],
                    task_id="task-p1-stale",
                )
                results["pending_writes_blocked"] = False
            except LeaseLostError:
                results["pending_writes_blocked"] = True

            (sync_dir / "p1_result.json").write_text(json.dumps(results), encoding="utf-8")
    finally:
        await engine.dispose()


async def _run_p2(args: dict[str, Any]) -> None:
    sync_dir = Path(args["sync_dir"])
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=SecretStr(args["app_db_url"]),
    )
    engine = create_async_db_engine(settings)
    factory = create_session_factory(engine)
    lease_mgr = ThreadLeaseManager(factory, ttl_seconds=30.0)

    try:
        # Poll PostgreSQL until P1's short lease expires per PG clock_timestamp()
        lease = None
        deadline = time.monotonic() + 10.0
        while lease is None and time.monotonic() < deadline:
            lease = await lease_mgr.acquire(
                args["thread_id"],
                owner="process-P2",
                ttl_seconds=30.0,
            )
            if lease is None:
                await asyncio.sleep(0.08)

        if lease is None:
            raise RuntimeError("P2 failed to take over expired lease")

        conninfo = to_psycopg_conninfo(args["app_db_url"])
        async with await AsyncConnection.connect(
            conninfo,
            autocommit=True,
            prepare_threshold=0,
            row_factory=dict_row,
        ) as conn:
            saver = FencedAsyncPostgresSaver(conn, lease=lease)
            graph = _build_minimal_graph(saver)
            config: RunnableConfig = {
                "configurable": {
                    "thread_id": args["thread_id"],
                    THREAD_LEASE_CONFIG_KEY: lease,
                }
            }
            # P2 writes authoritative checkpoint using stable turn message IDs
            await graph.ainvoke(
                {
                    "messages": [
                        HumanMessage(
                            id=f"u:{args['client_message_id']}",
                            content=args["raw_content"],
                        )
                    ],
                    "reply_tag": "P2-authoritative",
                },
                config=config,
            )

        # P2 commits authoritative user + assistant business messages under fenced tx
        async with factory() as session:
            await assert_lease_held_in_tx(session, lease)
            session.add(
                Message(
                    message_id=f"msg_p2_u_{uuid.uuid4().hex[:12]}",
                    conversation_id=args["conversation_id"],
                    role="user",
                    content="请查订单 ORD-1001，手机 138****5678",
                    trace_id="tr_p2",
                    idempotency_key=derive_turn_idempotency_key(
                        conversation_id=args["conversation_id"],
                        client_message_id=args["client_message_id"],
                        role="user",
                    ),
                    client_message_id=args["client_message_id"],
                    request_digest=compute_request_digest(
                        args["raw_content"],
                        settings.hmac_signing_secret.get_secret_value(),
                    ),
                    turn_status="completed",
                    result_code="ok",
                )
            )
            session.add(
                Message(
                    message_id=f"msg_p2_a_{uuid.uuid4().hex[:12]}",
                    conversation_id=args["conversation_id"],
                    role="assistant",
                    content="[P2-authoritative] 订单 ORD-1001 查询结果",
                    risk_level="high",
                    trace_id="tr_p2",
                    idempotency_key=derive_turn_idempotency_key(
                        conversation_id=args["conversation_id"],
                        client_message_id=args["client_message_id"],
                        role="assistant",
                    ),
                    client_message_id=args["client_message_id"],
                    result_code="ok",
                )
            )
            await session.commit()

        # Keep lease active while P1 wakes up and tries to tamper
        (sync_dir / "p2_taken_over").write_text(lease.lease_token, encoding="utf-8")
        _wait_for_file(sync_dir / "p2_release")

        still_held_before_release = await lease_mgr.verify_held(lease)
        released = await lease_mgr.release(lease)
        (sync_dir / "p2_result.json").write_text(
            json.dumps(
                {
                    "lease_token": lease.lease_token,
                    "still_held_before_release": still_held_before_release,
                    "released": released,
                }
            ),
            encoding="utf-8",
        )
    finally:
        await engine.dispose()


def main() -> None:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    role = sys.argv[1]
    payload = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    if role == "p1":
        asyncio.run(_run_p1(payload))
    elif role == "p2":
        asyncio.run(_run_p2(payload))
    else:
        raise ValueError(f"Unknown worker role: {role!r}")


if __name__ == "__main__":
    main()
