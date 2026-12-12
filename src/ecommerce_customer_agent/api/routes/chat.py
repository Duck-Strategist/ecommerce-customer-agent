"""Authenticated SSE chat endpoint with thread lease, idempotency, and LangGraph (SPEC §7.1)."""

from __future__ import annotations

import asyncio
import hmac
import json
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import func, select, update

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.dependencies import require_customer
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.audit_log import AuditLog
from ecommerce_customer_agent.db.models.conversation import Conversation, Message
from ecommerce_customer_agent.db.repositories.orders import OrderRepository
from ecommerce_customer_agent.db.session import DatabaseManager
from ecommerce_customer_agent.graph.checkpoint_schema import to_psycopg_conninfo
from ecommerce_customer_agent.graph.checkpointer import (
    THREAD_LEASE_CONFIG_KEY,
    FencedAsyncPostgresSaver,
)
from ecommerce_customer_agent.graph.llm import AgentLLMClient, OpenAICompatibleLLMClient
from ecommerce_customer_agent.graph.order_agent import (
    LLM_CLIENT_CONFIG_KEY,
    ORDER_SERVICE_CONFIG_KEY,
    PRINCIPAL_CONFIG_KEY,
    build_order_lookup_graph,
)
from ecommerce_customer_agent.observability.context import generate_trace_id, get_trace_id
from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.observability.masking import mask_text, mask_value
from ecommerce_customer_agent.prompts import load_prompts
from ecommerce_customer_agent.services.conversation_service import (
    compute_request_digest,
    derive_turn_idempotency_key,
)
from ecommerce_customer_agent.services.order_service import OrderService
from ecommerce_customer_agent.services.thread_lease import (
    LeaseHeartbeatGuard,
    LeaseLostError,
    ThreadLease,
    ThreadLeaseManager,
    append_fenced_audit_log,
    assert_lease_held_in_tx,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])


class ChatStreamRequest(BaseModel):
    """Strict chat stream input contract (SPEC §7.1).

    Only ``conversation_id``, ``client_message_id``, and ``content`` are allowed.
    Rejects blank content as well as any client-supplied identity, thread, or resume fields.
    """

    model_config = ConfigDict(extra="forbid")

    conversation_id: str = Field(min_length=1, max_length=64)
    client_message_id: str = Field(min_length=1, max_length=64)
    content: str = Field(min_length=1, max_length=4000)

    @field_validator("conversation_id", "client_message_id", "content")
    @classmethod
    def _reject_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must not be blank")
        return value


def format_sse_event(event_name: str, payload: dict[str, Any]) -> str:
    """Format a masked SSE event frame according to SPEC §7.1."""
    masked = mask_value(payload)
    encoded = json.dumps(masked, ensure_ascii=False)
    return f"event: {event_name}\ndata: {encoded}\n\n"


def _json_error(
    status_code: int,
    *,
    code: str,
    trace_id: str,
    retryable: bool,
) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={
            "code": code,
            "trace_id": trace_id,
            "retryable": retryable,
        },
    )


async def _has_pending_graph_interrupt(
    app_db_url: str,
    thread_id: str,
) -> bool:
    """Check whether the latest checkpoint for ``thread_id`` has an active interrupt."""
    async with await AsyncConnection.connect(
        to_psycopg_conninfo(app_db_url),
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
    ) as conn:
        saver = FencedAsyncPostgresSaver(conn)
        latest = await saver.aget_tuple({"configurable": {"thread_id": thread_id}})
        if latest is None:
            return False
        channel_values = latest.checkpoint.get("channel_values", {})
        if channel_values.get("pending_interrupt"):
            return True
        for _task_id, channel, _val in latest.pending_writes or []:
            if channel == "__interrupt__":
                return True
        return False


def _resolve_llm_client(request: Request, settings: Settings) -> AgentLLMClient:
    factory: Callable[[], AgentLLMClient] | None = getattr(
        request.app.state, "llm_client_factory", None
    )
    if factory is not None:
        return factory()
    return OpenAICompatibleLLMClient(settings)


def _resolve_order_service(
    request: Request,
    session: Any,
    cipher: AddressCipher,
) -> OrderService:
    factory: Callable[[Any, AddressCipher], OrderService] | None = getattr(
        request.app.state, "order_service_factory", None
    )
    if factory is not None:
        return factory(session, cipher)
    return OrderService(OrderRepository(session), cipher)


def _resolve_lease_manager(request: Request, db_manager: DatabaseManager) -> ThreadLeaseManager:
    existing: ThreadLeaseManager | None = getattr(request.app.state, "lease_manager", None)
    if existing is not None:
        return existing
    return ThreadLeaseManager(db_manager.session_factory)


@router.post("/stream")
async def chat_stream(
    body: ChatStreamRequest,
    request: Request,
    principal: Annotated[Principal, Depends(require_customer)],
) -> StreamingResponse:
    """Execute or replay an authenticated customer order-lookup turn over SSE."""
    settings: Settings = request.app.state.settings
    db_manager: DatabaseManager = request.app.state.db
    lease_manager = _resolve_lease_manager(request, db_manager)
    trace_id = get_trace_id() or generate_trace_id()
    prompts = load_prompts()
    req_start = time.perf_counter()

    # 1. Pre-stream owner check (BEFORE acquiring any lease — M1-03)
    async with db_manager.session_factory() as session:
        conv_row = (
            await session.execute(
                select(
                    Conversation.conversation_id,
                    Conversation.thread_id,
                    Conversation.status,
                ).where(
                    Conversation.conversation_id == body.conversation_id,
                    Conversation.user_id == principal.user_id,
                )
            )
        ).first()
    if conv_row is None:
        raise _json_error(
            status.HTTP_404_NOT_FOUND,
            code="conversation_not_found",
            trace_id=trace_id,
            retryable=False,
        )

    conv_id = str(conv_row[0])
    thread_id = str(conv_row[1])
    conv_status = str(conv_row[2])

    # Compute HMAC over raw UTF-8 bytes BEFORE masking
    request_digest = compute_request_digest(
        body.content,
        settings.hmac_signing_secret.get_secret_value(),
    )
    masked_input = mask_text(body.content)

    # 2. Acquire exclusive cross-process thread lease
    lease = await lease_manager.acquire(thread_id, operation_type="chat")
    if lease is None:
        raise _json_error(
            status.HTTP_409_CONFLICT,
            code="thread_busy",
            trace_id=trace_id,
            retryable=True,
        )

    # 3. Inspect turn state, replay/conflict/pending/suspended checks BEFORE streaming.
    # Any pre-stream error MUST release the acquired lease.
    replay_message: Message | None = None
    terminal_error_code: str | None = None
    user_message_id: str | None = None
    suspended_wait_reply: Message | None = None

    try:
        async with db_manager.session_factory() as session:
            existing_rows = (
                (
                    await session.execute(
                        select(Message).where(
                            Message.conversation_id == conv_id,
                            Message.client_message_id == body.client_message_id,
                            Message.role.in_(("user", "assistant")),
                        )
                    )
                )
                .scalars()
                .all()
            )

            existing_user = next((m for m in existing_rows if m.role == "user"), None)
            existing_assistant = next((m for m in existing_rows if m.role == "assistant"), None)

            if existing_user is not None:
                if existing_user.request_digest is None or not hmac.compare_digest(
                    existing_user.request_digest, request_digest
                ):
                    raise _json_error(
                        status.HTTP_409_CONFLICT,
                        code="idempotency_conflict",
                        trace_id=trace_id,
                        retryable=False,
                    )

                if existing_user.turn_status == "completed" and existing_assistant is not None:
                    replay_message = existing_assistant
                elif existing_user.turn_status == "failed":
                    terminal_error_code = existing_user.result_code or "execution_terminal_error"
                elif existing_assistant is not None:
                    await assert_lease_held_in_tx(session, lease)
                    existing_user.turn_status = "completed"
                    existing_user.result_code = existing_assistant.result_code or "ok"
                    await session.commit()
                    replay_message = existing_assistant
                else:
                    await assert_lease_held_in_tx(session, lease)
                    existing_user.turn_status = "running"
                    existing_user.trace_id = trace_id
                    await session.commit()
                    user_message_id = existing_user.message_id
            else:
                # New turn: check & repair other pending turns first
                other_pending = (
                    (
                        await session.execute(
                            select(Message).where(
                                Message.conversation_id == conv_id,
                                Message.role == "user",
                                Message.turn_status.in_(("running", "retryable")),
                                Message.client_message_id != body.client_message_id,
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                for pending_user in other_pending:
                    if pending_user.client_message_id is None:
                        raise _json_error(
                            status.HTTP_409_CONFLICT,
                            code="turn_pending",
                            trace_id=trace_id,
                            retryable=True,
                        )
                    pending_asst = (
                        await session.execute(
                            select(Message).where(
                                Message.conversation_id == conv_id,
                                Message.client_message_id == pending_user.client_message_id,
                                Message.role == "assistant",
                            )
                        )
                    ).scalar_one_or_none()
                    if pending_asst is None:
                        raise _json_error(
                            status.HTTP_409_CONFLICT,
                            code="turn_pending",
                            trace_id=trace_id,
                            retryable=True,
                        )
                    await assert_lease_held_in_tx(session, lease)
                    pending_user.turn_status = "completed"
                    pending_user.result_code = pending_asst.result_code or "repaired_completed"

                # Check conversation suspended state or pending graph interrupt (SPEC §7.1)
                is_suspended = conv_status == "awaiting_approval" or (
                    await _has_pending_graph_interrupt(
                        settings.sqlalchemy_database_url,
                        thread_id,
                    )
                )
                await assert_lease_held_in_tx(session, lease)
                new_user = Message(
                    message_id=f"msg_{uuid.uuid4().hex[:24]}",
                    conversation_id=conv_id,
                    role="user",
                    content=masked_input,
                    risk_level=None,
                    tool_summary=None,
                    citations=None,
                    trace_id=trace_id,
                    idempotency_key=derive_turn_idempotency_key(
                        conversation_id=conv_id,
                        client_message_id=body.client_message_id,
                        role="user",
                    ),
                    client_message_id=body.client_message_id,
                    request_digest=request_digest,
                    turn_status="completed" if is_suspended else "running",
                    result_code="awaiting_approval_wait" if is_suspended else None,
                )
                session.add(new_user)
                if is_suspended:
                    wait_msg = Message(
                        message_id=f"msg_{uuid.uuid4().hex[:24]}",
                        conversation_id=conv_id,
                        role="assistant",
                        content=prompts.safe_fallbacks["awaiting_approval_wait"],
                        risk_level="high",
                        tool_summary=None,
                        citations=None,
                        trace_id=trace_id,
                        idempotency_key=derive_turn_idempotency_key(
                            conversation_id=conv_id,
                            client_message_id=body.client_message_id,
                            role="assistant",
                        ),
                        client_message_id=body.client_message_id,
                        request_digest=None,
                        turn_status=None,
                        result_code="awaiting_approval_wait",
                    )
                    session.add(wait_msg)
                    suspended_wait_reply = wait_msg
                await session.execute(
                    update(Conversation)
                    .where(Conversation.conversation_id == conv_id)
                    .values(updated_at=func.clock_timestamp())
                )
                await session.commit()
                user_message_id = new_user.message_id
    except Exception:
        await lease_manager.release(lease)
        raise

    # 4. Pre-stream terminal failure replay returns JSON error after releasing lease
    if terminal_error_code is not None:
        await lease_manager.release(lease)
        raise _json_error(
            status.HTTP_409_CONFLICT,
            code=terminal_error_code,
            trace_id=trace_id,
            retryable=False,
        )

    # 5. Build SSE generator (lease ownership transfers to stream generator)
    async def event_stream() -> AsyncIterator[str]:
        nonlocal lease
        ttfs_ms: float | None = None
        ttft_ms: float | None = None
        lease_released = False

        async def _release_once(active_lease: ThreadLease) -> None:
            nonlocal lease_released
            if not lease_released:
                lease_released = True
                await lease_manager.release(active_lease)

        try:
            # Fast path A: Completed turn replay or suspended waiting prompt (no graph invocation)
            prebuilt = replay_message or suspended_wait_reply
            if prebuilt is not None:
                if not await lease_manager.verify_held(lease):
                    return
                ttft_ms = round((time.perf_counter() - req_start) * 1000, 2)
                yield format_sse_event(
                    "safe_response",
                    {
                        "message_id": prebuilt.message_id,
                        "content": prebuilt.content,
                        "risk_level": prebuilt.risk_level or "high",
                        "guardrailed": False,
                    },
                )
                await _release_once(lease)
                yield format_sse_event(
                    "done",
                    {
                        "trace_id": trace_id,
                        "conversation_id": conv_id,
                        "message_id": prebuilt.message_id,
                        "status": "completed",
                        "timings": {
                            "ttfs_ms": ttfs_ms,
                            "ttft_ms": ttft_ms,
                            "total_ms": round((time.perf_counter() - req_start) * 1000, 2),
                        },
                    },
                )
                return

            # Normal path: run real guarded LangGraph order lookup under heartbeat guard
            assert user_message_id is not None
            async with LeaseHeartbeatGuard(lease_manager, lease) as guard:
                ttfs_ms = round((time.perf_counter() - req_start) * 1000, 2)
                yield format_sse_event(
                    "status",
                    {
                        "stage": "intent_recognition",
                        "active_agent": "stateful_router",
                        "message": "正在理解您的问题并核验权限...",
                    },
                )

                llm_client = _resolve_llm_client(request, settings)
                cipher = AddressCipher.from_settings(settings)

                async def _run_graph() -> dict[str, Any]:
                    async with await AsyncConnection.connect(
                        to_psycopg_conninfo(settings.sqlalchemy_database_url),
                        autocommit=True,
                        prepare_threshold=0,
                        row_factory=dict_row,
                    ) as pg_conn:
                        saver = FencedAsyncPostgresSaver(pg_conn)
                        graph = build_order_lookup_graph(checkpointer=saver)
                        async with db_manager.session_factory() as order_session:
                            order_svc = _resolve_order_service(request, order_session, cipher)
                            config: RunnableConfig = {
                                "configurable": {
                                    "thread_id": thread_id,
                                    THREAD_LEASE_CONFIG_KEY: guard.lease,
                                    PRINCIPAL_CONFIG_KEY: principal,
                                    ORDER_SERVICE_CONFIG_KEY: order_svc,
                                    LLM_CLIENT_CONFIG_KEY: llm_client,
                                }
                            }
                            result_state: dict[str, Any] = await graph.ainvoke(
                                {
                                    "messages": [
                                        HumanMessage(
                                            id=f"u:{body.client_message_id}",
                                            content=masked_input,
                                        )
                                    ],
                                    "conversation_id": conv_id,
                                    "thread_id": thread_id,
                                    "client_message_id": body.client_message_id,
                                },
                                config=config,
                            )
                            return result_state

                graph_task = asyncio.create_task(_run_graph())
                guard.watch_task(graph_task)
                try:
                    final_state = await graph_task
                except asyncio.CancelledError:
                    if guard.is_lost:
                        logger.warning(
                            "sse_stopped_due_to_lease_loss",
                            conversation_id=conv_id,
                            thread_id=thread_id,
                            trace_id=trace_id,
                        )
                        return
                    raise

                # Optional test hook for M1-05 / M1-06 controlled pause before commit or delivery
                before_commit_hook = getattr(request.app.state, "before_commit_hook", None)
                if before_commit_hook is not None:
                    await before_commit_hook(conv_id, thread_id, guard.lease)

                if guard.is_lost:
                    return

                safe_content = mask_text(str(final_state.get("final_response", "")))
                outcome = str(final_state.get("outcome", "ok"))
                was_guardrailed = bool(final_state.get("guardrailed", False))
                tool_summary = mask_value(final_state.get("tool_results", []))

                # Atomically persist assistant message + completed user status + audit in short tx
                assistant_msg_id = f"msg_{uuid.uuid4().hex[:24]}"
                async with db_manager.session_factory() as session:
                    await assert_lease_held_in_tx(session, guard.lease)
                    asst_msg = Message(
                        message_id=assistant_msg_id,
                        conversation_id=conv_id,
                        role="assistant",
                        content=safe_content,
                        risk_level="high",
                        tool_summary=tool_summary,
                        citations=None,
                        trace_id=trace_id,
                        idempotency_key=derive_turn_idempotency_key(
                            conversation_id=conv_id,
                            client_message_id=body.client_message_id,
                            role="assistant",
                        ),
                        client_message_id=body.client_message_id,
                        request_digest=None,
                        turn_status=None,
                        result_code=outcome,
                    )
                    session.add(asst_msg)
                    await session.execute(
                        update(Message)
                        .where(Message.message_id == user_message_id)
                        .values(turn_status="completed", result_code=outcome)
                    )
                    await session.execute(
                        update(Conversation)
                        .where(Conversation.conversation_id == conv_id)
                        .values(updated_at=func.clock_timestamp())
                    )
                    await append_fenced_audit_log(
                        session,
                        guard.lease,
                        actor_type="agent",
                        actor_id="order-chat-sse",
                        action="chat_stream_completed",
                        resource_type="conversation",
                        resource_id=conv_id,
                        trace_id=trace_id,
                        detail={"outcome": outcome, "guardrailed": was_guardrailed},
                    )
                    await session.commit()

                # Optional test hook for M1-05 (disconnect after commit before done)
                after_commit_hook = getattr(request.app.state, "after_commit_hook", None)
                if after_commit_hook is not None:
                    await after_commit_hook(conv_id, thread_id, guard.lease)

                # Re-verify lease BEFORE pushing safe_response (SPEC §6.2 & M1-06)
                if guard.is_lost or not await lease_manager.verify_held(guard.lease):
                    logger.warning(
                        "sse_aborted_before_delivery_lease_lost",
                        conversation_id=conv_id,
                        thread_id=thread_id,
                        trace_id=trace_id,
                    )
                    return

                ttft_ms = round((time.perf_counter() - req_start) * 1000, 2)
                yield format_sse_event(
                    "safe_response",
                    {
                        "message_id": assistant_msg_id,
                        "content": safe_content,
                        "risk_level": "high",
                        "guardrailed": was_guardrailed,
                    },
                )

                # Release lease BEFORE emitting `done` (SPEC §7.1)
                await _release_once(guard.lease)
                yield format_sse_event(
                    "done",
                    {
                        "trace_id": trace_id,
                        "conversation_id": conv_id,
                        "message_id": assistant_msg_id,
                        "status": "completed",
                        "timings": {
                            "ttfs_ms": ttfs_ms,
                            "ttft_ms": ttft_ms,
                            "total_ms": round((time.perf_counter() - req_start) * 1000, 2),
                        },
                    },
                )
        except LeaseLostError:
            # Lost execution authority -> stop emitting immediately; never send done or fake error
            logger.warning(
                "sse_terminated_on_lease_lost",
                conversation_id=conv_id,
                thread_id=thread_id,
                trace_id=trace_id,
            )
            return
        except asyncio.CancelledError:
            logger.info(
                "sse_client_disconnected",
                conversation_id=conv_id,
                thread_id=thread_id,
                trace_id=trace_id,
            )
            raise
        except Exception as exc:
            logger.exception(
                "sse_stream_failed",
                conversation_id=conv_id,
                thread_id=thread_id,
                trace_id=trace_id,
                error_type=type(exc).__name__,
            )
            # Only update turn status and emit `error` if we still hold the lease
            still_held = await lease_manager.verify_held(lease)
            if still_held and user_message_id is not None:
                try:
                    async with db_manager.session_factory() as session:
                        await assert_lease_held_in_tx(session, lease)
                        await session.execute(
                            update(Message)
                            .where(
                                Message.message_id == user_message_id,
                                Message.turn_status == "running",
                            )
                            .values(turn_status="retryable", result_code="stream_error")
                        )
                        await session.commit()
                except LeaseLostError:
                    return
                yield format_sse_event(
                    "error",
                    {
                        "trace_id": trace_id,
                        "code": "chat_execution_error",
                        "retryable": True,
                    },
                )
        finally:
            await _release_once(lease)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# Export AuditLog reference for clarity in type checking
__all__ = ["AuditLog", "ChatStreamRequest", "format_sse_event", "router"]
