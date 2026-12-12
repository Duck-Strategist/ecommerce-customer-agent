"""Idempotent, lease-fenced chat turn orchestration service (SPEC §5.2, §6.2, §7.1)."""

from __future__ import annotations

import asyncio
import hmac
import uuid
from dataclasses import dataclass
from typing import Any, Protocol

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.db.models.conversation import Conversation, Message
from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.observability.masking import mask_text, mask_value
from ecommerce_customer_agent.services.conversation_service import (
    RiskLevel,
    compute_request_digest,
    derive_turn_idempotency_key,
)
from ecommerce_customer_agent.services.thread_lease import (
    LeaseHeartbeatGuard,
    LeaseLostError,
    ThreadBusyError,
    ThreadLease,
    ThreadLeaseManager,
    append_fenced_audit_log,
    assert_lease_held_in_tx,
)

logger = get_logger(__name__)


class ChatTurnError(Exception):
    """Base structured error for chat turn execution."""

    def __init__(self, *, code: str, status_code: int, retryable: bool, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.retryable = retryable


class ConversationNotFoundError(ChatTurnError):
    def __init__(self) -> None:
        super().__init__(
            code="conversation_not_found",
            status_code=404,
            retryable=False,
            message="Conversation not found or unauthorized",
        )


class IdempotencyConflictError(ChatTurnError):
    def __init__(self) -> None:
        super().__init__(
            code="idempotency_conflict",
            status_code=409,
            retryable=False,
            message="Same client_message_id reused with different content",
        )


class TurnPendingError(ChatTurnError):
    def __init__(self) -> None:
        super().__init__(
            code="turn_pending",
            status_code=409,
            retryable=True,
            message="An earlier turn in this conversation is still pending",
        )


class RetryableTurnError(Exception):
    """Raised by an executor for transient failures that allow same-key retry."""

    def __init__(
        self, code: str = "execution_retryable_error", message: str = "Retryable error"
    ) -> None:
        super().__init__(message)
        self.code = code


class TerminalTurnError(Exception):
    """Raised by an executor for non-retryable terminal failures."""

    def __init__(
        self, code: str = "execution_terminal_error", message: str = "Terminal error"
    ) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class TurnExecutionInput:
    """Sanitized input passed to a TurnExecutor outside any DB transaction."""

    principal: Principal
    conversation_id: str
    thread_id: str
    client_message_id: str
    user_message_id: str
    masked_content: str
    trace_id: str
    lease: ThreadLease
    is_recovery_retry: bool = False


@dataclass(frozen=True, slots=True)
class TurnExecutionOutput:
    """Validated safe answer returned by a TurnExecutor."""

    content: str
    risk_level: RiskLevel = "high"
    tool_summary: dict[str, Any] | list[Any] | None = None
    citations: list[dict[str, Any]] | None = None
    result_code: str = "ok"


class TurnExecutor(Protocol):
    """Pluggable turn execution strategy (mockable in PR-05, LangGraph in PR-07/08)."""

    async def execute(self, turn_input: TurnExecutionInput) -> TurnExecutionOutput: ...


@dataclass(frozen=True, slots=True)
class TurnResult:
    """Outcome of executing or replaying a customer chat turn."""

    conversation_id: str
    thread_id: str
    client_message_id: str
    user_message_id: str
    assistant_message_id: str | None
    content: str | None
    risk_level: str | None
    tool_summary: dict[str, Any] | list[Any] | None
    citations: list[dict[str, Any]] | None
    trace_id: str
    status: str  # completed | failed
    result_code: str
    replayed: bool


class ChatTurnService:
    """Enforces owner check, thread lease, idempotent turns, and fenced short commits."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        lease_manager: ThreadLeaseManager,
        *,
        hmac_secret: str,
    ) -> None:
        self._session_factory = session_factory
        self._lease_manager = lease_manager
        self._hmac_secret = hmac_secret

    async def _resolve_owned_conversation(
        self,
        principal: Principal,
        conversation_id: str,
    ) -> tuple[str, str]:
        if principal.role != "customer":
            raise PermissionError("Only customer principals may send chat turns")
        async with self._session_factory() as session:
            result = await session.execute(
                select(Conversation.conversation_id, Conversation.thread_id).where(
                    Conversation.conversation_id == conversation_id,
                    Conversation.user_id == principal.user_id,
                )
            )
            row = result.first()
        if row is None:
            raise ConversationNotFoundError()
        return str(row[0]), str(row[1])

    async def _load_turn_messages(
        self,
        session: AsyncSession,
        *,
        conversation_id: str,
        client_message_id: str,
    ) -> tuple[Message | None, Message | None]:
        result = await session.execute(
            select(Message).where(
                Message.conversation_id == conversation_id,
                Message.client_message_id == client_message_id,
                Message.role.in_(("user", "assistant")),
            )
        )
        user_msg: Message | None = None
        assistant_msg: Message | None = None
        for msg in result.scalars().all():
            if msg.role == "user":
                user_msg = msg
            elif msg.role == "assistant":
                assistant_msg = msg
        return user_msg, assistant_msg

    async def _repair_or_reject_other_pending_turns(
        self,
        session: AsyncSession,
        lease: ThreadLease,
        *,
        conversation_id: str,
        current_client_message_id: str,
    ) -> None:
        """Repair earlier incomplete turns if their assistant reply exists; else raise 409."""
        result = await session.execute(
            select(Message).where(
                Message.conversation_id == conversation_id,
                Message.role == "user",
                Message.turn_status.in_(("running", "retryable")),
                Message.client_message_id != current_client_message_id,
            )
        )
        pending_users = list(result.scalars().all())
        if not pending_users:
            return

        for pending_user in pending_users:
            if pending_user.client_message_id is None:
                raise TurnPendingError()
            assistant = (
                await session.execute(
                    select(Message).where(
                        Message.conversation_id == conversation_id,
                        Message.client_message_id == pending_user.client_message_id,
                        Message.role == "assistant",
                    )
                )
            ).scalar_one_or_none()
            if assistant is None:
                raise TurnPendingError()

            await assert_lease_held_in_tx(session, lease)
            pending_user.turn_status = "completed"
            pending_user.result_code = assistant.result_code or "repaired_completed"

    async def _prepare_turn(
        self,
        *,
        principal: Principal,
        conversation_id: str,
        thread_id: str,
        client_message_id: str,
        raw_content: str,
        request_digest: str,
        trace_id: str,
        lease: ThreadLease,
    ) -> tuple[TurnResult | None, TurnExecutionInput | None]:
        """Inspect turn state and either return a replay/terminal result or persist running user."""
        masked_content = mask_text(raw_content)

        async with self._session_factory() as session:
            user_msg, assistant_msg = await self._load_turn_messages(
                session,
                conversation_id=conversation_id,
                client_message_id=client_message_id,
            )

            if user_msg is not None:
                if user_msg.request_digest is None or not hmac.compare_digest(
                    user_msg.request_digest, request_digest
                ):
                    raise IdempotencyConflictError()

                if user_msg.turn_status == "completed" and assistant_msg is not None:
                    return (
                        TurnResult(
                            conversation_id=conversation_id,
                            thread_id=thread_id,
                            client_message_id=client_message_id,
                            user_message_id=user_msg.message_id,
                            assistant_message_id=assistant_msg.message_id,
                            content=assistant_msg.content,
                            risk_level=assistant_msg.risk_level,
                            tool_summary=assistant_msg.tool_summary,
                            citations=assistant_msg.citations,
                            trace_id=trace_id,
                            status="completed",
                            result_code=assistant_msg.result_code or "ok",
                            replayed=True,
                        ),
                        None,
                    )

                if user_msg.turn_status == "failed":
                    return (
                        TurnResult(
                            conversation_id=conversation_id,
                            thread_id=thread_id,
                            client_message_id=client_message_id,
                            user_message_id=user_msg.message_id,
                            assistant_message_id=None,
                            content=None,
                            risk_level=None,
                            tool_summary=None,
                            citations=None,
                            trace_id=trace_id,
                            status="failed",
                            result_code=user_msg.result_code or "execution_terminal_error",
                            replayed=True,
                        ),
                        None,
                    )

                # Incomplete turn (running / retryable)
                if assistant_msg is not None:
                    await assert_lease_held_in_tx(session, lease)
                    user_msg.turn_status = "completed"
                    user_msg.result_code = assistant_msg.result_code or "ok"
                    await session.commit()
                    return (
                        TurnResult(
                            conversation_id=conversation_id,
                            thread_id=thread_id,
                            client_message_id=client_message_id,
                            user_message_id=user_msg.message_id,
                            assistant_message_id=assistant_msg.message_id,
                            content=assistant_msg.content,
                            risk_level=assistant_msg.risk_level,
                            tool_summary=assistant_msg.tool_summary,
                            citations=assistant_msg.citations,
                            trace_id=trace_id,
                            status="completed",
                            result_code=assistant_msg.result_code or "ok",
                            replayed=True,
                        ),
                        None,
                    )

                # No committed assistant answer yet: re-run without duplicating user row
                await assert_lease_held_in_tx(session, lease)
                user_msg.turn_status = "running"
                user_msg.trace_id = trace_id
                await session.commit()
                return (
                    None,
                    TurnExecutionInput(
                        principal=principal,
                        conversation_id=conversation_id,
                        thread_id=thread_id,
                        client_message_id=client_message_id,
                        user_message_id=user_msg.message_id,
                        masked_content=user_msg.content,
                        trace_id=trace_id,
                        lease=lease,
                        is_recovery_retry=True,
                    ),
                )

            # Brand-new turn: check & repair any earlier pending turn first
            await self._repair_or_reject_other_pending_turns(
                session,
                lease,
                conversation_id=conversation_id,
                current_client_message_id=client_message_id,
            )

            await assert_lease_held_in_tx(session, lease)
            new_user = Message(
                message_id=f"msg_{uuid.uuid4().hex[:24]}",
                conversation_id=conversation_id,
                role="user",
                content=masked_content,
                risk_level=None,
                tool_summary=None,
                citations=None,
                trace_id=trace_id,
                idempotency_key=derive_turn_idempotency_key(
                    conversation_id=conversation_id,
                    client_message_id=client_message_id,
                    role="user",
                ),
                client_message_id=client_message_id,
                request_digest=request_digest,
                turn_status="running",
                result_code=None,
            )
            session.add(new_user)
            await session.execute(
                update(Conversation)
                .where(Conversation.conversation_id == conversation_id)
                .values(updated_at=func.clock_timestamp())
            )
            await session.commit()

            return (
                None,
                TurnExecutionInput(
                    principal=principal,
                    conversation_id=conversation_id,
                    thread_id=thread_id,
                    client_message_id=client_message_id,
                    user_message_id=new_user.message_id,
                    masked_content=masked_content,
                    trace_id=trace_id,
                    lease=lease,
                    is_recovery_retry=False,
                ),
            )

    async def _commit_completed_turn(
        self,
        *,
        turn_input: TurnExecutionInput,
        output: TurnExecutionOutput,
        lease: ThreadLease,
    ) -> TurnResult:
        """Atomically persist masked assistant message, mark user completed, and write audit."""
        masked_content = mask_text(output.content)
        masked_tool_summary = (
            mask_value(output.tool_summary) if output.tool_summary is not None else None
        )
        masked_citations = mask_value(output.citations) if output.citations is not None else None

        async with self._session_factory() as session:
            await assert_lease_held_in_tx(session, lease)

            assistant_msg = Message(
                message_id=f"msg_{uuid.uuid4().hex[:24]}",
                conversation_id=turn_input.conversation_id,
                role="assistant",
                content=masked_content,
                risk_level=output.risk_level,
                tool_summary=masked_tool_summary,
                citations=masked_citations,
                trace_id=turn_input.trace_id,
                idempotency_key=derive_turn_idempotency_key(
                    conversation_id=turn_input.conversation_id,
                    client_message_id=turn_input.client_message_id,
                    role="assistant",
                ),
                client_message_id=turn_input.client_message_id,
                request_digest=None,
                turn_status=None,
                result_code=output.result_code,
            )
            session.add(assistant_msg)

            await session.execute(
                update(Message)
                .where(Message.message_id == turn_input.user_message_id)
                .values(turn_status="completed", result_code=output.result_code)
            )
            await session.execute(
                update(Conversation)
                .where(Conversation.conversation_id == turn_input.conversation_id)
                .values(updated_at=func.clock_timestamp())
            )
            await append_fenced_audit_log(
                session,
                lease,
                actor_type="agent",
                actor_id="chat-turn-service",
                action="chat_turn_completed",
                resource_type="conversation",
                resource_id=turn_input.conversation_id,
                trace_id=turn_input.trace_id,
                detail={
                    "client_message_id": turn_input.client_message_id,
                    "result_code": output.result_code,
                    "risk_level": output.risk_level,
                },
            )
            await session.commit()

        return TurnResult(
            conversation_id=turn_input.conversation_id,
            thread_id=turn_input.thread_id,
            client_message_id=turn_input.client_message_id,
            user_message_id=turn_input.user_message_id,
            assistant_message_id=assistant_msg.message_id,
            content=masked_content,
            risk_level=output.risk_level,
            tool_summary=masked_tool_summary,
            citations=masked_citations,
            trace_id=turn_input.trace_id,
            status="completed",
            result_code=output.result_code,
            replayed=False,
        )

    async def _mark_turn_outcome(
        self,
        *,
        turn_input: TurnExecutionInput,
        lease: ThreadLease,
        turn_status: str,
        result_code: str,
    ) -> None:
        async with self._session_factory() as session:
            await assert_lease_held_in_tx(session, lease)
            await session.execute(
                update(Message)
                .where(Message.message_id == turn_input.user_message_id)
                .values(turn_status=turn_status, result_code=result_code)
            )
            await session.commit()

    async def execute_turn(
        self,
        *,
        principal: Principal,
        conversation_id: str,
        client_message_id: str,
        raw_content: str,
        trace_id: str,
        executor: TurnExecutor,
        lease_owner: str | None = None,
    ) -> TurnResult:
        """Execute or replay a customer chat turn under exclusive thread lease protection."""
        if not raw_content or not raw_content.strip():
            raise ChatTurnError(
                code="empty_content",
                status_code=422,
                retryable=False,
                message="Message content must not be blank",
            )

        conv_id, thread_id = await self._resolve_owned_conversation(principal, conversation_id)
        request_digest = compute_request_digest(raw_content, self._hmac_secret)

        lease = await self._lease_manager.acquire(
            thread_id,
            owner=lease_owner,
            operation_type="chat",
        )
        if lease is None:
            raise ThreadBusyError(thread_id)

        try:
            async with LeaseHeartbeatGuard(self._lease_manager, lease) as guard:
                early_result, turn_input = await self._prepare_turn(
                    principal=principal,
                    conversation_id=conv_id,
                    thread_id=thread_id,
                    client_message_id=client_message_id,
                    raw_content=raw_content,
                    request_digest=request_digest,
                    trace_id=trace_id,
                    lease=guard.lease,
                )
                if early_result is not None:
                    return early_result
                assert turn_input is not None

                # Execute outside any DB transaction, cancelling immediately on lease loss
                exec_task = asyncio.create_task(executor.execute(turn_input))
                guard.watch_task(exec_task)
                try:
                    output = await exec_task
                except asyncio.CancelledError:
                    if guard.is_lost:
                        raise LeaseLostError(thread_id, "cancelled_on_lease_loss") from None
                    raise
                except RetryableTurnError as exc:
                    await self._mark_turn_outcome(
                        turn_input=turn_input,
                        lease=guard.lease,
                        turn_status="retryable",
                        result_code=exc.code,
                    )
                    raise
                except TerminalTurnError as exc:
                    await self._mark_turn_outcome(
                        turn_input=turn_input,
                        lease=guard.lease,
                        turn_status="failed",
                        result_code=exc.code,
                    )
                    return TurnResult(
                        conversation_id=conv_id,
                        thread_id=thread_id,
                        client_message_id=client_message_id,
                        user_message_id=turn_input.user_message_id,
                        assistant_message_id=None,
                        content=None,
                        risk_level=None,
                        tool_summary=None,
                        citations=None,
                        trace_id=trace_id,
                        status="failed",
                        result_code=exc.code,
                        replayed=False,
                    )

                if guard.is_lost:
                    raise LeaseLostError(thread_id, "lost_before_commit")

                return await self._commit_completed_turn(
                    turn_input=turn_input,
                    output=output,
                    lease=guard.lease,
                )
        finally:
            await self._lease_manager.release(lease)
