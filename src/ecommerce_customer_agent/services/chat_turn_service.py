"""Idempotent, lease-fenced chat turn orchestration service (SPEC §5.2, §6.2, §7.1)."""

from __future__ import annotations

import asyncio
import hmac
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.db.models.conversation import Conversation, Message
from ecommerce_customer_agent.db.repositories.after_sales import AfterSalesRepository
from ecommerce_customer_agent.db.repositories.confirmations import UserConfirmationRepository
from ecommerce_customer_agent.guardrails.output_guardrail import sanitize_public_citations
from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.observability.masking import (
    REDACTED_ADDRESS,
    mask_text,
    mask_value,
)
from ecommerce_customer_agent.prompts import load_prompts
from ecommerce_customer_agent.services.address_change import (
    ADDRESS_PLACEHOLDER,
    AddressChangeExecutionService,
    build_confirmation_summary_marker,
    extract_confirmation_summary_id,
)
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

InterruptChecker = Callable[[str], Awaitable[bool]]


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
class OwnedConversation:
    """Owner-verified conversation coordinates."""

    conversation_id: str
    thread_id: str
    status: str
    active_pending_approval_id: str | None = None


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
    guardrailed: bool = False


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
    guardrailed: bool = False


def _encode_tool_summary(
    tool_summary: dict[str, Any] | list[Any] | None,
    *,
    guardrailed: bool,
) -> dict[str, Any] | list[Any] | None:
    """Persist masked tool summary while preserving the ``guardrailed`` flag for replay."""
    masked = mask_value(tool_summary) if tool_summary is not None else None
    if isinstance(masked, dict):
        return {**masked, "guardrailed": guardrailed}
    if isinstance(masked, list):
        return {"tools": masked, "guardrailed": guardrailed}
    if guardrailed:
        return {"guardrailed": True}
    return None


def _extract_guardrailed(tool_summary: dict[str, Any] | list[Any] | None) -> bool:
    """Extract persisted ``guardrailed`` flag from stored ``tool_summary`` JSONB."""
    if isinstance(tool_summary, dict):
        return bool(tool_summary.get("guardrailed", False))
    return False


class ChatTurnService:
    """Single source of truth for owner check, lease fencing, and idempotent chat turns."""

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

    async def resolve_owned_conversation(
        self,
        principal: Principal,
        conversation_id: str,
    ) -> OwnedConversation:
        """Verify ownership BEFORE acquiring any lease (SPEC §7.1 & M1-03)."""
        if principal.role != "customer":
            raise PermissionError("Only customer principals may send chat turns")
        async with self._session_factory() as session:
            result = await session.execute(
                select(
                    Conversation.conversation_id,
                    Conversation.thread_id,
                    Conversation.status,
                    Conversation.active_pending_approval_id,
                ).where(
                    Conversation.conversation_id == conversation_id,
                    Conversation.user_id == principal.user_id,
                )
            )
            row = result.first()
        if row is None:
            raise ConversationNotFoundError()
        return OwnedConversation(
            conversation_id=str(row[0]),
            thread_id=str(row[1]),
            status=str(row[2]),
            active_pending_approval_id=str(row[3]) if row[3] is not None else None,
        )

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

    @staticmethod
    def _build_replay_result(
        *,
        conversation_id: str,
        thread_id: str,
        client_message_id: str,
        user_msg: Message,
        assistant_msg: Message,
        trace_id: str,
        replayed: bool = True,
    ) -> TurnResult:
        public_citations = sanitize_public_citations(assistant_msg.citations)
        return TurnResult(
            conversation_id=conversation_id,
            thread_id=thread_id,
            client_message_id=client_message_id,
            user_message_id=user_msg.message_id,
            assistant_message_id=assistant_msg.message_id,
            content=assistant_msg.content,
            risk_level=assistant_msg.risk_level,
            tool_summary=assistant_msg.tool_summary,
            citations=public_citations or None,
            trace_id=trace_id,
            status="completed",
            result_code=assistant_msg.result_code or "ok",
            replayed=replayed,
            guardrailed=_extract_guardrailed(assistant_msg.tool_summary),
        )

    async def get_last_assistant_confirmation_summary_id(
        self,
        *,
        conversation_id: str,
        exclude_client_message_id: str | None = None,
    ) -> str | None:
        """Return confirmation_id iff the previous assistant turn displayed its summary."""
        async with self._session_factory() as session:
            stmt = select(Message).where(
                Message.conversation_id == conversation_id,
                Message.role == "assistant",
            )
            if exclude_client_message_id is not None:
                stmt = stmt.where(Message.client_message_id != exclude_client_message_id)
            stmt = stmt.order_by(Message.created_at.desc(), Message.message_id.desc()).limit(1)
            last_assistant = (await session.execute(stmt)).scalar_one_or_none()
        if last_assistant is None:
            return None
        return extract_confirmation_summary_id(last_assistant.tool_summary)

    async def prepare_turn(
        self,
        *,
        principal: Principal,
        conversation: OwnedConversation,
        client_message_id: str,
        raw_content: str,
        trace_id: str,
        lease: ThreadLease,
        has_pending_interrupt: InterruptChecker | None = None,
        safe_content: str | None = None,
        address_exec_service: AddressChangeExecutionService | None = None,
        has_recoverable_restricted_input: bool = True,
    ) -> tuple[TurnResult | None, TurnExecutionInput | None]:
        """Inspect turn state and return either a replay/wait result or a fenced execution input.

        Any external/checkpoint interrupt probe runs strictly OUTSIDE SQLAlchemy transactions.
        ``raw_content`` is used ONLY for HMAC-SHA256 ``request_digest``; ``safe_content`` (when
        provided by local address intake) is what gets persisted and sent into LangGraph.
        """
        conversation_id = conversation.conversation_id
        thread_id = conversation.thread_id
        request_digest = compute_request_digest(raw_content, self._hmac_secret)
        masked_content = mask_text(safe_content if safe_content is not None else raw_content)

        # Phase A: Inspect existing turn rows in a short transaction
        recovery_action: tuple[str, Any] | None = None
        existing_user_message_id: str | None = None
        existing_user_content: str = ""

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
                        self._build_replay_result(
                            conversation_id=conversation_id,
                            thread_id=thread_id,
                            client_message_id=client_message_id,
                            user_msg=user_msg,
                            assistant_msg=assistant_msg,
                            trace_id=trace_id,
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
                        self._build_replay_result(
                            conversation_id=conversation_id,
                            thread_id=thread_id,
                            client_message_id=client_message_id,
                            user_msg=user_msg,
                            assistant_msg=assistant_msg,
                            trace_id=trace_id,
                        ),
                        None,
                    )

                existing_user_message_id = user_msg.message_id
                existing_user_content = user_msg.content

                # Extended unfinished-turn recovery for M2 address_change & M3 after_sales
                confirm_repo = UserConfirmationRepository(session)
                if address_exec_service is not None:
                    consumed_row = await confirm_repo.get_by_consumed_turn(
                        user_id=principal.user_id,
                        conversation_id=conversation_id,
                        consumed_client_message_id=client_message_id,
                        action_type="address_change",
                    )
                    if consumed_row is not None and consumed_row.status == "confirmed":
                        recovery_action = ("committed_execution", consumed_row.action_id)
                    elif consumed_row is not None and consumed_row.status == "declined":
                        recovery_action = (
                            "committed_decline",
                            {
                                "confirmation_id": consumed_row.confirmation_id,
                                "action_id": consumed_row.action_id,
                                "order_id": str(consumed_row.action_payload.get("order_id") or ""),
                            },
                        )
                    else:
                        prepared_row = await confirm_repo.get_by_source_turn(
                            conversation_id=conversation_id,
                            source_client_message_id=client_message_id,
                        )
                        if (
                            prepared_row is not None
                            and prepared_row.user_id == principal.user_id
                            and prepared_row.action_type == "address_change"
                        ):
                            recovery_action = (
                                "committed_preparation",
                                {
                                    "confirmation_id": prepared_row.confirmation_id,
                                    "action_id": prepared_row.action_id,
                                    "order_id": str(
                                        prepared_row.action_payload.get("order_id") or ""
                                    ),
                                    "original_address_masked": str(
                                        prepared_row.action_payload.get("original_address_masked")
                                        or REDACTED_ADDRESS
                                    ),
                                    "new_address_masked": str(
                                        prepared_row.action_payload.get("new_address_masked")
                                        or REDACTED_ADDRESS
                                    ),
                                    "expires_at": prepared_row.expires_at.isoformat(),
                                    "status": prepared_row.status,
                                },
                            )

                # M3 PR-06: After-sales submission recovery (and reserved cancel dispatch for PR-07)
                if recovery_action is None and hasattr(session, "execute"):
                    as_consumed = await confirm_repo.get_by_consumed_turn(
                        user_id=principal.user_id,
                        conversation_id=conversation_id,
                        consumed_client_message_id=client_message_id,
                        action_type="after_sales_submit",
                    )
                    if as_consumed is not None and as_consumed.status == "confirmed":
                        as_repo = AfterSalesRepository(session)
                        tkt = await as_repo.get_ticket_by_action_id(
                            user_id=principal.user_id,
                            action_id=as_consumed.action_id,
                        )
                        asm = await as_repo.get_assessment_by_action_id(
                            user_id=principal.user_id,
                            action_id=as_consumed.action_id,
                        )
                        apr = await as_repo.get_approval_by_action_id(
                            action_id=as_consumed.action_id
                        )
                        if tkt is not None or asm is not None:
                            recovery_action = (
                                "committed_after_sales_submit",
                                {
                                    "action_id": as_consumed.action_id,
                                    "ticket_id": tkt.ticket_id if tkt else None,
                                    "ticket_status": tkt.status if tkt else None,
                                    "decision": asm.decision if asm else None,
                                    "approval_id": apr.approval_id if apr else None,
                                },
                            )
                    else:
                        as_prepared = await confirm_repo.get_by_source_turn(
                            conversation_id=conversation_id,
                            source_client_message_id=client_message_id,
                        )
                        if (
                            as_prepared is not None
                            and as_prepared.user_id == principal.user_id
                            and as_prepared.action_type == "after_sales_submit"
                        ):
                            recovery_action = (
                                "committed_after_sales_preparation",
                                {
                                    "confirmation_id": as_prepared.confirmation_id,
                                    "action_id": as_prepared.action_id,
                                    "display_summary": str(
                                        as_prepared.action_payload.get("display_summary") or ""
                                    ),
                                },
                            )
                        elif (
                            as_prepared is not None
                            and as_prepared.user_id == principal.user_id
                            and as_prepared.action_type == "after_sales_cancel"
                        ):
                            # Reserved action-type dispatch for PR-07 cancellation recovery
                            recovery_action = (
                                "committed_after_sales_cancel_pending",
                                {"confirmation_id": as_prepared.confirmation_id},
                            )

                if recovery_action is None:
                    has_stripped_placeholder = (
                        ADDRESS_PLACEHOLDER in existing_user_content
                        or REDACTED_ADDRESS in existing_user_content
                    )
                    if has_stripped_placeholder and not has_recoverable_restricted_input:
                        recovery_action = ("unrecoverable_restricted_input", None)
                    else:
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

        # Complete unfinished-turn crash recovery outside Phase A's read session
        if recovery_action is not None and existing_user_message_id is not None:
            recovery_kind, recovery_payload = recovery_action
            recovery_turn_input = TurnExecutionInput(
                principal=principal,
                conversation_id=conversation_id,
                thread_id=thread_id,
                client_message_id=client_message_id,
                user_message_id=existing_user_message_id,
                masked_content=existing_user_content,
                trace_id=trace_id,
                lease=lease,
                is_recovery_retry=True,
            )

            if recovery_kind == "committed_execution" and address_exec_service is not None:
                recovered_dto = await address_exec_service.recover_committed_address_change(
                    principal=principal,
                    conversation_id=conversation_id,
                    action_id=str(recovery_payload),
                    consumed_client_message_id=client_message_id,
                )
                if recovered_dto is None:
                    raise ChatTurnError(
                        status_code=409,
                        code="turn_pending",
                        message="该轮改址确认已提交但暂无法自动重建结果，请稍后重试或发起新轮次。",
                        retryable=True,
                    )
                committed = await self.commit_completed_turn(
                    turn_input=recovery_turn_input,
                    output=TurnExecutionOutput(
                        content=recovered_dto.summary,
                        risk_level="high",
                        tool_summary=[recovered_dto.model_dump(mode="json")],
                        citations=None,
                        result_code="address_change_recovered",
                        guardrailed=False,
                    ),
                    lease=lease,
                    audit_actor_id="chat-turn-service",
                    audit_action="chat_turn_recovered_execution",
                )
                return (
                    TurnResult(
                        conversation_id=committed.conversation_id,
                        thread_id=committed.thread_id,
                        client_message_id=committed.client_message_id,
                        user_message_id=committed.user_message_id,
                        assistant_message_id=committed.assistant_message_id,
                        content=committed.content,
                        risk_level=committed.risk_level,
                        tool_summary=committed.tool_summary,
                        citations=committed.citations,
                        trace_id=trace_id,
                        status="completed",
                        result_code=committed.result_code,
                        replayed=True,
                        guardrailed=committed.guardrailed,
                    ),
                    None,
                )

            if recovery_kind == "committed_after_sales_submit" and isinstance(
                recovery_payload, dict
            ):
                tkt_id = recovery_payload.get("ticket_id")
                apr_id = recovery_payload.get("approval_id")
                dec = recovery_payload.get("decision")
                if dec == "require_review" and apr_id:
                    as_text = (
                        f"售后单 {tkt_id} 已提交人工审核（审批单 {apr_id}），请等待审核员处理。"
                    )
                    res_code = "awaiting_approval_wait"
                elif dec == "reject":
                    as_text = "该售后确认经确认后复核不符合受理条件，未创建售后单。"
                    res_code = "after_sales_rejected_recovered"
                else:
                    as_text = (
                        f"售后单 {tkt_id} 已自动受理并进入模拟处理队列"
                        "（注：模拟处理状态不代表真实资金已到账）。"
                    )
                    res_code = "after_sales_submit_recovered"
                committed = await self.commit_completed_turn(
                    turn_input=recovery_turn_input,
                    output=TurnExecutionOutput(
                        content=mask_text(as_text),
                        risk_level="high",
                        tool_summary=[{"kind": "after_sales_submit_recovered", **recovery_payload}],
                        citations=None,
                        result_code=res_code,
                        guardrailed=False,
                    ),
                    lease=lease,
                    audit_actor_id="chat-turn-service",
                    audit_action="chat_turn_recovered_after_sales_submit",
                )
                return (
                    TurnResult(
                        conversation_id=committed.conversation_id,
                        thread_id=committed.thread_id,
                        client_message_id=committed.client_message_id,
                        user_message_id=committed.user_message_id,
                        assistant_message_id=committed.assistant_message_id,
                        content=committed.content,
                        risk_level=committed.risk_level,
                        tool_summary=committed.tool_summary,
                        citations=committed.citations,
                        trace_id=trace_id,
                        status="completed",
                        result_code=committed.result_code,
                        replayed=True,
                        guardrailed=committed.guardrailed,
                    ),
                    None,
                )

            if recovery_kind == "committed_after_sales_preparation" and isinstance(
                recovery_payload, dict
            ):
                summary_text = str(
                    recovery_payload.get("display_summary")
                    or "已为您准备好售后确认摘要，请核对后明确回复“确认”或“取消”。"
                )
                committed = await self.commit_completed_turn(
                    turn_input=recovery_turn_input,
                    output=TurnExecutionOutput(
                        content=mask_text(summary_text),
                        risk_level="high",
                        tool_summary=[
                            {"kind": "after_sales_confirmation_summary", **recovery_payload}
                        ],
                        citations=None,
                        result_code="after_sales_preparation_recovered",
                        guardrailed=False,
                    ),
                    lease=lease,
                    audit_actor_id="chat-turn-service",
                    audit_action="chat_turn_recovered_after_sales_preparation",
                )
                return (
                    TurnResult(
                        conversation_id=committed.conversation_id,
                        thread_id=committed.thread_id,
                        client_message_id=committed.client_message_id,
                        user_message_id=committed.user_message_id,
                        assistant_message_id=committed.assistant_message_id,
                        content=committed.content,
                        risk_level=committed.risk_level,
                        tool_summary=committed.tool_summary,
                        citations=committed.citations,
                        trace_id=trace_id,
                        status="completed",
                        result_code=committed.result_code,
                        replayed=True,
                        guardrailed=committed.guardrailed,
                    ),
                    None,
                )

            if recovery_kind == "committed_decline" and isinstance(recovery_payload, dict):
                decl_order_id = str(recovery_payload.get("order_id") or "")
                decl_conf_id = str(recovery_payload.get("confirmation_id") or "")
                decline_text = mask_text(
                    f"已取消订单 {decl_order_id} 的收货地址修改确认"
                    f"（确认编号：{decl_conf_id}），订单原收货地址保持不变。"
                )
                committed = await self.commit_completed_turn(
                    turn_input=recovery_turn_input,
                    output=TurnExecutionOutput(
                        content=decline_text,
                        risk_level="high",
                        tool_summary=[{"kind": "address_change_declined", **recovery_payload}],
                        citations=None,
                        result_code="address_change_decline_recovered",
                        guardrailed=False,
                    ),
                    lease=lease,
                    audit_actor_id="chat-turn-service",
                    audit_action="chat_turn_recovered_decline",
                )
                return (
                    TurnResult(
                        conversation_id=committed.conversation_id,
                        thread_id=committed.thread_id,
                        client_message_id=committed.client_message_id,
                        user_message_id=committed.user_message_id,
                        assistant_message_id=committed.assistant_message_id,
                        content=committed.content,
                        risk_level=committed.risk_level,
                        tool_summary=committed.tool_summary,
                        citations=committed.citations,
                        trace_id=trace_id,
                        status="completed",
                        result_code=committed.result_code,
                        replayed=True,
                        guardrailed=committed.guardrailed,
                    ),
                    None,
                )

            if recovery_kind == "committed_preparation" and isinstance(recovery_payload, dict):
                prep_order_id = str(recovery_payload["order_id"])
                prep_conf_id = str(recovery_payload["confirmation_id"])
                prep_action_id = str(recovery_payload["action_id"])
                orig_masked = str(recovery_payload["original_address_masked"])
                new_masked = str(recovery_payload["new_address_masked"])
                prep_text = mask_text(
                    f"已为您准备好订单 {prep_order_id} 的收货地址修改确认"
                    f"（确认编号：{prep_conf_id}），"
                    f"原地址：{orig_masked}，"
                    f"拟修改为：{new_masked}。"
                    "请核对后明确回复“确认”或“取消”。"
                )
                marker = build_confirmation_summary_marker(
                    confirmation_id=prep_conf_id,
                    action_id=prep_action_id,
                    order_id=prep_order_id,
                    reprompted=False,
                )
                committed = await self.commit_completed_turn(
                    turn_input=recovery_turn_input,
                    output=TurnExecutionOutput(
                        content=prep_text,
                        risk_level="high",
                        tool_summary=[marker],
                        citations=None,
                        result_code="address_confirmation_recovered",
                        guardrailed=False,
                    ),
                    lease=lease,
                    audit_actor_id="chat-turn-service",
                    audit_action="chat_turn_recovered_preparation",
                )
                return (
                    TurnResult(
                        conversation_id=committed.conversation_id,
                        thread_id=committed.thread_id,
                        client_message_id=committed.client_message_id,
                        user_message_id=committed.user_message_id,
                        assistant_message_id=committed.assistant_message_id,
                        content=committed.content,
                        risk_level=committed.risk_level,
                        tool_summary=committed.tool_summary,
                        citations=committed.citations,
                        trace_id=trace_id,
                        status="completed",
                        result_code=committed.result_code,
                        replayed=True,
                        guardrailed=committed.guardrailed,
                    ),
                    None,
                )

            if recovery_kind == "unrecoverable_restricted_input":
                prompts = load_prompts()
                committed = await self.commit_completed_turn(
                    turn_input=recovery_turn_input,
                    output=TurnExecutionOutput(
                        content=prompts.safe_fallbacks["unrecoverable_restricted_input"],
                        risk_level="high",
                        tool_summary=[{"kind": "unrecoverable_restricted_input"}],
                        citations=None,
                        result_code="unrecoverable_restricted_input",
                        guardrailed=False,
                    ),
                    lease=lease,
                    audit_actor_id="chat-turn-service",
                    audit_action="chat_turn_unrecoverable_restricted_input",
                )
                return (committed, None)

        # Phase B (brand-new turn): Check business gate AND graph interrupt OUTSIDE DB transaction
        is_suspended = (
            conversation.status == "awaiting_approval"
            or conversation.active_pending_approval_id is not None
        )
        if not is_suspended and has_pending_interrupt is not None:
            is_suspended = await has_pending_interrupt(thread_id)

        # Phase C: Repair earlier pending turns & persist new user (and wait reply if suspended)
        async with self._session_factory() as session:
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
                turn_status="completed" if is_suspended else "running",
                result_code="awaiting_approval_wait" if is_suspended else None,
            )
            session.add(new_user)

            wait_msg: Message | None = None
            if is_suspended:
                prompts = load_prompts()
                wait_msg = Message(
                    message_id=f"msg_{uuid.uuid4().hex[:24]}",
                    conversation_id=conversation_id,
                    role="assistant",
                    content=prompts.safe_fallbacks["awaiting_approval_wait"],
                    risk_level="high",
                    tool_summary=None,
                    citations=None,
                    trace_id=trace_id,
                    idempotency_key=derive_turn_idempotency_key(
                        conversation_id=conversation_id,
                        client_message_id=client_message_id,
                        role="assistant",
                    ),
                    client_message_id=client_message_id,
                    request_digest=None,
                    turn_status=None,
                    result_code="awaiting_approval_wait",
                )
                session.add(wait_msg)

            await session.execute(
                update(Conversation)
                .where(Conversation.conversation_id == conversation_id)
                .values(updated_at=func.clock_timestamp())
            )
            await session.commit()

        if wait_msg is not None:
            return (
                self._build_replay_result(
                    conversation_id=conversation_id,
                    thread_id=thread_id,
                    client_message_id=client_message_id,
                    user_msg=new_user,
                    assistant_msg=wait_msg,
                    trace_id=trace_id,
                    replayed=False,
                ),
                None,
            )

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

    async def commit_completed_turn(
        self,
        *,
        turn_input: TurnExecutionInput,
        output: TurnExecutionOutput,
        lease: ThreadLease,
        audit_actor_id: str = "chat-turn-service",
        audit_action: str = "chat_turn_completed",
    ) -> TurnResult:
        """Atomically persist masked assistant message, mark user completed, and write audit."""
        masked_content = mask_text(output.content)
        encoded_tool_summary = _encode_tool_summary(
            output.tool_summary,
            guardrailed=output.guardrailed,
        )
        public_citations = sanitize_public_citations(output.citations)
        masked_citations: list[dict[str, Any]] | None = (
            list(public_citations) if public_citations else None
        )

        async with self._session_factory() as session:
            await assert_lease_held_in_tx(session, lease)

            assistant_msg = Message(
                message_id=f"msg_{uuid.uuid4().hex[:24]}",
                conversation_id=turn_input.conversation_id,
                role="assistant",
                content=masked_content,
                risk_level=output.risk_level,
                tool_summary=encoded_tool_summary,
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
                actor_id=audit_actor_id,
                action=audit_action,
                resource_type="conversation",
                resource_id=turn_input.conversation_id,
                trace_id=turn_input.trace_id,
                detail={
                    "client_message_id": turn_input.client_message_id,
                    "result_code": output.result_code,
                    "risk_level": output.risk_level,
                    "guardrailed": output.guardrailed,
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
            tool_summary=encoded_tool_summary,
            citations=masked_citations,
            trace_id=turn_input.trace_id,
            status="completed",
            result_code=output.result_code,
            replayed=False,
            guardrailed=output.guardrailed,
        )

    async def mark_turn_outcome(
        self,
        *,
        user_message_id: str,
        lease: ThreadLease,
        turn_status: str,
        result_code: str,
        only_if_running: bool = False,
    ) -> None:
        """Fenced short transaction to mark a failed or retryable turn status."""
        async with self._session_factory() as session:
            await assert_lease_held_in_tx(session, lease)
            stmt = update(Message).where(Message.message_id == user_message_id)
            if only_if_running:
                stmt = stmt.where(Message.turn_status == "running")
            await session.execute(stmt.values(turn_status=turn_status, result_code=result_code))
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
        has_pending_interrupt: InterruptChecker | None = None,
    ) -> TurnResult:
        """Execute or replay a customer chat turn under exclusive thread lease protection."""
        if not raw_content or not raw_content.strip():
            raise ChatTurnError(
                code="empty_content",
                status_code=422,
                retryable=False,
                message="Message content must not be blank",
            )

        conv = await self.resolve_owned_conversation(principal, conversation_id)

        lease = await self._lease_manager.acquire(
            conv.thread_id,
            owner=lease_owner,
            operation_type="chat",
        )
        if lease is None:
            raise ThreadBusyError(conv.thread_id)

        try:
            async with LeaseHeartbeatGuard(self._lease_manager, lease) as guard:
                early_result, turn_input = await self.prepare_turn(
                    principal=principal,
                    conversation=conv,
                    client_message_id=client_message_id,
                    raw_content=raw_content,
                    trace_id=trace_id,
                    lease=guard.lease,
                    has_pending_interrupt=has_pending_interrupt,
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
                        raise LeaseLostError(conv.thread_id, "cancelled_on_lease_loss") from None
                    raise
                except RetryableTurnError as exc:
                    await self.mark_turn_outcome(
                        user_message_id=turn_input.user_message_id,
                        lease=guard.lease,
                        turn_status="retryable",
                        result_code=exc.code,
                    )
                    raise
                except TerminalTurnError as exc:
                    await self.mark_turn_outcome(
                        user_message_id=turn_input.user_message_id,
                        lease=guard.lease,
                        turn_status="failed",
                        result_code=exc.code,
                    )
                    return TurnResult(
                        conversation_id=conv.conversation_id,
                        thread_id=conv.thread_id,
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
                    raise LeaseLostError(conv.thread_id, "lost_before_commit")

                return await self.commit_completed_turn(
                    turn_input=turn_input,
                    output=output,
                    lease=guard.lease,
                )
        finally:
            await self._lease_manager.release(lease)
