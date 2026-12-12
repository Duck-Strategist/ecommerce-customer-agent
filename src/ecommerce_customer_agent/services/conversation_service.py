"""Conversation lifecycle and sanitized message persistence service (SPEC §5.1, §5.2, §7.1)."""

from __future__ import annotations

import hashlib
import hmac
import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.db.models.conversation import Conversation, Message
from ecommerce_customer_agent.db.repositories.conversations import ConversationRepository
from ecommerce_customer_agent.observability.masking import mask_text, mask_value

TurnStatus = Literal["running", "completed", "retryable", "failed"]
RiskLevel = Literal["low", "high"]


def derive_turn_idempotency_key(
    *,
    conversation_id: str,
    client_message_id: str,
    role: Literal["user", "assistant"],
) -> str:
    """Derive a stable per-role idempotency key for a customer turn."""
    return f"turn:{conversation_id}:{client_message_id}:{role}"


def compute_request_digest(raw_content: str, hmac_secret: str) -> str:
    """Compute HMAC-SHA256 digest over raw UTF-8 bytes of user input (SPEC §7.1)."""
    return hmac.new(
        hmac_secret.encode("utf-8"),
        raw_content.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


class ConversationDTO(BaseModel):
    """Public representation of a customer conversation."""

    conversation_id: str
    thread_id: str
    status: str
    created_at: datetime
    updated_at: datetime


class MessageDTO(BaseModel):
    """Public sanitized business message representation."""

    message_id: str
    conversation_id: str
    role: str
    content: str
    risk_level: str | None = None
    tool_summary: dict[str, Any] | list[Any] | None = None
    citations: list[dict[str, Any]] | None = None
    trace_id: str
    client_message_id: str | None = None
    turn_status: str | None = None
    result_code: str | None = None
    created_at: datetime


class ConversationHistoryDTO(BaseModel):
    """Conversation status paired with ordered sanitized business messages."""

    conversation_id: str
    thread_id: str
    status: str
    messages: list[MessageDTO] = Field(default_factory=list)


class ConversationService:
    """Manages customer conversations and sanitized message persistence."""

    def __init__(
        self,
        repository: ConversationRepository,
        *,
        hmac_secret: str,
    ) -> None:
        self._repository = repository
        self._hmac_secret = hmac_secret

    @staticmethod
    def _map_conversation(conv: Conversation) -> ConversationDTO:
        return ConversationDTO(
            conversation_id=conv.conversation_id,
            thread_id=conv.thread_id,
            status=conv.status,
            created_at=conv.created_at,
            updated_at=conv.updated_at,
        )

    @staticmethod
    def _map_message(msg: Message) -> MessageDTO:
        return MessageDTO(
            message_id=msg.message_id,
            conversation_id=msg.conversation_id,
            role=msg.role,
            content=msg.content,
            risk_level=msg.risk_level,
            tool_summary=msg.tool_summary,
            citations=msg.citations,
            trace_id=msg.trace_id,
            client_message_id=msg.client_message_id,
            turn_status=msg.turn_status,
            result_code=msg.result_code,
            created_at=msg.created_at,
        )

    async def create_conversation(self, principal: Principal) -> ConversationDTO:
        """Create a new conversation with server-generated conversation_id and thread_id."""
        if principal.role != "customer":
            raise PermissionError("Only customer principals may create conversations")

        conversation_id = f"conv_{uuid.uuid4().hex[:24]}"
        thread_id = f"thr_{uuid.uuid4().hex[:24]}"
        conv = await self._repository.create(
            conversation_id=conversation_id,
            thread_id=thread_id,
            user_id=principal.user_id,
        )
        await self._repository._session.commit()
        return self._map_conversation(conv)

    async def get_history(
        self,
        principal: Principal,
        conversation_id: str,
    ) -> ConversationHistoryDTO | None:
        """Return ordered business messages and status for an owned conversation."""
        if principal.role != "customer":
            raise PermissionError("Only customer principals may read conversation history")

        normalized_id = conversation_id.strip()
        if not normalized_id:
            return None

        conv = await self._repository.get_by_id_for_user(
            user_id=principal.user_id,
            conversation_id=normalized_id,
        )
        if conv is None:
            return None

        messages = await self._repository.list_messages(conversation_id=conv.conversation_id)
        return ConversationHistoryDTO(
            conversation_id=conv.conversation_id,
            thread_id=conv.thread_id,
            status=conv.status,
            messages=[self._map_message(m) for m in messages],
        )

    async def persist_user_message(
        self,
        *,
        conversation_id: str,
        client_message_id: str,
        raw_content: str,
        trace_id: str,
        turn_status: TurnStatus = "running",
        result_code: str | None = None,
        commit: bool = True,
    ) -> MessageDTO:
        """Persist a masked user message with HMAC request_digest and turn idempotency key."""
        digest = compute_request_digest(raw_content, self._hmac_secret)
        masked_content = mask_text(raw_content)
        idempotency_key = derive_turn_idempotency_key(
            conversation_id=conversation_id,
            client_message_id=client_message_id,
            role="user",
        )
        msg = Message(
            message_id=f"msg_{uuid.uuid4().hex[:24]}",
            conversation_id=conversation_id,
            role="user",
            content=masked_content,
            risk_level=None,
            tool_summary=None,
            citations=None,
            trace_id=trace_id,
            idempotency_key=idempotency_key,
            client_message_id=client_message_id,
            request_digest=digest,
            turn_status=turn_status,
            result_code=result_code,
        )
        saved = await self._repository.append_message(msg)
        if commit:
            await self._repository._session.commit()
        return self._map_message(saved)

    async def persist_assistant_message(
        self,
        *,
        conversation_id: str,
        client_message_id: str,
        content: str,
        trace_id: str,
        risk_level: RiskLevel = "high",
        tool_summary: dict[str, Any] | list[Any] | None = None,
        citations: list[dict[str, Any]] | None = None,
        result_code: str | None = None,
        commit: bool = True,
    ) -> MessageDTO:
        """Persist a masked assistant message paired with the same ``client_message_id``."""
        masked_content = mask_text(content)
        masked_tool_summary = mask_value(tool_summary) if tool_summary is not None else None
        masked_citations = mask_value(citations) if citations is not None else None
        idempotency_key = derive_turn_idempotency_key(
            conversation_id=conversation_id,
            client_message_id=client_message_id,
            role="assistant",
        )
        msg = Message(
            message_id=f"msg_{uuid.uuid4().hex[:24]}",
            conversation_id=conversation_id,
            role="assistant",
            content=masked_content,
            risk_level=risk_level,
            tool_summary=masked_tool_summary,
            citations=masked_citations,
            trace_id=trace_id,
            idempotency_key=idempotency_key,
            client_message_id=client_message_id,
            request_digest=None,
            turn_status=None,
            result_code=result_code,
        )
        saved = await self._repository.append_message(msg)
        if commit:
            await self._repository._session.commit()
        return self._map_message(saved)
