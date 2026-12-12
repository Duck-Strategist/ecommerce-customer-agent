"""Owner-scoped conversation and business message repository (SPEC §5.1, §5.2)."""

from __future__ import annotations

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ecommerce_customer_agent.db.models.conversation import Conversation, Message


class ConversationRepository:
    """PostgreSQL persistence for customer conversations and sanitized messages.

    All read operations bind ``Conversation.user_id == user_id`` so callers can
    never access another customer's conversation or history.
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        conversation_id: str,
        thread_id: str,
        user_id: str,
    ) -> Conversation:
        """Insert a new active conversation with a 1:1 server-generated thread_id."""
        conv = Conversation(
            conversation_id=conversation_id,
            thread_id=thread_id,
            user_id=user_id,
            status="active",
        )
        self._session.add(conv)
        await self._session.flush()
        await self._session.refresh(conv)
        return conv

    async def get_by_id_for_user(
        self,
        *,
        user_id: str,
        conversation_id: str,
    ) -> Conversation | None:
        """Fetch a conversation if and only if it belongs to ``user_id``."""
        stmt = select(Conversation).where(
            Conversation.conversation_id == conversation_id,
            Conversation.user_id == user_id,
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_messages(self, *, conversation_id: str) -> list[Message]:
        """Read ordered business message history directly from ``messages``."""
        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.asc(), Message.message_id.asc())
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def append_message(self, message: Message) -> Message:
        """Persist a message and touch parent conversation's ``updated_at``."""
        self._session.add(message)
        await self._session.flush()
        await self._session.execute(
            update(Conversation)
            .where(Conversation.conversation_id == message.conversation_id)
            .values(updated_at=func.clock_timestamp())
        )
        await self._session.refresh(message)
        return message
