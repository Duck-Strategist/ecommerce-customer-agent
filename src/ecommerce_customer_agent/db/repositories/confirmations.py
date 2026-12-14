"""Owner-scoped repository for ``user_confirmations`` (SPEC §5.1, §5.3)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from ecommerce_customer_agent.db.models.audit_log import AuditLog
from ecommerce_customer_agent.db.models.confirmation import UserConfirmation


class UserConfirmationRepository:
    """PostgreSQL persistence for customer two-step confirmations.

    Every read and update binds ``user_id`` (and ``conversation_id`` where
    applicable) so callers can never access or mutate another customer's
    confirmations. Uses PostgreSQL ``clock_timestamp()`` for authoritative
    expiration timestamps.
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def compute_db_window(self, *, ttl_seconds: int) -> tuple[datetime, datetime]:
        """Compute ``(now, expires_at)`` using PostgreSQL ``clock_timestamp()``."""
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        result = await self._session.execute(
            text(
                """
                SELECT
                    clock_timestamp() AS now_ts,
                    clock_timestamp() + (:ttl_seconds * INTERVAL '1 second') AS expires_ts
                """
            ),
            {"ttl_seconds": ttl_seconds},
        )
        row = result.one()
        now_ts: datetime = row[0]
        expires_ts: datetime = row[1]
        return now_ts.astimezone(UTC), expires_ts.astimezone(UTC)

    async def get_by_source_turn(
        self,
        *,
        conversation_id: str,
        source_client_message_id: str,
        for_update: bool = False,
    ) -> UserConfirmation | None:
        """Fetch confirmation created by ``(conversation_id, source_client_message_id)``."""
        stmt = select(UserConfirmation).where(
            UserConfirmation.conversation_id == conversation_id,
            UserConfirmation.source_client_message_id == source_client_message_id,
        )
        if for_update:
            stmt = stmt.with_for_update()
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_consumed_turn(
        self,
        *,
        user_id: str,
        conversation_id: str,
        consumed_client_message_id: str,
        action_type: str | None = None,
        for_update: bool = False,
    ) -> UserConfirmation | None:
        """Fetch confirmation consumed by ``consumed_client_message_id`` for this user."""
        stmt = select(UserConfirmation).where(
            UserConfirmation.user_id == user_id,
            UserConfirmation.conversation_id == conversation_id,
            UserConfirmation.consumed_client_message_id == consumed_client_message_id,
        )
        if action_type is not None:
            stmt = stmt.where(UserConfirmation.action_type == action_type)
        stmt = stmt.order_by(UserConfirmation.created_at.desc()).limit(1)
        if for_update:
            stmt = stmt.with_for_update()
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_id_for_user(
        self,
        *,
        user_id: str,
        conversation_id: str,
        confirmation_id: str,
        for_update: bool = False,
    ) -> UserConfirmation | None:
        """Fetch a confirmation if and only if it belongs to ``user_id`` and ``conversation_id``."""
        stmt = select(UserConfirmation).where(
            UserConfirmation.confirmation_id == confirmation_id,
            UserConfirmation.conversation_id == conversation_id,
            UserConfirmation.user_id == user_id,
        )
        if for_update:
            stmt = stmt.with_for_update()
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_action_id_for_user(
        self,
        *,
        user_id: str,
        action_id: str,
        for_update: bool = False,
    ) -> UserConfirmation | None:
        """Fetch a confirmation by ``action_id`` scoped strictly to ``user_id``."""
        stmt = select(UserConfirmation).where(
            UserConfirmation.action_id == action_id,
            UserConfirmation.user_id == user_id,
        )
        if for_update:
            stmt = stmt.with_for_update()
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_pending_for_conversation(
        self,
        *,
        user_id: str,
        conversation_id: str,
        action_type: str | None = None,
        for_update: bool = False,
    ) -> list[UserConfirmation]:
        """Return pending confirmations for ``(user_id, conversation_id)`` ordered by creation."""
        stmt = select(UserConfirmation).where(
            UserConfirmation.user_id == user_id,
            UserConfirmation.conversation_id == conversation_id,
            UserConfirmation.status == "pending",
        )
        if action_type is not None:
            stmt = stmt.where(UserConfirmation.action_type == action_type)
        stmt = stmt.order_by(
            UserConfirmation.created_at.asc(),
            UserConfirmation.confirmation_id.asc(),
        )
        if for_update:
            stmt = stmt.with_for_update()
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def invalidate_pending_for_order(
        self,
        *,
        user_id: str,
        conversation_id: str,
        order_id: str,
        action_type: str = "address_change",
    ) -> list[str]:
        """Mark existing pending confirmations for ``order_id`` in this conversation invalidated."""
        pending = await self.list_pending_for_conversation(
            user_id=user_id,
            conversation_id=conversation_id,
            action_type=action_type,
            for_update=True,
        )
        invalidated_ids: list[str] = []
        for row in pending:
            if row.action_payload.get("order_id") == order_id:
                row.status = "invalidated"
                invalidated_ids.append(row.confirmation_id)
        if invalidated_ids:
            await self._session.flush()
        return invalidated_ids

    async def invalidate_pending_for_order_item(
        self,
        *,
        user_id: str,
        conversation_id: str,
        order_item_id: str,
        action_type: str = "after_sales_submit",
    ) -> list[str]:
        """Mark existing pending confirmations for ``order_item_id`` invalidated."""
        pending = await self.list_pending_for_conversation(
            user_id=user_id,
            conversation_id=conversation_id,
            action_type=action_type,
            for_update=True,
        )
        invalidated_ids: list[str] = []
        for row in pending:
            if row.action_payload.get("order_item_id") == order_item_id:
                row.status = "invalidated"
                invalidated_ids.append(row.confirmation_id)
        if invalidated_ids:
            await self._session.flush()
        return invalidated_ids

    async def create_pending(
        self,
        *,
        confirmation_id: str,
        conversation_id: str,
        user_id: str,
        action_id: str,
        action_type: str,
        source_client_message_id: str,
        action_payload: dict[str, Any],
        payload_hash: str,
        expires_at: datetime,
        created_at: datetime,
    ) -> UserConfirmation:
        """Insert a new pending ``UserConfirmation`` row inside the active transaction."""
        row = UserConfirmation(
            confirmation_id=confirmation_id,
            conversation_id=conversation_id,
            user_id=user_id,
            action_id=action_id,
            action_type=action_type,
            source_client_message_id=source_client_message_id,
            consumed_client_message_id=None,
            action_payload=action_payload,
            payload_hash=payload_hash,
            status="pending",
            expires_at=expires_at,
            confirmed_at=None,
            created_at=created_at,
        )
        self._session.add(row)
        await self._session.flush()
        await self._session.refresh(row)
        return row

    async def get_by_action_id_for_conversation(
        self,
        *,
        user_id: str,
        conversation_id: str,
        action_id: str,
        for_update: bool = False,
    ) -> UserConfirmation | None:
        """Fetch a confirmation scoped strictly to ``(user_id, conversation_id, action_id)``."""
        stmt = select(UserConfirmation).where(
            UserConfirmation.action_id == action_id,
            UserConfirmation.conversation_id == conversation_id,
            UserConfirmation.user_id == user_id,
        )
        if for_update:
            stmt = stmt.with_for_update()
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def is_expired_now(
        self,
        *,
        confirmation_id: str,
        user_id: str,
        conversation_id: str,
    ) -> bool:
        """Check whether ``expires_at <= clock_timestamp()`` using PostgreSQL's clock."""
        result = await self._session.execute(
            text(
                """
                SELECT (expires_at <= clock_timestamp()) AS is_expired
                FROM user_confirmations
                WHERE confirmation_id = :confirmation_id
                  AND user_id = :user_id
                  AND conversation_id = :conversation_id
                """
            ),
            {
                "confirmation_id": confirmation_id,
                "user_id": user_id,
                "conversation_id": conversation_id,
            },
        )
        row = result.first()
        if row is None:
            return True
        return bool(row[0])

    async def claim_pending_confirmation(
        self,
        *,
        confirmation_id: str,
        user_id: str,
        conversation_id: str,
        action_id: str,
        consumed_client_message_id: str,
    ) -> datetime | None:
        """Atomically claim a pending, unexpired confirmation (SPEC §5.3).

        Returns ``confirmed_at`` (UTC) iff ``rowcount == 1``, else ``None``.
        """
        result = await self._session.execute(
            text(
                """
                UPDATE user_confirmations
                SET status = 'confirmed',
                    consumed_client_message_id = :consumed_client_message_id,
                    confirmed_at = clock_timestamp()
                WHERE confirmation_id = :confirmation_id
                  AND user_id = :user_id
                  AND conversation_id = :conversation_id
                  AND action_id = :action_id
                  AND status = 'pending'
                  AND expires_at > clock_timestamp()
                RETURNING confirmed_at
                """
            ),
            {
                "confirmation_id": confirmation_id,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "action_id": action_id,
                "consumed_client_message_id": consumed_client_message_id,
            },
        )
        rows = list(result.fetchall())
        if len(rows) != 1:
            return None
        confirmed_at: datetime = rows[0][0]
        return confirmed_at.astimezone(UTC)

    async def transition_pending_status(
        self,
        *,
        confirmation_id: str,
        user_id: str,
        conversation_id: str,
        new_status: Literal["expired", "invalidated", "declined"],
        consumed_client_message_id: str | None = None,
    ) -> bool:
        """Conditionally transition a ``pending`` confirmation to a non-confirmed terminal state."""
        result = await self._session.execute(
            text(
                """
                UPDATE user_confirmations
                SET status = :new_status,
                    consumed_client_message_id = COALESCE(
                        :consumed_client_message_id,
                        consumed_client_message_id
                    )
                WHERE confirmation_id = :confirmation_id
                  AND user_id = :user_id
                  AND conversation_id = :conversation_id
                  AND status = 'pending'
                """
            ),
            {
                "new_status": new_status,
                "consumed_client_message_id": consumed_client_message_id,
                "confirmation_id": confirmation_id,
                "user_id": user_id,
                "conversation_id": conversation_id,
            },
        )
        rowcount = int(getattr(result, "rowcount", 0) or 0)
        return rowcount == 1

    async def find_executed_address_change_audit(
        self,
        *,
        user_id: str,
        order_id: str,
        confirmation_id: str,
        action_id: str,
        consumed_client_message_id: str,
    ) -> AuditLog | None:
        """Locate the committed ``address_change_executed`` audit row for business replay."""
        stmt = (
            select(AuditLog)
            .where(
                AuditLog.actor_id == user_id,
                AuditLog.action == "address_change_executed",
                AuditLog.resource_type == "order",
                AuditLog.resource_id == order_id,
                AuditLog.detail["confirmation_id"].astext == confirmation_id,
                AuditLog.detail["action_id"].astext == action_id,
                AuditLog.detail["consumed_client_message_id"].astext == consumed_client_message_id,
            )
            .order_by(AuditLog.created_at.desc())
            .limit(1)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()
