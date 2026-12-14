"""Owner-scoped repository for after-sales tickets, risk assessments, and approvals.

Supports Tx-1 atomic submission (SPEC §5.2, §5.3, §6.1) and simulated settlement.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal, cast

from sqlalchemy import CursorResult, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from ecommerce_customer_agent.db.models.after_sales import (
    ACTIVE_AFTER_SALES_STATUSES,
    AfterSalesTicket,
    RiskAssessment,
)
from ecommerce_customer_agent.db.models.approval import ApprovalRequest
from ecommerce_customer_agent.db.models.conversation import Conversation
from ecommerce_customer_agent.db.models.order import Order, OrderItem
from ecommerce_customer_agent.db.models.user import User


class AfterSalesRepository:
    """PostgreSQL persistence and row-locking helpers for after-sales workflows."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_db_now(self) -> datetime:
        """Read authoritative current UTC time from PostgreSQL ``clock_timestamp()``."""
        now_ts: datetime = (
            await self._session.execute(text("SELECT clock_timestamp()"))
        ).scalar_one()
        return now_ts.astimezone(UTC)

    async def lock_conversation_for_user(
        self,
        *,
        user_id: str,
        conversation_id: str,
    ) -> Conversation | None:
        """Lock and return ``Conversation`` owned by ``user_id``."""
        stmt = (
            select(Conversation)
            .where(
                Conversation.conversation_id == conversation_id,
                Conversation.user_id == user_id,
            )
            .with_for_update()
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def lock_user(self, *, user_id: str) -> User | None:
        """Acquire ``FOR UPDATE`` lock on ``users`` row to serialize cross-order R4 counts."""
        stmt = select(User).where(User.user_id == user_id).with_for_update()
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def lock_order_for_user(
        self,
        *,
        user_id: str,
        order_id: str,
    ) -> Order | None:
        """Lock and return ``Order`` owned by ``user_id``."""
        stmt = (
            select(Order)
            .where(Order.order_id == order_id, Order.user_id == user_id)
            .with_for_update()
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def lock_order_item(
        self,
        *,
        order_id: str,
        order_item_id: str,
    ) -> OrderItem | None:
        """Lock and return ``OrderItem`` under ``order_id``."""
        stmt = (
            select(OrderItem)
            .where(
                OrderItem.order_item_id == order_item_id,
                OrderItem.order_id == order_id,
            )
            .with_for_update()
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def list_tickets_for_item(
        self,
        *,
        user_id: str,
        order_item_id: str,
    ) -> list[AfterSalesTicket]:
        """Return all persisted tickets on ``order_item_id`` owned by ``user_id``."""
        stmt = (
            select(AfterSalesTicket)
            .where(
                AfterSalesTicket.order_item_id == order_item_id,
                AfterSalesTicket.user_id == user_id,
            )
            .order_by(AfterSalesTicket.created_at.asc(), AfterSalesTicket.ticket_id.asc())
        )
        return list((await self._session.execute(stmt)).scalars().all())

    async def get_active_ticket_for_item(
        self,
        *,
        user_id: str,
        order_item_id: str,
    ) -> AfterSalesTicket | None:
        """Return the active ticket (if any) occupying ``order_item_id``."""
        stmt = select(AfterSalesTicket).where(
            AfterSalesTicket.order_item_id == order_item_id,
            AfterSalesTicket.user_id == user_id,
            AfterSalesTicket.status.in_(ACTIVE_AFTER_SALES_STATUSES),
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def get_ticket_by_action_id(
        self,
        *,
        user_id: str,
        action_id: str,
    ) -> AfterSalesTicket | None:
        """Fetch ticket by ``(user_id, action_id)``."""
        stmt = select(AfterSalesTicket).where(
            AfterSalesTicket.user_id == user_id,
            AfterSalesTicket.action_id == action_id,
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def get_assessment_by_action_id(
        self,
        *,
        user_id: str,
        action_id: str,
    ) -> RiskAssessment | None:
        """Fetch authoritative risk assessment by ``(user_id, action_id)``."""
        stmt = select(RiskAssessment).where(
            RiskAssessment.user_id == user_id,
            RiskAssessment.action_id == action_id,
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def get_approval_by_action_id(self, *, action_id: str) -> ApprovalRequest | None:
        """Fetch approval request by unique ``action_id``."""
        stmt = select(ApprovalRequest).where(ApprovalRequest.action_id == action_id)
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def count_prior_refund_requests_720h(
        self,
        *,
        user_id: str,
        now_utc: datetime,
        exclude_action_id: str,
    ) -> int:
        """Count distinct prior refund/return_refund actions in ``(now_utc - 720h, now_utc]``.

        SPEC §6.1:
        - Must be executed as a fresh statement AFTER locking the customer's ``users`` row.
        - Left-open, right-closed ``(t - 720 hours, t]`` window.
        - Includes ALL persisted ticket statuses (including rejected/cancelled/failed).
        - Excludes non-refund types (exchange, warranty) and excludes ``exclude_action_id``.
        """
        result = await self._session.execute(
            text(
                """
                SELECT COUNT(DISTINCT action_id)
                FROM after_sales_tickets
                WHERE user_id = :user_id
                  AND ticket_type IN ('refund', 'return_refund')
                  AND action_id <> :exclude_action_id
                  AND created_at > (:now_utc - INTERVAL '720 hours')
                  AND created_at <= :now_utc
                """
            ),
            {
                "user_id": user_id,
                "now_utc": now_utc.astimezone(UTC),
                "exclude_action_id": exclude_action_id,
            },
        )
        return int(result.scalar_one())

    async def get_ticket_by_id(
        self,
        *,
        ticket_id: str,
        for_update: bool = False,
    ) -> AfterSalesTicket | None:
        """Fetch ticket by primary key (used by simulated settlement service)."""
        stmt = select(AfterSalesTicket).where(AfterSalesTicket.ticket_id == ticket_id)
        if for_update:
            stmt = stmt.with_for_update()
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def conditional_settle_processing_ticket(
        self,
        *,
        ticket_id: str,
        target_status: Literal["completed", "failed"],
        outcome_reason: str,
    ) -> int:
        """Conditionally transition a ``processing`` ticket to ``completed`` or ``failed``."""
        result = await self._session.execute(
            text(
                """
                UPDATE after_sales_tickets
                SET status = :target_status,
                    outcome_reason = :outcome_reason,
                    updated_at = clock_timestamp()
                WHERE ticket_id = :ticket_id
                  AND status = 'processing'
                """
            ),
            {
                "ticket_id": ticket_id,
                "target_status": target_status,
                "outcome_reason": outcome_reason,
            },
        )
        return int(cast(CursorResult[Any], result).rowcount or 0)
