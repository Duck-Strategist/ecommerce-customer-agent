"""Customer conversation creation and message history REST endpoints (SPEC §7.1)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from ecommerce_customer_agent.auth.dependencies import require_customer
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.repositories.conversations import ConversationRepository
from ecommerce_customer_agent.db.session import DatabaseManager
from ecommerce_customer_agent.observability.context import generate_trace_id, get_trace_id
from ecommerce_customer_agent.services.conversation_service import (
    ConversationDTO,
    ConversationHistoryDTO,
    ConversationService,
)

router = APIRouter(prefix="/api/v1/conversations", tags=["conversations"])


async def _get_conversation_service(request: Request) -> AsyncIterator[ConversationService]:
    db_manager: DatabaseManager = request.app.state.db
    settings: Settings = request.app.state.settings
    async with db_manager.session_factory() as session:
        yield ConversationService(
            ConversationRepository(session),
            hmac_secret=settings.hmac_signing_secret.get_secret_value(),
        )


@router.post(
    "",
    response_model=ConversationDTO,
    status_code=status.HTTP_201_CREATED,
)
async def create_conversation(
    principal: Annotated[Principal, Depends(require_customer)],
    conversation_service: Annotated[ConversationService, Depends(_get_conversation_service)],
) -> ConversationDTO:
    """Create a new independent conversation with server-generated IDs."""
    return await conversation_service.create_conversation(principal)


@router.get("/{conversation_id}/messages", response_model=ConversationHistoryDTO)
async def get_conversation_messages(
    conversation_id: str,
    principal: Annotated[Principal, Depends(require_customer)],
    conversation_service: Annotated[ConversationService, Depends(_get_conversation_service)],
) -> ConversationHistoryDTO:
    """Read business message history and conversation status for the owner.

    Returns an identical 404 for both unauthorized and non-existent conversations.
    """
    history = await conversation_service.get_history(principal, conversation_id)
    if history is None:
        trace_id = get_trace_id() or generate_trace_id()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "conversation_not_found",
                "trace_id": trace_id,
                "retryable": False,
            },
        )
    return history
