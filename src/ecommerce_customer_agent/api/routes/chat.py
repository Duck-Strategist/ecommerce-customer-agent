"""Authenticated SSE chat endpoint delegating turn state & fencing to ChatTurnService."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.dependencies import require_customer
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.repositories.orders import OrderRepository
from ecommerce_customer_agent.db.repositories.products import (
    CustomerContextRepository,
    ProductRepository,
)
from ecommerce_customer_agent.db.session import DatabaseManager
from ecommerce_customer_agent.graph.checkpointer import (
    THREAD_LEASE_CONFIG_KEY,
    FencedAsyncPostgresSaver,
)
from ecommerce_customer_agent.graph.llm import AgentLLMClient, OpenAICompatibleLLMClient
from ecommerce_customer_agent.graph.order_agent import (
    ADDRESS_EXEC_SERVICE_CONFIG_KEY,
    ADDRESS_INTAKE_CONFIG_KEY,
    ADDRESS_PREP_SERVICE_CONFIG_KEY,
    AS_OF_CONFIG_KEY,
    CATALOG_SERVICE_CONFIG_KEY,
    CONTEXT_SNAPSHOT_SERVICE_CONFIG_KEY,
    KNOWLEDGE_RETRIEVER_CONFIG_KEY,
    LAST_CONFIRMATION_SUMMARY_ID_CONFIG_KEY,
    LLM_CLIENT_CONFIG_KEY,
    ORDER_SERVICE_CONFIG_KEY,
    PRINCIPAL_CONFIG_KEY,
    TRACE_ID_CONFIG_KEY,
    build_order_lookup_graph,
)
from ecommerce_customer_agent.guardrails.output_guardrail import sanitize_public_citations
from ecommerce_customer_agent.observability.context import generate_trace_id, get_trace_id
from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.observability.masking import mask_text, mask_value
from ecommerce_customer_agent.rag.retriever import HybridKnowledgeRetriever
from ecommerce_customer_agent.services.address_change import (
    AddressChangeExecutionService,
    AddressChangePreparationService,
    LocalAddressIntakeService,
)
from ecommerce_customer_agent.services.catalog_service import CatalogService
from ecommerce_customer_agent.services.chat_turn_service import (
    ChatTurnError,
    ChatTurnService,
    TurnExecutionOutput,
)
from ecommerce_customer_agent.services.context_snapshot import ContextSnapshotService
from ecommerce_customer_agent.services.order_service import OrderService
from ecommerce_customer_agent.services.thread_lease import (
    LeaseHeartbeatGuard,
    LeaseLostError,
    ThreadLease,
    ThreadLeaseManager,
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
    checkpoint_pool: AsyncConnectionPool[Any],
    thread_id: str,
) -> bool:
    """Check whether the latest checkpoint for ``thread_id`` has an active interrupt."""
    saver = FencedAsyncPostgresSaver(checkpoint_pool)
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
    shared: OpenAICompatibleLLMClient | None = getattr(
        request.app.state, "_shared_llm_client", None
    )
    if shared is None:
        shared = OpenAICompatibleLLMClient(settings)
        request.app.state._shared_llm_client = shared
    return shared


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
    settings: Settings = request.app.state.settings
    return OrderService(
        OrderRepository(session),
        cipher,
        shipment_tracking_enabled=settings.shipment_tracking_enabled,
    )


def _resolve_lease_manager(request: Request, db_manager: DatabaseManager) -> ThreadLeaseManager:
    existing: ThreadLeaseManager | None = getattr(request.app.state, "lease_manager", None)
    if existing is not None:
        return existing
    return ThreadLeaseManager(db_manager.session_factory)


def _resolve_catalog_service(request: Request, session: Any) -> CatalogService:
    factory: Callable[[Any], CatalogService] | None = getattr(
        request.app.state, "catalog_service_factory", None
    )
    if factory is not None:
        return factory(session)
    return CatalogService(ProductRepository(session))


def _resolve_context_snapshot_service(request: Request, session: Any) -> ContextSnapshotService:
    factory: Callable[[Any], ContextSnapshotService] | None = getattr(
        request.app.state, "context_snapshot_service_factory", None
    )
    if factory is not None:
        return factory(session)
    return ContextSnapshotService(CustomerContextRepository(session))


def _resolve_knowledge_retriever(
    request: Request,
    settings: Settings,
) -> HybridKnowledgeRetriever | None:
    factory: Callable[[], HybridKnowledgeRetriever | None] | None = getattr(
        request.app.state, "knowledge_retriever_factory", None
    )
    if factory is not None:
        return factory()
    rag = getattr(request.app.state, "rag", None)
    if rag is None:
        return None
    return HybridKnowledgeRetriever(
        collection_manager=rag.collection_manager,
        embedding_provider=rag.embedding_provider,
        rerank_provider=rag.rerank_provider,
        rerank_score_threshold=settings.rag_rerank_score_threshold,
    )


def _resolve_as_of(request: Request) -> int:
    provider: Callable[[], int] | None = getattr(request.app.state, "as_of_provider", None)
    if provider is not None:
        return int(provider())
    return int(time.time())


def _resolve_address_prep_service(
    request: Request,
    db_manager: DatabaseManager,
    settings: Settings,
) -> AddressChangePreparationService:
    factory: Callable[[DatabaseManager, Settings], AddressChangePreparationService] | None = (
        getattr(request.app.state, "address_prep_service_factory", None)
    )
    if factory is not None:
        return factory(db_manager, settings)
    return AddressChangePreparationService.from_settings(db_manager.session_factory, settings)


def _resolve_address_exec_service(
    request: Request,
    db_manager: DatabaseManager,
    settings: Settings,
) -> AddressChangeExecutionService:
    factory: Callable[[DatabaseManager, Settings], AddressChangeExecutionService] | None = getattr(
        request.app.state, "address_exec_service_factory", None
    )
    if factory is not None:
        return factory(db_manager, settings)
    return AddressChangeExecutionService.from_settings(db_manager.session_factory, settings)


@router.post("/stream")
async def chat_stream(
    body: ChatStreamRequest,
    request: Request,
    principal: Annotated[Principal, Depends(require_customer)],
) -> StreamingResponse:
    """Execute or replay an authenticated customer order-lookup turn over SSE."""
    settings: Settings = request.app.state.settings
    db_manager: DatabaseManager = request.app.state.db
    checkpoint_pool: AsyncConnectionPool[Any] = request.app.state.checkpoint_pool
    lease_manager = _resolve_lease_manager(request, db_manager)
    turn_service = ChatTurnService(
        db_manager.session_factory,
        lease_manager,
        hmac_secret=settings.hmac_signing_secret.get_secret_value(),
    )
    trace_id = get_trace_id() or generate_trace_id()
    req_start = time.perf_counter()

    # 1. Pre-stream owner check (BEFORE acquiring any lease — M1-03)
    try:
        conversation = await turn_service.resolve_owned_conversation(
            principal,
            body.conversation_id,
        )
    except ChatTurnError as exc:
        raise _json_error(
            exc.status_code,
            code=exc.code,
            trace_id=trace_id,
            retryable=exc.retryable,
        ) from exc

    conv_id = conversation.conversation_id
    thread_id = conversation.thread_id

    # 2. Acquire exclusive cross-process thread lease
    lease = await lease_manager.acquire(thread_id, operation_type="chat")
    if lease is None:
        raise _json_error(
            status.HTTP_409_CONFLICT,
            code="thread_busy",
            trace_id=trace_id,
            retryable=True,
        )

    # 3. Local request-scoped address intake BEFORE persisting user message (SPEC §5.3, §8.1)
    # Raw content stays strictly in-request for address parsing & HMAC request_digest only.
    intake_service = LocalAddressIntakeService.from_settings(settings)
    address_intake = intake_service.parse_user_message(body.content)
    address_prep_service = _resolve_address_prep_service(request, db_manager, settings)
    address_exec_service = _resolve_address_exec_service(request, db_manager, settings)

    # 4. Inspect turn state, replay/conflict/pending/suspended checks via ChatTurnService
    # Any pre-stream error MUST release the acquired lease.
    try:
        early_result, turn_input = await turn_service.prepare_turn(
            principal=principal,
            conversation=conversation,
            client_message_id=body.client_message_id,
            raw_content=body.content,
            safe_content=address_intake.safe_outbound_text,
            trace_id=trace_id,
            lease=lease,
            has_pending_interrupt=lambda tid: _has_pending_graph_interrupt(checkpoint_pool, tid),
            address_exec_service=address_exec_service,
            has_recoverable_restricted_input=(address_intake.normalized_address is not None),
        )
    except ChatTurnError as exc:
        await lease_manager.release(lease)
        raise _json_error(
            exc.status_code,
            code=exc.code,
            trace_id=trace_id,
            retryable=exc.retryable,
        ) from exc
    except Exception:
        await lease_manager.release(lease)
        raise

    # 4. Pre-stream terminal failure replay returns JSON error after releasing lease
    if early_result is not None and early_result.status == "failed":
        await lease_manager.release(lease)
        raise _json_error(
            status.HTTP_409_CONFLICT,
            code=early_result.result_code,
            trace_id=trace_id,
            retryable=False,
        )

    # 5. Build SSE generator (lease ownership transfers to stream generator)
    async def event_stream() -> AsyncIterator[str]:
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
            if early_result is not None:
                if not await lease_manager.verify_held(lease):
                    return
                assert early_result.assistant_message_id is not None
                assert early_result.content is not None
                ttft_ms = round((time.perf_counter() - req_start) * 1000, 2)
                yield format_sse_event(
                    "safe_response",
                    {
                        "message_id": early_result.assistant_message_id,
                        "content": early_result.content,
                        "risk_level": early_result.risk_level or "high",
                        "guardrailed": early_result.guardrailed,
                    },
                )
                replay_citations = sanitize_public_citations(early_result.citations)
                if replay_citations:
                    if not await lease_manager.verify_held(lease):
                        return
                    yield format_sse_event("citation", {"citations": replay_citations})
                await _release_once(lease)
                yield format_sse_event(
                    "done",
                    {
                        "trace_id": trace_id,
                        "conversation_id": conv_id,
                        "message_id": early_result.assistant_message_id,
                        "status": "completed",
                        "timings": {
                            "ttfs_ms": ttfs_ms,
                            "ttft_ms": ttft_ms,
                            "total_ms": round((time.perf_counter() - req_start) * 1000, 2),
                        },
                    },
                )
                return

            # Normal path: run guarded LangGraph workflow under heartbeat guard
            assert turn_input is not None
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
                knowledge_retriever = _resolve_knowledge_retriever(request, settings)
                turn_as_of = _resolve_as_of(request)
                last_confirmation_summary_id = (
                    await turn_service.get_last_assistant_confirmation_summary_id(
                        conversation_id=conv_id,
                        exclude_client_message_id=body.client_message_id,
                    )
                )

                async def _run_graph() -> dict[str, Any]:
                    saver = FencedAsyncPostgresSaver(checkpoint_pool)
                    graph = build_order_lookup_graph(checkpointer=saver)
                    async with db_manager.session_factory() as domain_session:
                        order_svc = _resolve_order_service(request, domain_session, cipher)
                        catalog_svc = _resolve_catalog_service(request, domain_session)
                        snapshot_svc = _resolve_context_snapshot_service(request, domain_session)
                        config: RunnableConfig = {
                            "configurable": {
                                "thread_id": thread_id,
                                THREAD_LEASE_CONFIG_KEY: guard.lease,
                                PRINCIPAL_CONFIG_KEY: principal,
                                ORDER_SERVICE_CONFIG_KEY: order_svc,
                                CATALOG_SERVICE_CONFIG_KEY: catalog_svc,
                                CONTEXT_SNAPSHOT_SERVICE_CONFIG_KEY: snapshot_svc,
                                KNOWLEDGE_RETRIEVER_CONFIG_KEY: knowledge_retriever,
                                AS_OF_CONFIG_KEY: turn_as_of,
                                LLM_CLIENT_CONFIG_KEY: llm_client,
                                ADDRESS_INTAKE_CONFIG_KEY: address_intake,
                                ADDRESS_PREP_SERVICE_CONFIG_KEY: address_prep_service,
                                ADDRESS_EXEC_SERVICE_CONFIG_KEY: address_exec_service,
                                LAST_CONFIRMATION_SUMMARY_ID_CONFIG_KEY: (
                                    last_confirmation_summary_id
                                ),
                                TRACE_ID_CONFIG_KEY: trace_id,
                            }
                        }
                        result_state: dict[str, Any] = await graph.ainvoke(
                            {
                                "messages": [
                                    HumanMessage(
                                        id=f"u:{body.client_message_id}",
                                        content=turn_input.masked_content,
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

                # Optional test hook for M1-04 / M1-06 controlled pause before commit
                before_commit_hook = getattr(request.app.state, "before_commit_hook", None)
                if before_commit_hook is not None:
                    await before_commit_hook(conv_id, thread_id, guard.lease)

                if guard.is_lost:
                    return

                safe_content = mask_text(str(final_state.get("final_response", "")))
                outcome = str(final_state.get("outcome", "ok"))
                was_guardrailed = bool(final_state.get("guardrailed", False))
                tool_results = final_state.get("tool_results", [])
                public_citations = sanitize_public_citations(final_state.get("citations"))

                committed = await turn_service.commit_completed_turn(
                    turn_input=turn_input,
                    output=TurnExecutionOutput(
                        content=safe_content,
                        risk_level="high",
                        tool_summary=tool_results,
                        citations=public_citations or None,
                        result_code=outcome,
                        guardrailed=was_guardrailed,
                    ),
                    lease=guard.lease,
                    audit_actor_id="order-chat-sse",
                    audit_action="chat_stream_completed",
                )
                assert committed.assistant_message_id is not None
                assert committed.content is not None

                # Optional test hook for M1-05 (disconnect after commit) / M1-06 (takeover)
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
                        "message_id": committed.assistant_message_id,
                        "content": committed.content,
                        "risk_level": "high",
                        "guardrailed": committed.guardrailed,
                    },
                )

                # Emit optional `citation` event ONLY when persisted public citations are non-empty
                committed_citations = sanitize_public_citations(committed.citations)
                if committed_citations:
                    if guard.is_lost or not await lease_manager.verify_held(guard.lease):
                        logger.warning(
                            "sse_aborted_before_citation_lease_lost",
                            conversation_id=conv_id,
                            thread_id=thread_id,
                            trace_id=trace_id,
                        )
                        return
                    yield format_sse_event("citation", {"citations": committed_citations})

                # Release lease BEFORE emitting `done` (SPEC §7.1)
                await _release_once(guard.lease)
                yield format_sse_event(
                    "done",
                    {
                        "trace_id": trace_id,
                        "conversation_id": conv_id,
                        "message_id": committed.assistant_message_id,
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
            if still_held and turn_input is not None:
                try:
                    await turn_service.mark_turn_outcome(
                        user_message_id=turn_input.user_message_id,
                        lease=lease,
                        turn_status="retryable",
                        result_code="stream_error",
                        only_if_running=True,
                    )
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


__all__ = ["ChatStreamRequest", "format_sse_event", "router"]
