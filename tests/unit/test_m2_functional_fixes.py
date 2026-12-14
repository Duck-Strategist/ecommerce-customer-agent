"""Regression tests for M2 PR-11 Phase 1 functional audit fixes."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import HumanMessage

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.db.models.conversation import Message
from ecommerce_customer_agent.db.models.order import Product, ProductSku
from ecommerce_customer_agent.graph.llm import MockLLMClient
from ecommerce_customer_agent.graph.order_agent import (
    ADDRESS_EXEC_SERVICE_CONFIG_KEY,
    LAST_CONFIRMATION_SUMMARY_ID_CONFIG_KEY,
    LLM_CLIENT_CONFIG_KEY,
    ORDER_SERVICE_CONFIG_KEY,
    PRINCIPAL_CONFIG_KEY,
    THREAD_LEASE_CONFIG_KEY,
    TRACE_ID_CONFIG_KEY,
    build_order_lookup_graph,
)
from ecommerce_customer_agent.guardrails.output_guardrail import (
    validate_and_finalize_knowledge_response,
)
from ecommerce_customer_agent.rag.retriever import NO_EVIDENCE_MESSAGE
from ecommerce_customer_agent.services.address_change import (
    AddressChangeExecutionDTO,
    PendingAddressConfirmationSummary,
)
from ecommerce_customer_agent.services.catalog_service import CatalogService
from ecommerce_customer_agent.services.chat_turn_service import (
    ChatTurnError,
    ChatTurnService,
    OwnedConversation,
)
from ecommerce_customer_agent.services.conversation_service import compute_request_digest
from ecommerce_customer_agent.services.thread_lease import ThreadLease, ThreadLeaseManager


def _customer() -> Principal:
    return Principal(user_id="USER-A", role="customer", scope="demo-store")


def _lease(thread_id: str = "THREAD-FIX-1") -> ThreadLease:
    now = datetime.now(UTC)
    return ThreadLease(
        thread_id=thread_id,
        lease_owner="worker-fix",
        lease_token="lease-fix-token",
        lease_expires_at=now + timedelta(seconds=60),
        operation_type="chat",
    )


class _InMemoryProductRepo:
    def __init__(self, products: list[Product]) -> None:
        self._products = products

    async def list_all_products(self) -> list[Product]:
        return list(self._products)


def _sample_catalog_service() -> CatalogService:
    now = datetime.now(UTC)
    pro = Product(
        product_id="PROD-PHONE-X1",
        model_code="NOVA-X1-PRO",
        name="星辰 Nova X1 Pro 5G 手机",
        category="phone",
        specs={"chip": "Snapdragon 8 Gen 3", "battery_mah": 5500},
    )
    pro.skus = [
        ProductSku(
            sku_id="SKU-X1-256-BLK",
            product_id="PROD-PHONE-X1",
            variant_name="星耀黑 12GB+256GB",
            price=Decimal("4299.00"),
            stock_qty=18,
            updated_at=now,
        ),
        ProductSku(
            sku_id="SKU-X1-512-SLV",
            product_id="PROD-PHONE-X1",
            variant_name="冰川银 16GB+512GB",
            price=Decimal("4899.00"),
            stock_qty=10,
            updated_at=now,
        ),
    ]
    air = Product(
        product_id="PROD-PHONE-X2",
        model_code="NOVA-X1-AIR",
        name="星辰 Nova X1 Air 5G 轻薄手机",
        category="phone",
        specs={"chip": "Snapdragon 8s Gen 3", "battery_mah": 5000, "weight_g": 178},
    )
    air.skus = [
        ProductSku(
            sku_id="SKU-X1A-256-WHT",
            product_id="PROD-PHONE-X2",
            variant_name="冰川白 12GB+256GB",
            price=Decimal("3299.00"),
            stock_qty=25,
            updated_at=now,
        ),
        ProductSku(
            sku_id="SKU-X1A-512-GRN",
            product_id="PROD-PHONE-X2",
            variant_name="松林绿 16GB+512GB",
            price=Decimal("3799.00"),
            stock_qty=0,
            updated_at=now,
        ),
    ]
    return CatalogService(_InMemoryProductRepo([pro, air]))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("query_text", "model", "expected_sku"),
    [
        ("Nova X1 Pro 5G 256GB 有货吗？", "NOVA-X1-PRO", "SKU-X1-256-BLK"),
        ("星辰 nova x1 pro 5g 黑色 256G 多少钱？", "NOVA-X1-PRO", "SKU-X1-256-BLK"),
        ("Nova X1 Air 5G版 松林绿 512G 还有货吗？", "NOVA-X1-AIR", "SKU-X1A-512-GRN"),
    ],
)
async def test_resolve_stock_sku_ignores_5g_network_generation_and_case(
    query_text: str,
    model: str,
    expected_sku: str,
) -> None:
    """5G/4G network labels and lowercase product names must not block SKU resolution."""
    catalog = _sample_catalog_service()
    sku = await catalog.resolve_stock_sku(
        text=query_text,
        model=model,
        family=None,
        supplied_ids=set(),
    )
    assert sku == expected_sku


class _FakeExecService:
    def __init__(self, pending: list[PendingAddressConfirmationSummary]) -> None:
        self._pending = pending
        self.expired_ids: list[str] = []
        self.executed_ids: list[str] = []
        self.declined_ids: list[str | None] = []

    async def list_pending_confirmations(
        self,
        *,
        principal: Principal,
        conversation_id: str,
        action_type: str = "address_change",
    ) -> list[PendingAddressConfirmationSummary]:
        return list(self._pending)

    async def expire_pending_confirmation(
        self,
        *,
        principal: Principal,
        conversation_id: str,
        confirmation_id: str,
        lease: ThreadLease,
        trace_id: str,
    ) -> bool:
        self.expired_ids.append(confirmation_id)
        return True

    async def execute_address_change(
        self,
        *,
        principal: Principal,
        conversation_id: str,
        consumed_client_message_id: str,
        lease: ThreadLease,
        trace_id: str,
        confirmation_id: str,
        expected_new_address_digest: str | None = None,
    ) -> AddressChangeExecutionDTO:
        self.executed_ids.append(confirmation_id)
        return AddressChangeExecutionDTO(
            ok=True,
            error_code=None,
            summary="已成功修改订单 ORD-1002 的收货地址。",
            confirmation_id=confirmation_id,
            action_id="ACT-1002",
            action_type="address_change",
            order_id="ORD-1002",
            confirmation_status="confirmed",
            consumed_client_message_id=consumed_client_message_id,
            original_address_masked="广东省深圳市南山区***",
            new_address_masked="上海市浦东新区***",
        )

    async def decline_address_change_confirmation(
        self,
        *,
        principal: Principal,
        conversation_id: str,
        consumed_client_message_id: str,
        lease: ThreadLease,
        trace_id: str,
        confirmation_id: str | None = None,
    ) -> AddressChangeExecutionDTO:
        self.declined_ids.append(confirmation_id)
        return AddressChangeExecutionDTO(
            ok=True,
            error_code=None,
            summary=f"已取消确认 {confirmation_id}。",
            confirmation_id=confirmation_id,
            order_id="ORD-1002",
            confirmation_status="declined",
        )


async def test_topic_switch_expired_confirmation_transitions_to_expired_in_db() -> None:
    """After a topic switch, an expired pending confirmation must be persisted as expired."""
    now = datetime.now(UTC)
    expired_pending = PendingAddressConfirmationSummary(
        confirmation_id="CNF-EXP-1",
        action_id="ACT-EXP-1",
        order_id="ORD-1001",
        status="pending",
        original_address_masked="广东省深圳市南山区***",
        new_address_masked="上海市浦东新区***",
        expires_at=now - timedelta(minutes=2),
        is_expired=True,
    )
    exec_svc = _FakeExecService([expired_pending])
    graph = build_order_lookup_graph()

    state = await graph.ainvoke(
        {
            "messages": [HumanMessage(id="u:exp-1", content="确认")],
            "conversation_id": "CONV-EXP-1",
            "thread_id": "THREAD-EXP-1",
            "client_message_id": "turn-exp-1",
        },
        config={
            "configurable": {
                PRINCIPAL_CONFIG_KEY: _customer(),
                LLM_CLIENT_CONFIG_KEY: MockLLMClient(),
                ORDER_SERVICE_CONFIG_KEY: object(),
                ADDRESS_EXEC_SERVICE_CONFIG_KEY: exec_svc,
                THREAD_LEASE_CONFIG_KEY: _lease("THREAD-EXP-1"),
                LAST_CONFIRMATION_SUMMARY_ID_CONFIG_KEY: None,
                TRACE_ID_CONFIG_KEY: "trace-exp-1",
            }
        },
    )

    assert exec_svc.expired_ids == ["CNF-EXP-1"]
    assert exec_svc.executed_ids == []
    assert "已过期" in state["final_response"]
    assert state["active_flow"] is None


async def test_expired_pending_confirmation_does_not_block_active_confirmation() -> None:
    """An old expired confirmation must not cause ambiguity against a unique active one."""
    now = datetime.now(UTC)
    expired_old = PendingAddressConfirmationSummary(
        confirmation_id="CNF-OLD-EXP",
        action_id="ACT-OLD-EXP",
        order_id="ORD-1001",
        status="pending",
        original_address_masked="广东省深圳市南山区***",
        new_address_masked="北京市朝阳区***",
        expires_at=now - timedelta(minutes=5),
        is_expired=True,
    )
    active_new = PendingAddressConfirmationSummary(
        confirmation_id="CNF-NEW-ACT",
        action_id="ACT-NEW-ACT",
        order_id="ORD-1002",
        status="pending",
        original_address_masked="广东省深圳市南山区***",
        new_address_masked="上海市浦东新区***",
        expires_at=now + timedelta(minutes=9),
        is_expired=False,
    )
    exec_svc = _FakeExecService([expired_old, active_new])
    graph = build_order_lookup_graph()

    # Confirming right after active_new's summary must succeed instead of reporting ambiguity
    state_confirm = await graph.ainvoke(
        {
            "messages": [HumanMessage(id="u:act-1", content="确认")],
            "conversation_id": "CONV-ACT-1",
            "thread_id": "THREAD-ACT-1",
            "client_message_id": "turn-act-1",
        },
        config={
            "configurable": {
                PRINCIPAL_CONFIG_KEY: _customer(),
                LLM_CLIENT_CONFIG_KEY: MockLLMClient(),
                ORDER_SERVICE_CONFIG_KEY: object(),
                ADDRESS_EXEC_SERVICE_CONFIG_KEY: exec_svc,
                THREAD_LEASE_CONFIG_KEY: _lease("THREAD-ACT-1"),
                LAST_CONFIRMATION_SUMMARY_ID_CONFIG_KEY: "CNF-NEW-ACT",
                TRACE_ID_CONFIG_KEY: "trace-act-1",
            }
        },
    )
    assert exec_svc.executed_ids == ["CNF-NEW-ACT"]
    assert "ORD-1002" in state_confirm["final_response"]

    # Declining must also target the unique active confirmation instead of passing None
    await graph.ainvoke(
        {
            "messages": [HumanMessage(id="u:act-2", content="取消")],
            "conversation_id": "CONV-ACT-1",
            "thread_id": "THREAD-ACT-1",
            "client_message_id": "turn-act-2",
        },
        config={
            "configurable": {
                PRINCIPAL_CONFIG_KEY: _customer(),
                LLM_CLIENT_CONFIG_KEY: MockLLMClient(),
                ORDER_SERVICE_CONFIG_KEY: object(),
                ADDRESS_EXEC_SERVICE_CONFIG_KEY: exec_svc,
                THREAD_LEASE_CONFIG_KEY: _lease("THREAD-ACT-1"),
                LAST_CONFIRMATION_SUMMARY_ID_CONFIG_KEY: "CNF-NEW-ACT",
                TRACE_ID_CONFIG_KEY: "trace-act-2",
            }
        },
    )
    assert exec_svc.declined_ids == ["CNF-NEW-ACT"]


async def test_prepare_turn_raises_409_turn_pending_when_committed_execution_unrecoverable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unrecoverable committed execution must raise 409 turn_pending, not fall through to INSERT."""

    class _FakeSession:
        async def __aenter__(self) -> _FakeSession:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

    class _FakeConfirmRepo:
        def __init__(self, _session: Any) -> None:
            pass

        async def get_by_consumed_turn(self, **_kwargs: Any) -> Any:
            return type(
                "_Row",
                (),
                {
                    "status": "confirmed",
                    "action_id": "ACT-MISSING-AUDIT",
                    "confirmation_id": "CNF-MISSING-AUDIT",
                    "action_payload": {"order_id": "ORD-1001"},
                },
            )()

    hmac_secret = "test-hmac-secret-123456"
    raw_content = "确认"
    user_msg = Message(
        message_id="MSG-U-1",
        conversation_id="CONV-REC-1",
        role="user",
        content=raw_content,
        client_message_id="cmsg-rec-1",
        request_digest=compute_request_digest(raw_content, hmac_secret),
        turn_status="running",
        trace_id="trace-old",
    )
    conv = OwnedConversation(
        conversation_id="CONV-REC-1",
        thread_id="THREAD-REC-1",
        status="active",
    )

    fake_factory: Any = lambda: _FakeSession()  # noqa: E731
    service = ChatTurnService(
        fake_factory,
        ThreadLeaseManager(fake_factory),
        hmac_secret=hmac_secret,
    )
    monkeypatch.setattr(
        service,
        "_load_turn_messages",
        AsyncMock(return_value=(user_msg, None)),
    )
    monkeypatch.setattr(
        "ecommerce_customer_agent.services.chat_turn_service.UserConfirmationRepository",
        _FakeConfirmRepo,
    )

    fake_exec: Any = type(
        "_Exec",
        (),
        {"recover_committed_address_change": AsyncMock(return_value=None)},
    )()

    with pytest.raises(ChatTurnError) as exc_info:
        await service.prepare_turn(
            principal=_customer(),
            conversation=conv,
            client_message_id="cmsg-rec-1",
            raw_content=raw_content,
            trace_id="trace-new",
            lease=_lease("THREAD-REC-1"),
            address_exec_service=fake_exec,
        )

    assert exc_info.value.status_code == 409
    assert exc_info.value.code == "turn_pending"


def test_knowledge_guardrail_rejects_boolean_citation_index() -> None:
    """JSON boolean ``true`` must never be accepted as citation_index == 1."""
    ev = {
        "document_id": "kb-prod-nova-x1-pro-manual",
        "version": "2026.12.v1",
        "chunk_id": "kb-prod-nova-x1-pro-manual@2026.12.v1#004-50336b3ae650",
        "section_title": "常见故障与错误码",
        "section_path": "常见故障与错误码",
        "content": "充电时提示 E04 表示电池温度保护已触发，请静置降温 15 分钟。",
        "as_of": 1798761601,
    }
    draft = json.dumps(
        {
            "steps": [
                {
                    "text": "充电时提示 E04 表示电池温度保护已触发，请静置降温 15 分钟。",
                    "citation_index": True,
                }
            ]
        },
        ensure_ascii=False,
    )
    res = validate_and_finalize_knowledge_response(
        {"evidence": [ev]},
        draft,
        turn_as_of=1798761601,
    )
    assert res.guardrailed is True
    assert "stale_or_invalid_citation_removed" in res.flags
    assert res.safe_content == NO_EVIDENCE_MESSAGE
    assert res.citations == ()
