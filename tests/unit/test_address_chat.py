"""Unit tests for M2 PR-10 ordinary-turn address-change chat, topic-switch guard, and recovery."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.graph.checkpointer import THREAD_LEASE_CONFIG_KEY
from ecommerce_customer_agent.graph.llm import MockLLMClient
from ecommerce_customer_agent.graph.order_agent import (
    ADDRESS_EXEC_SERVICE_CONFIG_KEY,
    ADDRESS_INTAKE_CONFIG_KEY,
    ADDRESS_PREP_SERVICE_CONFIG_KEY,
    LAST_CONFIRMATION_SUMMARY_ID_CONFIG_KEY,
    LLM_CLIENT_CONFIG_KEY,
    ORDER_SERVICE_CONFIG_KEY,
    PRINCIPAL_CONFIG_KEY,
    TRACE_ID_CONFIG_KEY,
    build_order_lookup_graph,
    is_address_change_request,
    is_explicit_confirmation,
    is_explicit_decline,
)
from ecommerce_customer_agent.services.address_change import (
    ADDRESS_PLACEHOLDER,
    AddressChangeExecutionDTO,
    AddressChangePreparationDTO,
    LocalAddressIntakeService,
    PendingAddressConfirmationSummary,
    build_confirmation_summary_marker,
    extract_confirmation_summary_id,
)
from ecommerce_customer_agent.services.chat_turn_service import _encode_tool_summary
from ecommerce_customer_agent.services.thread_lease import ThreadLease

_CUSTOMER_A = Principal(user_id="USER-A", role="customer", scope="demo-store")
_LEASE = ThreadLease(
    thread_id="thread-unit-1",
    lease_owner="unit-worker",
    lease_token="tok-unit-1",
    lease_expires_at=datetime.now(UTC) + timedelta(minutes=5),
    operation_type="chat",
)


class _StubOrderService:
    """Minimal stub OrderService for unit-testing address-change graph branches."""

    async def get_order_detail(self, *_args: Any, **_kwargs: Any) -> Any:
        return None


class _StubAddressPrepService:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def prepare_confirmation(self, **kwargs: Any) -> AddressChangePreparationDTO:
        self.calls.append(kwargs)
        order_id = str(kwargs["order_id"])
        return AddressChangePreparationDTO(
            ok=True,
            confirmation_id="CNF-UNIT-001",
            action_id="ACT-UNIT-001",
            order_id=order_id,
            status="pending",
            expires_at=datetime.now(UTC) + timedelta(minutes=10),
            original_address_masked="北京市海淀区***",
            new_address_masked="上海市浦东新区***",
            summary=(
                f"已为您准备好订单 {order_id} 的收货地址修改确认（确认编号：CNF-UNIT-001），"
                "原地址：北京市海淀区***，拟修改为：上海市浦东新区***。"
                "请核对后明确回复“确认”或“取消”。"
            ),
        )


class _StubAddressExecService:
    def __init__(
        self,
        *,
        pending: list[PendingAddressConfirmationSummary] | None = None,
    ) -> None:
        self._pending = list(pending) if pending is not None else []
        self.execute_calls: list[dict[str, Any]] = []
        self.decline_calls: list[dict[str, Any]] = []

    async def list_pending_confirmations(
        self,
        **_kwargs: Any,
    ) -> list[PendingAddressConfirmationSummary]:
        return list(self._pending)

    async def execute_address_change(self, **kwargs: Any) -> AddressChangeExecutionDTO:
        self.execute_calls.append(kwargs)
        return AddressChangeExecutionDTO(
            ok=True,
            confirmation_id=str(kwargs.get("confirmation_id") or "CNF-UNIT-001"),
            action_id="ACT-UNIT-001",
            order_id="ORD-1001",
            confirmation_status="confirmed",
            consumed_client_message_id=str(kwargs.get("consumed_client_message_id") or ""),
            original_address_masked="北京市海淀区***",
            new_address_masked="上海市浦东新区***",
            confirmed_at=datetime.now(UTC),
            summary=(
                "订单 ORD-1001 的收货地址已修改完成（确认编号：CNF-UNIT-001），"
                "原地址：北京市海淀区***，已修改为：上海市浦东新区***。"
            ),
        )

    async def decline_address_change_confirmation(self, **kwargs: Any) -> AddressChangeExecutionDTO:
        self.decline_calls.append(kwargs)
        return AddressChangeExecutionDTO(
            ok=True,
            confirmation_id=str(kwargs.get("confirmation_id") or "CNF-UNIT-001"),
            action_id="ACT-UNIT-001",
            order_id="ORD-1001",
            confirmation_status="declined",
            consumed_client_message_id=str(kwargs.get("consumed_client_message_id") or ""),
            summary=(
                "已取消订单 ORD-1001 的收货地址修改确认（确认编号：CNF-UNIT-001），"
                "订单原收货地址保持不变。"
            ),
        )


@pytest.mark.parametrize(
    "text",
    [
        "确认",
        "确认修改",
        "确认改址",
        "再次确认",
        "再次明确确认",
        "好的，确认修改",
        "是的，我同意修改",
        "确定修改 ORD-1001",
        "确认修改订单 ORD-1001",
    ],
)
def test_explicit_confirmation_detected(text: str) -> None:
    intake = LocalAddressIntakeService().parse_user_message(text)
    assert is_explicit_confirmation(intake.safe_outbound_text, intake) is True
    assert is_explicit_decline(intake.safe_outbound_text, intake) is False


@pytest.mark.parametrize(
    "text",
    [
        "取消",
        "取消修改",
        "不改了",
        "不要改了",
        "拒绝",
        "放弃修改",
        "不确认",
        "算了不改了",
        "取消改地址 ORD-1001",
    ],
)
def test_explicit_decline_detected_and_not_confirmation(text: str) -> None:
    intake = LocalAddressIntakeService().parse_user_message(text)
    assert is_explicit_decline(intake.safe_outbound_text, intake) is True
    assert is_explicit_confirmation(intake.safe_outbound_text, intake) is False


@pytest.mark.parametrize(
    "text",
    [
        "确认一下 ORD-1003 的物流到哪了",
        "帮我确认 Nova X1 Pro 的电池参数是多少",
        "我的 Nova X1 Pro 充电时提示 E04，是什么原因？",
        "确认改成上海市徐汇区漕溪北路100号",
    ],
)
def test_topic_switch_or_new_address_never_treated_as_confirmation(text: str) -> None:
    intake = LocalAddressIntakeService().parse_user_message(text)
    assert is_explicit_confirmation(intake.safe_outbound_text, intake) is False


def test_new_address_parameter_change_is_address_request_not_confirmation() -> None:
    raw = "确认改成上海市徐汇区漕溪北路100号，电话13900139000"
    intake = LocalAddressIntakeService().parse_user_message(raw)
    assert intake.status == "parsed"
    assert "漕溪北路100号" not in intake.safe_outbound_text
    assert "13900139000" not in intake.safe_outbound_text
    assert ADDRESS_PLACEHOLDER in intake.safe_outbound_text
    assert is_explicit_confirmation(intake.safe_outbound_text, intake) is False
    assert is_address_change_request(intake.safe_outbound_text, intake) is True


def test_confirmation_summary_marker_roundtrip_and_non_summary_rejection() -> None:
    marker = build_confirmation_summary_marker(
        confirmation_id="CNF-123",
        action_id="ACT-123",
        order_id="ORD-1001",
        reprompted=True,
    )
    encoded = _encode_tool_summary([{"ok": True}, marker], guardrailed=False)
    assert extract_confirmation_summary_id(encoded) == "CNF-123"

    shipment_summary = _encode_tool_summary(
        [{"ok": True, "data": {"order_id": "ORD-1003", "shipped": True}}],
        guardrailed=False,
    )
    assert extract_confirmation_summary_id(shipment_summary) is None


async def test_model_cannot_bypass_server_verified_confirmation_or_forge_address() -> None:
    """Rogue LLM proposals attempting execute_address_change or forged args get zero execution."""
    raw_msg = "帮我把 ORD-1001 改地址到上海市浦东新区张江路88号，电话13800138000"
    intake = LocalAddressIntakeService().parse_user_message(raw_msg)
    assert "张江路88号" not in intake.safe_outbound_text
    assert "13800138000" not in intake.safe_outbound_text

    for fault_mode in ("forge_confirm", "forge_address", "forge_user_b"):
        llm = MockLLMClient(fault=fault_mode)
        prep_svc = _StubAddressPrepService()
        exec_svc = _StubAddressExecService()
        graph = build_order_lookup_graph()
        config: RunnableConfig = {
            "configurable": {
                "thread_id": "thread-unit-1",
                THREAD_LEASE_CONFIG_KEY: _LEASE,
                PRINCIPAL_CONFIG_KEY: _CUSTOMER_A,
                ORDER_SERVICE_CONFIG_KEY: _StubOrderService(),
                LLM_CLIENT_CONFIG_KEY: llm,
                ADDRESS_INTAKE_CONFIG_KEY: intake,
                ADDRESS_PREP_SERVICE_CONFIG_KEY: prep_svc,
                ADDRESS_EXEC_SERVICE_CONFIG_KEY: exec_svc,
                LAST_CONFIRMATION_SUMMARY_ID_CONFIG_KEY: None,
                TRACE_ID_CONFIG_KEY: "trace-unit-fault",
            }
        }
        result = await graph.ainvoke(
            {
                "messages": [HumanMessage(id="u:m1", content=intake.safe_outbound_text)],
                "conversation_id": "conv-unit-1",
                "thread_id": "thread-unit-1",
                "client_message_id": "m1",
            },
            config=config,
        )
        assert result["outcome"] == "invalid_tool_args"
        assert result["guardrailed"] is True
        assert prep_svc.calls == []
        assert exec_svc.execute_calls == []
        # Raw address & phone never reached LLM payloads or final response
        all_payloads = "\n".join(llm.recorded_payloads)
        assert "张江路88号" not in all_payloads
        assert "13800138000" not in all_payloads
        assert "张江路88号" not in result["final_response"]


async def test_topic_switch_reprompts_then_fresh_confirmation_executes_once() -> None:
    """Topic switch blocks immediate execution; fresh confirmation right after summary executes."""
    pending = PendingAddressConfirmationSummary(
        confirmation_id="CNF-UNIT-001",
        action_id="ACT-UNIT-001",
        order_id="ORD-1001",
        status="pending",
        expires_at=datetime.now(UTC) + timedelta(minutes=10),
        is_expired=False,
        original_address_masked="北京市海淀区***",
        new_address_masked="上海市浦东新区***",
    )
    exec_svc = _StubAddressExecService(pending=[pending])
    prep_svc = _StubAddressPrepService()
    llm = MockLLMClient()
    graph = build_order_lookup_graph()

    # Turn 3: previous assistant message was NOT CNF-UNIT-001 summary (topic switch!)
    intake_t3 = LocalAddressIntakeService().parse_user_message("确认")
    res_t3 = await graph.ainvoke(
        {
            "messages": [HumanMessage(id="u:t3", content=intake_t3.safe_outbound_text)],
            "conversation_id": "conv-unit-1",
            "thread_id": "thread-unit-1",
            "client_message_id": "t3",
        },
        config={
            "configurable": {
                "thread_id": "thread-unit-1",
                THREAD_LEASE_CONFIG_KEY: _LEASE,
                PRINCIPAL_CONFIG_KEY: _CUSTOMER_A,
                ORDER_SERVICE_CONFIG_KEY: _StubOrderService(),
                LLM_CLIENT_CONFIG_KEY: llm,
                ADDRESS_INTAKE_CONFIG_KEY: intake_t3,
                ADDRESS_PREP_SERVICE_CONFIG_KEY: prep_svc,
                ADDRESS_EXEC_SERVICE_CONFIG_KEY: exec_svc,
                LAST_CONFIRMATION_SUMMARY_ID_CONFIG_KEY: None,
                TRACE_ID_CONFIG_KEY: "trace-t3",
            }
        },
    )
    assert exec_svc.execute_calls == []
    assert "ORD-1001" in res_t3["final_response"]
    assert "CNF-UNIT-001" in res_t3["final_response"]
    assert res_t3["active_flow"]["confirmation_id"] == "CNF-UNIT-001"
    assert res_t3["citations"] == []
    encoded_t3 = _encode_tool_summary(res_t3["tool_results"], guardrailed=False)
    assert extract_confirmation_summary_id(encoded_t3) == "CNF-UNIT-001"

    # Turn 4: immediately preceding assistant turn WAS CNF-UNIT-001 summary -> executes once!
    intake_t4 = LocalAddressIntakeService().parse_user_message("再次明确确认")
    res_t4 = await graph.ainvoke(
        {
            "messages": [HumanMessage(id="u:t4", content=intake_t4.safe_outbound_text)],
            "conversation_id": "conv-unit-1",
            "thread_id": "thread-unit-1",
            "client_message_id": "t4",
        },
        config={
            "configurable": {
                "thread_id": "thread-unit-1",
                THREAD_LEASE_CONFIG_KEY: _LEASE,
                PRINCIPAL_CONFIG_KEY: _CUSTOMER_A,
                ORDER_SERVICE_CONFIG_KEY: _StubOrderService(),
                LLM_CLIENT_CONFIG_KEY: llm,
                ADDRESS_INTAKE_CONFIG_KEY: intake_t4,
                ADDRESS_PREP_SERVICE_CONFIG_KEY: prep_svc,
                ADDRESS_EXEC_SERVICE_CONFIG_KEY: exec_svc,
                LAST_CONFIRMATION_SUMMARY_ID_CONFIG_KEY: "CNF-UNIT-001",
                TRACE_ID_CONFIG_KEY: "trace-t4",
            }
        },
    )
    assert len(exec_svc.execute_calls) == 1
    assert exec_svc.execute_calls[0]["confirmation_id"] == "CNF-UNIT-001"
    assert exec_svc.execute_calls[0]["consumed_client_message_id"] == "t4"
    assert res_t4["active_flow"] is None
    assert "已修改完成" in res_t4["final_response"]
    assert res_t4["citations"] == []


async def test_explicit_decline_calls_decline_and_clears_active_flow() -> None:
    pending = PendingAddressConfirmationSummary(
        confirmation_id="CNF-UNIT-001",
        action_id="ACT-UNIT-001",
        order_id="ORD-1001",
        status="pending",
        expires_at=datetime.now(UTC) + timedelta(minutes=10),
        is_expired=False,
        original_address_masked="北京市海淀区***",
        new_address_masked="上海市浦东新区***",
    )
    exec_svc = _StubAddressExecService(pending=[pending])
    graph = build_order_lookup_graph()
    intake = LocalAddressIntakeService().parse_user_message("不改了，取消")

    res = await graph.ainvoke(
        {
            "messages": [HumanMessage(id="u:cancel", content=intake.safe_outbound_text)],
            "conversation_id": "conv-unit-1",
            "thread_id": "thread-unit-1",
            "client_message_id": "cancel",
        },
        config={
            "configurable": {
                "thread_id": "thread-unit-1",
                THREAD_LEASE_CONFIG_KEY: _LEASE,
                PRINCIPAL_CONFIG_KEY: _CUSTOMER_A,
                ORDER_SERVICE_CONFIG_KEY: _StubOrderService(),
                LLM_CLIENT_CONFIG_KEY: MockLLMClient(),
                ADDRESS_INTAKE_CONFIG_KEY: intake,
                ADDRESS_PREP_SERVICE_CONFIG_KEY: _StubAddressPrepService(),
                ADDRESS_EXEC_SERVICE_CONFIG_KEY: exec_svc,
                LAST_CONFIRMATION_SUMMARY_ID_CONFIG_KEY: "CNF-UNIT-001",
                TRACE_ID_CONFIG_KEY: "trace-cancel",
            }
        },
    )
    assert len(exec_svc.decline_calls) == 1
    assert exec_svc.execute_calls == []
    assert res["active_flow"] is None
    assert "已取消" in res["final_response"]


async def test_prepare_turn_recovers_unrecoverable_restricted_input_safely() -> None:
    """When persisted user text has stripped placeholder and no confirmation exists, safe prompt."""
    from ecommerce_customer_agent.db.models.conversation import Message
    from ecommerce_customer_agent.services.chat_turn_service import (
        ChatTurnService,
        OwnedConversation,
        TurnResult,
    )
    from ecommerce_customer_agent.services.conversation_service import compute_request_digest

    raw = "帮我把 ORD-1001 改成[已本地安全接收收货地址]"
    secret = "unit-test-secret"
    digest = compute_request_digest(raw, secret)

    fake_user = Message(
        message_id="msg_u1",
        conversation_id="conv-1",
        role="user",
        content=f"帮我把 ORD-1001 改成{ADDRESS_PLACEHOLDER}",
        request_digest=digest,
        turn_status="running",
        client_message_id="cmid-1",
    )

    class _FakeSession:
        async def __aenter__(self) -> _FakeSession:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

        async def commit(self) -> None:
            return None

    service = ChatTurnService(
        lambda: _FakeSession(),  # type: ignore[arg-type]
        AsyncMock(),
        hmac_secret=secret,
    )
    service._load_turn_messages = AsyncMock(return_value=(fake_user, None))  # type: ignore[method-assign]
    committed_mock = AsyncMock(
        return_value=TurnResult(
            conversation_id="conv-1",
            thread_id="thread-unit-1",
            client_message_id="cmid-1",
            user_message_id="msg_u1",
            assistant_message_id="msg_a1",
            content="上一轮受限地址提交未完成，系统未保留原始地址明文。请发起新消息重新提供订单号与完整新收货地址。",
            risk_level="high",
            tool_summary=None,
            citations=None,
            trace_id="trace-1",
            status="completed",
            result_code="unrecoverable_restricted_input",
            replayed=False,
        )
    )
    service.commit_completed_turn = committed_mock  # type: ignore[method-assign]

    early, turn_input = await service.prepare_turn(
        principal=_CUSTOMER_A,
        conversation=OwnedConversation(
            conversation_id="conv-1",
            thread_id="thread-unit-1",
            status="active",
        ),
        client_message_id="cmid-1",
        raw_content=raw,
        safe_content=fake_user.content,
        trace_id="trace-1",
        lease=_LEASE,
        address_exec_service=None,
        has_recoverable_restricted_input=False,
    )
    assert turn_input is None
    assert early is not None
    assert early.result_code == "unrecoverable_restricted_input"
    assert committed_mock.await_count == 1
