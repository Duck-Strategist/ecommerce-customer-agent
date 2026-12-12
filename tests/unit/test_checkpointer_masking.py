"""Unit tests for PR-06 checkpoint payload masking."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from ecommerce_customer_agent.graph.checkpointer import mask_checkpoint_payload


def test_mask_checkpoint_payload_sanitizes_messages_and_nested_state() -> None:
    raw_phone = "13812345678"
    raw_addr = "上海市浦东新区张江高科路888号3栋1201室"
    raw_key = "sk-test_9876543210abcdef12345678"

    payload = {
        "messages": [
            HumanMessage(
                id="u:turn-1",
                content=f"查单手机 {raw_phone} 地址 {raw_addr}",
                additional_kwargs={"api_key": raw_key},
            ),
            AIMessage(
                id="a:turn-1",
                content=f"已记录 {raw_phone}",
            ),
        ],
        "authorization": "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1MSJ9.sig_secret_123456",
    }

    masked = mask_checkpoint_payload(payload)
    serialized = repr(masked)

    assert raw_phone not in serialized
    assert "张江高科路888号3栋1201室" not in serialized
    assert raw_key not in serialized
    assert "sig_secret_123456" not in serialized
    assert "138****5678" in serialized
    assert masked["messages"][0].id == "u:turn-1"
    assert masked["messages"][1].id == "a:turn-1"
