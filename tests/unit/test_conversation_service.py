"""Unit tests for PR-04 idempotency key derivation and HMAC request digest."""

from __future__ import annotations

from ecommerce_customer_agent.services.conversation_service import (
    compute_request_digest,
    derive_turn_idempotency_key,
)


def test_derive_turn_idempotency_key_separates_roles() -> None:
    user_key = derive_turn_idempotency_key(
        conversation_id="conv_01",
        client_message_id="cmid_01",
        role="user",
    )
    assistant_key = derive_turn_idempotency_key(
        conversation_id="conv_01",
        client_message_id="cmid_01",
        role="assistant",
    )
    assert user_key != assistant_key
    assert "conv_01" in user_key
    assert "cmid_01" in user_key


def test_request_digest_distinguishes_texts_that_mask_identically() -> None:
    secret = "test_hmac_secret_key"
    # Two distinct raw phones that mask to the same "138****5678"
    raw_1 = "请查订单，我手机号是 13811115678"
    raw_2 = "请查订单，我手机号是 13899995678"

    d1 = compute_request_digest(raw_1, secret)
    d2 = compute_request_digest(raw_2, secret)
    assert d1 != d2
    assert d1 == compute_request_digest(raw_1, secret)
