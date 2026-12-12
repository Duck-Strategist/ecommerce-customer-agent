"""Real PostgreSQL 16 integration tests for PR-04 conversations & messages."""

from __future__ import annotations

import uuid

import httpx
import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from ecommerce_customer_agent.api.app import create_app
from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.personas import DEMO_PERSONAS
from ecommerce_customer_agent.auth.tokens import issue_demo_token
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.conversation import Message
from ecommerce_customer_agent.db.repositories.conversations import ConversationRepository
from ecommerce_customer_agent.db.seed import seed_users
from ecommerce_customer_agent.services.conversation_service import ConversationService


async def test_conversations_lifecycle_history_masking_and_partial_unique_index(
    test_settings: Settings,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
) -> None:
    cipher = AddressCipher.from_settings(test_settings)
    created_conv_ids: list[str] = []

    try:
        await seed_users(app_db_session, cipher)

        token_a = issue_demo_token(DEMO_PERSONAS["customer_a"], test_settings).access_token
        token_b = issue_demo_token(DEMO_PERSONAS["customer_b"], test_settings).access_token
        token_rev = issue_demo_token(DEMO_PERSONAS["reviewer_demo"], test_settings).access_token

        app = create_app(test_settings, configure_log=False)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Customer A creates two independent conversations with distinct thread_ids
                c1_resp = await client.post(
                    "/api/v1/conversations",
                    headers={"Authorization": f"Bearer {token_a}"},
                )
                c2_resp = await client.post(
                    "/api/v1/conversations",
                    headers={"Authorization": f"Bearer {token_a}"},
                )
                assert c1_resp.status_code == 201
                assert c2_resp.status_code == 201
                c1 = c1_resp.json()
                c2 = c2_resp.json()
                created_conv_ids.extend([c1["conversation_id"], c2["conversation_id"]])
                assert c1["conversation_id"] != c2["conversation_id"]
                assert c1["thread_id"] != c2["thread_id"]
                assert c1["status"] == "active"

                # Reviewer cannot create conversations
                rev_resp = await client.post(
                    "/api/v1/conversations",
                    headers={"Authorization": f"Bearer {token_rev}"},
                )
                assert rev_resp.status_code == 403

                # 2. Persist masked user + assistant messages sharing client_message_id
                svc = ConversationService(
                    ConversationRepository(app_db_session),
                    hmac_secret=test_settings.hmac_signing_secret.get_secret_value(),
                )
                cmid_1 = str(uuid.uuid4())
                cmid_2 = str(uuid.uuid4())

                u1 = await svc.persist_user_message(
                    conversation_id=c1["conversation_id"],
                    client_message_id=cmid_1,
                    raw_content=(
                        "请查订单 ORD-1001，我的手机 13812345678，"
                        "地址 上海市浦东新区张江高科路888号3栋1201室"
                    ),
                    trace_id="tr_conv_01",
                    turn_status="completed",
                    result_code="ok",
                )
                a1 = await svc.persist_assistant_message(
                    conversation_id=c1["conversation_id"],
                    client_message_id=cmid_1,
                    content="已查到订单 ORD-1001，收件人手机 13812345678。",
                    trace_id="tr_conv_01",
                    risk_level="high",
                    tool_summary={"tool": "get_order_detail", "phone": "13812345678"},
                    result_code="order_found",
                )
                u2 = await svc.persist_user_message(
                    conversation_id=c1["conversation_id"],
                    client_message_id=cmid_2,
                    raw_content="谢谢",
                    trace_id="tr_conv_02",
                    turn_status="completed",
                    result_code="ok",
                )
                a2 = await svc.persist_assistant_message(
                    conversation_id=c1["conversation_id"],
                    client_message_id=cmid_2,
                    content="不客气，有问题随时联系。",
                    trace_id="tr_conv_02",
                    risk_level="low",
                    result_code="chitchat",
                )

                # Verify DB stored masked content and non-empty request_digest
                stored_u1 = (
                    await app_db_session.execute(
                        select(Message).where(Message.message_id == u1.message_id)
                    )
                ).scalar_one()
                assert "13812345678" not in stored_u1.content
                assert "张江高科路888号3栋1201室" not in stored_u1.content
                assert "138****5678" in stored_u1.content
                assert stored_u1.request_digest is not None

                # 3. Same (conversation_id, client_message_id, role) is blocked by
                # partial unique index even with a distinct idempotency_key.
                app_db_session.add(
                    Message(
                        message_id=f"msg_dup_{uuid.uuid4().hex[:12]}",
                        conversation_id=c1["conversation_id"],
                        role="user",
                        content="duplicate turn",
                        trace_id="tr_dup",
                        idempotency_key=f"different_idem_{uuid.uuid4().hex[:12]}",
                        client_message_id=cmid_1,
                        turn_status="running",
                    )
                )
                with pytest.raises(IntegrityError):
                    await app_db_session.commit()
                await app_db_session.rollback()

                # Assistant message cannot carry turn_status
                app_db_session.add(
                    Message(
                        message_id=f"msg_bad_{uuid.uuid4().hex[:12]}",
                        conversation_id=c1["conversation_id"],
                        role="assistant",
                        content="bad turn status",
                        trace_id="tr_bad",
                        idempotency_key=f"bad_idem_{uuid.uuid4().hex[:12]}",
                        client_message_id=str(uuid.uuid4()),
                        turn_status="completed",
                    )
                )
                with pytest.raises(IntegrityError):
                    await app_db_session.commit()
                await app_db_session.rollback()

                # 4. Read history via REST API — stable order, masked payload, no checkpoint needed
                hist_resp = await client.get(
                    f"/api/v1/conversations/{c1['conversation_id']}/messages",
                    headers={"Authorization": f"Bearer {token_a}"},
                )
                assert hist_resp.status_code == 200
                hist = hist_resp.json()
                assert hist["conversation_id"] == c1["conversation_id"]
                assert hist["thread_id"] == c1["thread_id"]
                assert hist["status"] == "active"
                assert [m["message_id"] for m in hist["messages"]] == [
                    u1.message_id,
                    a1.message_id,
                    u2.message_id,
                    a2.message_id,
                ]
                assert "13812345678" not in hist_resp.text
                assert "张江高科路888号3栋1201室" not in hist_resp.text

                # 5. Unauthorized (Customer B) vs non-existent conversation return identical 404
                unauth_resp = await client.get(
                    f"/api/v1/conversations/{c1['conversation_id']}/messages",
                    headers={"Authorization": f"Bearer {token_b}"},
                )
                missing_resp = await client.get(
                    "/api/v1/conversations/conv_does_not_exist/messages",
                    headers={"Authorization": f"Bearer {token_b}"},
                )
                assert unauth_resp.status_code == 404
                assert missing_resp.status_code == 404
                assert (
                    unauth_resp.json()["detail"]["code"]
                    == missing_resp.json()["detail"]["code"]
                    == "conversation_not_found"
                )
    finally:
        if created_conv_ids:
            await migration_db_session.execute(
                text("DELETE FROM messages WHERE conversation_id = ANY(:cids)"),
                {"cids": created_conv_ids},
            )
            await migration_db_session.execute(
                text("DELETE FROM conversations WHERE conversation_id = ANY(:cids)"),
                {"cids": created_conv_ids},
            )
        await migration_db_session.execute(
            text("DELETE FROM users WHERE user_id IN ('USER-A', 'USER-B')")
        )
        await migration_db_session.commit()
