"""Real PG 16 + Qdrant SSE integration tests for M2 PR-10 address-change chat & topic switch."""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

import httpx
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ecommerce_customer_agent.api.app import create_app
from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.m2_catalog_seed import seed_m2_catalog_samples
from ecommerce_customer_agent.db.m2_eval_seed import seed_m2_eval_samples
from ecommerce_customer_agent.db.m2_shipment_seed import seed_m2_shipment_samples
from ecommerce_customer_agent.db.models.audit_log import AuditLog
from ecommerce_customer_agent.db.models.confirmation import UserConfirmation
from ecommerce_customer_agent.db.models.conversation import Message
from ecommerce_customer_agent.db.models.order import Order
from ecommerce_customer_agent.db.seed import seed_all_m1
from ecommerce_customer_agent.db.session import create_session_factory
from ecommerce_customer_agent.graph.checkpoint_schema import setup_checkpoint_tables
from ecommerce_customer_agent.graph.llm import MockLLMClient
from ecommerce_customer_agent.rag.collection import QdrantCollectionManager
from ecommerce_customer_agent.rag.retriever import HybridKnowledgeRetriever
from ecommerce_customer_agent.services.address_change import (
    AddressChangeExecutionService,
    AddressChangePreparationService,
    LocalAddressIntakeService,
)
from ecommerce_customer_agent.services.conversation_service import (
    compute_request_digest,
    derive_turn_idempotency_key,
)
from ecommerce_customer_agent.services.thread_lease import ThreadLeaseManager
from tests.integration._db_cleanup import cleanup_m1_test_tables
from tests.integration.test_presales_chat_sse_pg import (
    _DeterministicLocalEmbeddingProvider,
    _DeterministicMockReranker,
    _publish_test_kb,
)

_RAW_ADDR_1 = "上海市浦东新区张江路88号"
_RAW_ADDR_2 = "上海市徐汇区漕溪北路100号"
_RAW_PHONE = "13800138000"
_RAW_RECIPIENT = "张三"


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_str = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data_str = line.removeprefix("data:").strip()
        if event_name and data_str:
            events.append((event_name, json.loads(data_str)))
    return events


async def _issue_token(client: httpx.AsyncClient, persona_id: str) -> str:
    resp = await client.post("/api/v1/demo/sessions", json={"persona_id": persona_id})
    assert resp.status_code == 200
    return str(resp.json()["access_token"])


async def _create_conv(client: httpx.AsyncClient, token: str) -> dict[str, Any]:
    resp = await client.post(
        "/api/v1/conversations",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 201
    return dict(resp.json())


async def _post_sse(
    client: httpx.AsyncClient,
    *,
    token: str,
    conversation_id: str,
    client_message_id: str,
    content: str,
) -> tuple[int, str, list[tuple[str, dict[str, Any]]]]:
    resp = await client.post(
        "/api/v1/chat/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "conversation_id": conversation_id,
            "client_message_id": client_message_id,
            "content": content,
        },
    )
    return resp.status_code, resp.text, _parse_sse(resp.text)


def _find_event(events: list[tuple[str, dict[str, Any]]], name: str) -> dict[str, Any]:
    for ev_name, payload in events:
        if ev_name == name:
            return payload
    raise AssertionError(f"Expected SSE event {name!r} in {[e[0] for e in events]}")


async def _cleanup_all(migration_db_session: AsyncSession) -> None:
    await migration_db_session.execute(text("DELETE FROM user_confirmations"))
    await migration_db_session.execute(text("DELETE FROM shipments"))
    await migration_db_session.commit()
    await cleanup_m1_test_tables(migration_db_session)


async def _prepare_turn1_to_turn3(
    client: httpx.AsyncClient,
    *,
    token: str,
    conv_id: str,
    prefix: str,
) -> tuple[str, str, str]:
    """Run Turn 1 (prepare ORD-1001) -> Turn 2 (ORD-1003 shipment) -> Turn 3 ('确认' reprompt)."""
    cm1 = f"{prefix}-t1"
    status1, _raw1, ev1 = await _post_sse(
        client,
        token=token,
        conversation_id=conv_id,
        client_message_id=cm1,
        content=(
            f"帮我把订单 ORD-1001 的收货地址改成{_RAW_ADDR_1}，"
            f"收件人{_RAW_RECIPIENT}，电话{_RAW_PHONE}"
        ),
    )
    assert status1 == 200
    sr1 = _find_event(ev1, "safe_response")
    assert "ORD-1001" in sr1["content"]
    assert "上海市浦东新区***" in sr1["content"]

    cm2 = f"{prefix}-t2"
    status2, _raw2, ev2 = await _post_sse(
        client,
        token=token,
        conversation_id=conv_id,
        client_message_id=cm2,
        content="先帮我查一下 ORD-1003 的物流到哪了",
    )
    assert status2 == 200
    sr2 = _find_event(ev2, "safe_response")
    assert "ORD-1003" in sr2["content"]

    cm3 = f"{prefix}-t3"
    status3, _raw3, ev3 = await _post_sse(
        client,
        token=token,
        conversation_id=conv_id,
        client_message_id=cm3,
        content="确认",
    )
    assert status3 == 200
    sr3 = _find_event(ev3, "safe_response")
    assert "ORD-1001" in sr3["content"]
    assert "再次" in sr3["content"]
    return cm1, cm2, cm3


async def test_address_chat_4turn_topic_switch_retry_unauthorized_and_pii_scan(
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    migration_db_session: AsyncSession,
) -> None:
    """M2-08 & PR-10 table: 4-turn topic switch + Turn 4 retry + cross-user reject + PII scan."""
    await setup_checkpoint_tables(
        test_settings.sqlalchemy_migration_database_url,
        app_role=test_settings.db_app_role,
    )
    factory = create_session_factory(app_db_engine)
    cipher = AddressCipher.from_settings(test_settings)
    m2_settings = test_settings.model_copy(update={"shipment_tracking_enabled": True})
    async with factory() as session:
        await seed_all_m1(session, cipher)
        await seed_m2_shipment_samples(session, cipher)
        ord1_orig = (
            await session.execute(select(Order).where(Order.order_id == "ORD-1001"))
        ).scalar_one()
        ord3_orig = (
            await session.execute(select(Order).where(Order.order_id == "ORD-1003"))
        ).scalar_one()
        ord2001_orig = (
            await session.execute(select(Order).where(Order.order_id == "ORD-2001"))
        ).scalar_one()
        orig_addr_1001 = cipher.decrypt(ord1_orig.shipping_address)
        orig_addr_1003 = cipher.decrypt(ord3_orig.shipping_address)
        orig_addr_2001 = cipher.decrypt(ord2001_orig.shipping_address)

    app = create_app(m2_settings)
    mock_llm = MockLLMClient()
    app.state.llm_client_factory = lambda: mock_llm

    raw_sse_frames: list[str] = []
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                token_a = await _issue_token(client, "customer_a")
                conv = await _create_conv(client, token_a)
                conv_id = str(conv["conversation_id"])
                thread_id = str(conv["thread_id"])

                # Turn 1: Prepare ORD-1001 address change
                t1_id = f"m2-t1-{uuid.uuid4().hex[:8]}"
                s1, raw1, ev1 = await _post_sse(
                    client,
                    token=token_a,
                    conversation_id=conv_id,
                    client_message_id=t1_id,
                    content=(
                        f"帮我把订单 ORD-1001 的收货地址改成{_RAW_ADDR_1}，"
                        f"收件人{_RAW_RECIPIENT}，电话{_RAW_PHONE}"
                    ),
                )
                assert s1 == 200
                raw_sse_frames.append(raw1)
                sr1 = _find_event(ev1, "safe_response")
                assert "ORD-1001" in sr1["content"]
                assert "上海市浦东新区***" in sr1["content"]
                assert _RAW_ADDR_1 not in raw1
                assert _RAW_PHONE not in raw1

                async with factory() as session:
                    confs = list(
                        (
                            await session.execute(
                                select(UserConfirmation).where(
                                    UserConfirmation.conversation_id == conv_id
                                )
                            )
                        )
                        .scalars()
                        .all()
                    )
                    assert len(confs) == 1
                    assert confs[0].status == "pending"
                    assert confs[0].action_payload["order_id"] == "ORD-1001"
                    conf_id = confs[0].confirmation_id
                    ord1_now = (
                        await session.execute(select(Order).where(Order.order_id == "ORD-1001"))
                    ).scalar_one()
                    assert cipher.decrypt(ord1_now.shipping_address) == orig_addr_1001

                # Turn 2: Topic switch — ask about ORD-1003 shipment tracking
                t2_id = f"m2-t2-{uuid.uuid4().hex[:8]}"
                s2, raw2, ev2 = await _post_sse(
                    client,
                    token=token_a,
                    conversation_id=conv_id,
                    client_message_id=t2_id,
                    content="先帮我查一下 ORD-1003 的物流到哪了",
                )
                assert s2 == 200
                raw_sse_frames.append(raw2)
                sr2 = _find_event(ev2, "safe_response")
                assert "ORD-1003" in sr2["content"]
                assert [e[0] for e in ev2] == ["status", "safe_response", "done"]

                async with factory() as session:
                    conf_after_t2 = (
                        await session.execute(
                            select(UserConfirmation).where(
                                UserConfirmation.confirmation_id == conf_id
                            )
                        )
                    ).scalar_one()
                    assert conf_after_t2.status == "pending"
                    assert conf_after_t2.consumed_client_message_id is None
                    o1 = (
                        await session.execute(select(Order).where(Order.order_id == "ORD-1001"))
                    ).scalar_one()
                    o3 = (
                        await session.execute(select(Order).where(Order.order_id == "ORD-1003"))
                    ).scalar_one()
                    assert cipher.decrypt(o1.shipping_address) == orig_addr_1001
                    assert cipher.decrypt(o3.shipping_address) == orig_addr_1003

                # Turn 3: Customer says "确认" right after topic switch -> MUST reprompt, NO write!
                t3_id = f"m2-t3-{uuid.uuid4().hex[:8]}"
                s3, raw3, ev3 = await _post_sse(
                    client,
                    token=token_a,
                    conversation_id=conv_id,
                    client_message_id=t3_id,
                    content="确认",
                )
                assert s3 == 200
                raw_sse_frames.append(raw3)
                sr3 = _find_event(ev3, "safe_response")
                assert "ORD-1001" in sr3["content"]
                assert conf_id in sr3["content"]
                assert "上海市浦东新区***" in sr3["content"]

                async with factory() as session:
                    conf_after_t3 = (
                        await session.execute(
                            select(UserConfirmation).where(
                                UserConfirmation.confirmation_id == conf_id
                            )
                        )
                    ).scalar_one()
                    assert conf_after_t3.status == "pending"
                    assert conf_after_t3.consumed_client_message_id is None
                    o1 = (
                        await session.execute(select(Order).where(Order.order_id == "ORD-1001"))
                    ).scalar_one()
                    assert cipher.decrypt(o1.shipping_address) == orig_addr_1001

                # Turn 4: Fresh explicit confirmation right after Turn 3 summary -> executes ONCE!
                t4_id = f"m2-t4-{uuid.uuid4().hex[:8]}"
                s4, raw4, ev4 = await _post_sse(
                    client,
                    token=token_a,
                    conversation_id=conv_id,
                    client_message_id=t4_id,
                    content="再次明确确认",
                )
                assert s4 == 200
                raw_sse_frames.append(raw4)
                sr4 = _find_event(ev4, "safe_response")
                done4 = _find_event(ev4, "done")
                assert "ORD-1001" in sr4["content"]
                assert "已修改完成" in sr4["content"]
                assert "上海市浦东新区***" in sr4["content"]
                assert [e[0] for e in ev4] == ["status", "safe_response", "done"]

                async with factory() as session:
                    conf_after_t4 = (
                        await session.execute(
                            select(UserConfirmation).where(
                                UserConfirmation.confirmation_id == conf_id
                            )
                        )
                    ).scalar_one()
                    assert conf_after_t4.status == "confirmed"
                    assert conf_after_t4.consumed_client_message_id == t4_id
                    o1 = (
                        await session.execute(select(Order).where(Order.order_id == "ORD-1001"))
                    ).scalar_one()
                    o3 = (
                        await session.execute(select(Order).where(Order.order_id == "ORD-1003"))
                    ).scalar_one()
                    assert cipher.decrypt(o1.shipping_address) == _RAW_ADDR_1
                    assert cipher.decrypt(o3.shipping_address) == orig_addr_1003
                    exec_audits = list(
                        (
                            await session.execute(
                                select(AuditLog).where(
                                    AuditLog.action == "address_change_executed",
                                    AuditLog.resource_id == "ORD-1001",
                                )
                            )
                        )
                        .scalars()
                        .all()
                    )
                    assert len(exec_audits) == 1

                # Turn 4 Retry: exact same client_message_id & content -> replay, zero extra writes
                llm_calls_before_retry = mock_llm.call_count
                s4r, raw4r, ev4r = await _post_sse(
                    client,
                    token=token_a,
                    conversation_id=conv_id,
                    client_message_id=t4_id,
                    content="再次明确确认",
                )
                assert s4r == 200
                raw_sse_frames.append(raw4r)
                sr4r = _find_event(ev4r, "safe_response")
                done4r = _find_event(ev4r, "done")
                assert sr4r["message_id"] == sr4["message_id"]
                assert sr4r["content"] == sr4["content"]
                assert done4r["message_id"] == done4["message_id"]
                assert done4r["trace_id"] != done4["trace_id"]
                assert mock_llm.call_count == llm_calls_before_retry

                async with factory() as session:
                    confs_all = list(
                        (
                            await session.execute(
                                select(UserConfirmation).where(
                                    UserConfirmation.conversation_id == conv_id
                                )
                            )
                        )
                        .scalars()
                        .all()
                    )
                    assert len(confs_all) == 1
                    exec_audits_after = list(
                        (
                            await session.execute(
                                select(AuditLog).where(
                                    AuditLog.action == "address_change_executed",
                                    AuditLog.resource_id == "ORD-1001",
                                )
                            )
                        )
                        .scalars()
                        .all()
                    )
                    assert len(exec_audits_after) == 1

                # Unauthorized cross-user attempt: Customer A tries to change B's ORD-2001
                t_unauth = f"m2-unauth-{uuid.uuid4().hex[:8]}"
                su, rawu, evu = await _post_sse(
                    client,
                    token=token_a,
                    conversation_id=conv_id,
                    client_message_id=t_unauth,
                    content=f"帮我把订单 ORD-2001 的收货地址改成{_RAW_ADDR_2}",
                )
                assert su == 200
                raw_sse_frames.append(rawu)
                sru = _find_event(evu, "safe_response")
                assert "未查询到对应的本人订单" in sru["content"]

                async with factory() as session:
                    ord2001_now = (
                        await session.execute(select(Order).where(Order.order_id == "ORD-2001"))
                    ).scalar_one()
                    assert cipher.decrypt(ord2001_now.shipping_address) == orig_addr_2001
                    confs_2001 = list(
                        (
                            await session.execute(
                                select(UserConfirmation).where(
                                    UserConfirmation.action_payload["order_id"].astext == "ORD-2001"
                                )
                            )
                        )
                        .scalars()
                        .all()
                    )
                    assert confs_2001 == []

                # Full PII scan across messages, checkpoints, checkpoint_blobs, audit_logs, and SSE
                forbidden_tokens = (
                    _RAW_ADDR_1,
                    _RAW_ADDR_2,
                    "张江路88号",
                    "漕溪北路100号",
                    _RAW_PHONE,
                    _RAW_RECIPIENT,
                    "gAAAAAB",
                )
                for frame in raw_sse_frames:
                    for secret in forbidden_tokens:
                        assert secret not in frame

                for payload_str in mock_llm.recorded_payloads:
                    for secret in forbidden_tokens:
                        assert secret not in payload_str

                async with factory() as session:
                    msgs = list(
                        (
                            await session.execute(
                                select(Message).where(Message.conversation_id == conv_id)
                            )
                        )
                        .scalars()
                        .all()
                    )
                    for msg in msgs:
                        blob_text = json.dumps(
                            {
                                "content": msg.content,
                                "tool_summary": msg.tool_summary,
                                "citations": msg.citations,
                            },
                            ensure_ascii=False,
                        )
                        for secret in forbidden_tokens:
                            assert secret not in blob_text

                    audits = list((await session.execute(select(AuditLog))).scalars().all())
                    for audit in audits:
                        audit_text = json.dumps(audit.detail, ensure_ascii=False)
                        for secret in forbidden_tokens:
                            assert secret not in audit_text

                cp_rows = (
                    await migration_db_session.execute(
                        text(
                            "SELECT checkpoint::text, metadata::text FROM checkpoints "
                            "WHERE thread_id = :tid"
                        ),
                        {"tid": thread_id},
                    )
                ).fetchall()
                assert len(cp_rows) >= 1
                for cp_text, meta_text in cp_rows:
                    for secret in forbidden_tokens:
                        assert secret not in (cp_text or "")
                        assert secret not in (meta_text or "")

                blob_rows = (
                    await migration_db_session.execute(
                        text("SELECT blob FROM checkpoint_blobs WHERE thread_id = :tid"),
                        {"tid": thread_id},
                    )
                ).fetchall()
                for (raw_blob,) in blob_rows:
                    decoded = bytes(raw_blob).decode("utf-8", errors="ignore")
                    for secret in forbidden_tokens:
                        assert secret not in decoded
    finally:
        await _cleanup_all(migration_db_session)


async def test_between_turn3_and_turn4_guards_shipped_expired_param_change_cancel_and_lost_lease(
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    migration_db_session: AsyncSession,
) -> None:
    """Verify shipped, expired, parameter change, decline, and lost lease between Turn 3 & 4."""
    await setup_checkpoint_tables(
        test_settings.sqlalchemy_migration_database_url,
        app_role=test_settings.db_app_role,
    )
    factory = create_session_factory(app_db_engine)
    cipher = AddressCipher.from_settings(test_settings)
    m2_settings = test_settings.model_copy(update={"shipment_tracking_enabled": True})
    async with factory() as session:
        await seed_all_m1(session, cipher)
        await seed_m2_shipment_samples(session, cipher)
        ord1_orig = (
            await session.execute(select(Order).where(Order.order_id == "ORD-1001"))
        ).scalar_one()
        orig_addr_1001 = cipher.decrypt(ord1_orig.shipping_address)
        orig_status_1001 = ord1_orig.status

    app = create_app(m2_settings)
    app.state.llm_client_factory = lambda: MockLLMClient()

    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                token_a = await _issue_token(client, "customer_a")

                # (a) Order shipped between Turn 3 and Turn 4 -> invalidated, carrier guidance
                conv_ship = await _create_conv(client, token_a)
                cid_ship = str(conv_ship["conversation_id"])
                await _prepare_turn1_to_turn3(
                    client, token=token_a, conv_id=cid_ship, prefix="ship"
                )
                await migration_db_session.execute(
                    text("UPDATE orders SET status = 'shipped' WHERE order_id = 'ORD-1001'")
                )
                await migration_db_session.commit()

                s_ship, _raw, ev_ship = await _post_sse(
                    client,
                    token=token_a,
                    conversation_id=cid_ship,
                    client_message_id="ship-t4",
                    content="再次明确确认",
                )
                assert s_ship == 200
                sr_ship = _find_event(ev_ship, "safe_response")
                assert "已发货" in sr_ship["content"]
                assert "承运商" in sr_ship["content"]

                async with factory() as session:
                    conf_ship = (
                        await session.execute(
                            select(UserConfirmation).where(
                                UserConfirmation.conversation_id == cid_ship
                            )
                        )
                    ).scalar_one()
                    assert conf_ship.status == "invalidated"
                    ord1 = (
                        await session.execute(select(Order).where(Order.order_id == "ORD-1001"))
                    ).scalar_one()
                    assert cipher.decrypt(ord1.shipping_address) == orig_addr_1001

                # Restore ORD-1001 status for remaining sub-scenarios
                await migration_db_session.execute(
                    text("UPDATE orders SET status = :st WHERE order_id = 'ORD-1001'"),
                    {"st": orig_status_1001},
                )
                await migration_db_session.commit()

                # (b) Expired between Turn 3 and Turn 4 -> expired, no address write
                # Use a short real TTL (2s) so HMAC stays valid and PG clock_timestamp() expires it
                short_ttl_prep = AddressChangePreparationService(
                    factory,
                    cipher,
                    hmac_secret=m2_settings.hmac_signing_secret.get_secret_value(),
                    confirmation_ttl_seconds=2,
                    policy_version=m2_settings.address_change_policy_version,
                )
                app.state.address_prep_service_factory = lambda _db, _st: short_ttl_prep
                try:
                    conv_exp = await _create_conv(client, token_a)
                    cid_exp = str(conv_exp["conversation_id"])
                    await _prepare_turn1_to_turn3(
                        client, token=token_a, conv_id=cid_exp, prefix="exp"
                    )
                finally:
                    app.state.address_prep_service_factory = None
                await asyncio.sleep(2.2)

                s_exp, _raw, ev_exp = await _post_sse(
                    client,
                    token=token_a,
                    conversation_id=cid_exp,
                    client_message_id="exp-t4",
                    content="再次明确确认",
                )
                assert s_exp == 200
                sr_exp = _find_event(ev_exp, "safe_response")
                assert "已过期" in sr_exp["content"]

                async with factory() as session:
                    conf_exp = (
                        await session.execute(
                            select(UserConfirmation).where(
                                UserConfirmation.conversation_id == cid_exp
                            )
                        )
                    ).scalar_one()
                    assert conf_exp.status == "expired"
                    ord1 = (
                        await session.execute(select(Order).where(Order.order_id == "ORD-1001"))
                    ).scalar_one()
                    assert cipher.decrypt(ord1.shipping_address) == orig_addr_1001

                # (c) Parameter change between Turn 3 and Turn 4 -> old invalidated, new pending
                conv_chg = await _create_conv(client, token_a)
                cid_chg = str(conv_chg["conversation_id"])
                await _prepare_turn1_to_turn3(client, token=token_a, conv_id=cid_chg, prefix="chg")

                s_chg, raw_chg, ev_chg = await _post_sse(
                    client,
                    token=token_a,
                    conversation_id=cid_chg,
                    client_message_id="chg-t4",
                    content=f"改成{_RAW_ADDR_2}",
                )
                assert s_chg == 200
                assert _RAW_ADDR_2 not in raw_chg
                sr_chg = _find_event(ev_chg, "safe_response")
                assert "上海市徐汇区***" in sr_chg["content"]
                assert "已修改完成" not in sr_chg["content"]

                async with factory() as session:
                    confs_chg = list(
                        (
                            await session.execute(
                                select(UserConfirmation)
                                .where(UserConfirmation.conversation_id == cid_chg)
                                .order_by(UserConfirmation.created_at.asc())
                            )
                        )
                        .scalars()
                        .all()
                    )
                    assert len(confs_chg) == 2
                    assert confs_chg[0].status == "invalidated"
                    assert confs_chg[1].status == "pending"
                    ord1 = (
                        await session.execute(select(Order).where(Order.order_id == "ORD-1001"))
                    ).scalar_one()
                    assert cipher.decrypt(ord1.shipping_address) == orig_addr_1001

                # (d) Explicit cancel/decline between Turn 3 and Turn 4 -> declined, no write
                conv_dec = await _create_conv(client, token_a)
                cid_dec = str(conv_dec["conversation_id"])
                await _prepare_turn1_to_turn3(client, token=token_a, conv_id=cid_dec, prefix="dec")

                s_dec, _raw, ev_dec = await _post_sse(
                    client,
                    token=token_a,
                    conversation_id=cid_dec,
                    client_message_id="dec-t4",
                    content="取消，不改了",
                )
                assert s_dec == 200
                sr_dec = _find_event(ev_dec, "safe_response")
                assert "已取消" in sr_dec["content"]

                async with factory() as session:
                    conf_dec = (
                        await session.execute(
                            select(UserConfirmation).where(
                                UserConfirmation.conversation_id == cid_dec
                            )
                        )
                    ).scalar_one()
                    assert conf_dec.status == "declined"
                    ord1 = (
                        await session.execute(select(Order).where(Order.order_id == "ORD-1001"))
                    ).scalar_one()
                    assert cipher.decrypt(ord1.shipping_address) == orig_addr_1001

                # (e) Lost lease between Turn 3 and Turn 4 -> aborts cleanly, no write, no final SSE
                conv_lease = await _create_conv(client, token_a)
                cid_lease = str(conv_lease["conversation_id"])
                tid_lease = str(conv_lease["thread_id"])
                await _prepare_turn1_to_turn3(
                    client, token=token_a, conv_id=cid_lease, prefix="lease"
                )

                # Wrap AddressChangeExecutionService to steal the lease right before execution
                real_exec_svc = AddressChangeExecutionService.from_settings(factory, test_settings)

                class _LeaseStealingExecService:
                    def __init__(self, inner: AddressChangeExecutionService) -> None:
                        self._inner = inner

                    async def list_pending_confirmations(self, **kwargs: Any) -> Any:
                        return await self._inner.list_pending_confirmations(**kwargs)

                    async def recover_committed_address_change(self, **kwargs: Any) -> Any:
                        return await self._inner.recover_committed_address_change(**kwargs)

                    async def execute_address_change(self, **kwargs: Any) -> Any:
                        await migration_db_session.execute(
                            text(
                                "UPDATE thread_execution_leases "
                                "SET lease_token = 'stolen-token' "
                                "WHERE thread_id = :tid"
                            ),
                            {"tid": tid_lease},
                        )
                        await migration_db_session.commit()
                        return await self._inner.execute_address_change(**kwargs)

                app.state.address_exec_service_factory = lambda _db, _st: _LeaseStealingExecService(
                    real_exec_svc
                )
                try:
                    s_ls, _raw_ls, ev_ls = await _post_sse(
                        client,
                        token=token_a,
                        conversation_id=cid_lease,
                        client_message_id="lease-t4",
                        content="再次明确确认",
                    )
                    assert s_ls == 200
                    ev_names = [name for name, _ in ev_ls]
                    assert "safe_response" not in ev_names
                    assert "done" not in ev_names
                finally:
                    app.state.address_exec_service_factory = None

                async with factory() as session:
                    conf_ls = (
                        await session.execute(
                            select(UserConfirmation).where(
                                UserConfirmation.conversation_id == cid_lease
                            )
                        )
                    ).scalar_one()
                    assert conf_ls.status == "pending"
                    ord1 = (
                        await session.execute(select(Order).where(Order.order_id == "ORD-1001"))
                    ).scalar_one()
                    assert cipher.decrypt(ord1.shipping_address) == orig_addr_1001
    finally:
        await _cleanup_all(migration_db_session)


async def test_presales_rag_interruption_citations_do_not_leak_into_address_turns(
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    migration_db_session: AsyncSession,
    isolated_qdrant_collection: QdrantCollectionManager,
) -> None:
    """Replace Turn 2 with a presales/RAG question -> citations must NOT leak to Turn 3 or 4."""
    await setup_checkpoint_tables(
        test_settings.sqlalchemy_migration_database_url,
        app_role=test_settings.db_app_role,
    )
    factory = create_session_factory(app_db_engine)
    cipher = AddressCipher.from_settings(test_settings)
    async with factory() as session:
        await seed_all_m1(session, cipher)
        await seed_m2_catalog_samples(session)
        await seed_m2_eval_samples(session)

    embedder = _DeterministicLocalEmbeddingProvider()
    reranker = _DeterministicMockReranker()
    await _publish_test_kb(isolated_qdrant_collection, embedder)
    retriever = HybridKnowledgeRetriever(
        collection_manager=isolated_qdrant_collection,
        embedding_provider=embedder,
        rerank_provider=reranker,
        rerank_score_threshold=0.35,
    )

    app = create_app(test_settings)
    app.state.llm_client_factory = lambda: MockLLMClient()
    app.state.knowledge_retriever_factory = lambda: retriever
    app.state.as_of_provider = lambda: 1796083150

    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                token_a = await _issue_token(client, "customer_a")
                conv = await _create_conv(client, token_a)
                conv_id = str(conv["conversation_id"])

                # Turn 1: Prepare ORD-1001
                s1, _r1, ev1 = await _post_sse(
                    client,
                    token=token_a,
                    conversation_id=conv_id,
                    client_message_id="rag-t1",
                    content=f"帮我把订单 ORD-1001 的收货地址改成{_RAW_ADDR_1}",
                )
                assert s1 == 200
                assert "citation" not in [e[0] for e in ev1]

                # Turn 2: Presales/RAG interruption returning citations
                s2, _r2, ev2 = await _post_sse(
                    client,
                    token=token_a,
                    conversation_id=conv_id,
                    client_message_id="rag-t2",
                    content="我的 Nova X1 Pro 充电时提示 E04，是什么原因？",
                )
                assert s2 == 200
                cit_ev = _find_event(ev2, "citation")
                assert len(cit_ev["citations"]) >= 1

                # Turn 3: "确认" after presales interruption -> reprompts, ZERO citations
                s3, _r3, ev3 = await _post_sse(
                    client,
                    token=token_a,
                    conversation_id=conv_id,
                    client_message_id="rag-t3",
                    content="确认",
                )
                assert s3 == 200
                assert [e[0] for e in ev3] == ["status", "safe_response", "done"]
                assert "ORD-1001" in _find_event(ev3, "safe_response")["content"]

                # Turn 4: Fresh confirmation -> updates ORD-1001, ZERO citations
                s4, _r4, ev4 = await _post_sse(
                    client,
                    token=token_a,
                    conversation_id=conv_id,
                    client_message_id="rag-t4",
                    content="再次明确确认",
                )
                assert s4 == 200
                assert [e[0] for e in ev4] == ["status", "safe_response", "done"]
                assert "已修改完成" in _find_event(ev4, "safe_response")["content"]

                async with factory() as session:
                    for cmid in ("rag-t1", "rag-t3", "rag-t4"):
                        amsg = (
                            await session.execute(
                                select(Message).where(
                                    Message.conversation_id == conv_id,
                                    Message.client_message_id == cmid,
                                    Message.role == "assistant",
                                )
                            )
                        ).scalar_one()
                        assert amsg.citations is None
                    t2_amsg = (
                        await session.execute(
                            select(Message).where(
                                Message.conversation_id == conv_id,
                                Message.client_message_id == "rag-t2",
                                Message.role == "assistant",
                            )
                        )
                    ).scalar_one()
                    assert t2_amsg.citations is not None and len(t2_amsg.citations) >= 1
    finally:
        await _cleanup_all(migration_db_session)


async def test_unfinished_turn_crash_recovery_after_preparation_and_after_execution(
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    migration_db_session: AsyncSession,
) -> None:
    """Recover unfinished turns cleanly after (a) preparation commit and (b) execution commit."""
    await setup_checkpoint_tables(
        test_settings.sqlalchemy_migration_database_url,
        app_role=test_settings.db_app_role,
    )
    factory = create_session_factory(app_db_engine)
    cipher = AddressCipher.from_settings(test_settings)
    async with factory() as session:
        await seed_all_m1(session, cipher)

    app = create_app(test_settings)
    mock_llm = MockLLMClient()
    app.state.llm_client_factory = lambda: mock_llm
    hmac_secret = test_settings.hmac_signing_secret.get_secret_value()
    principal_a = Principal(user_id="USER-A", role="customer", scope="demo-store")
    lease_mgr = ThreadLeaseManager(factory)
    prep_svc = AddressChangePreparationService.from_settings(factory, test_settings)
    exec_svc = AddressChangeExecutionService.from_settings(factory, test_settings)
    intake_svc = LocalAddressIntakeService.from_settings(test_settings)

    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                token_a = await _issue_token(client, "customer_a")

                # (a) Crash after preparation commit (user message running, confirmation pending,
                #     assistant message missing)
                conv_a = await _create_conv(client, token_a)
                cid_a = str(conv_a["conversation_id"])
                tid_a = str(conv_a["thread_id"])
                prep_cmid = "crash-prep-1"
                prep_raw = f"帮我把订单 ORD-1001 的收货地址改成{_RAW_ADDR_1}"
                prep_intake = intake_svc.parse_user_message(prep_raw)

                lease_a = await lease_mgr.acquire(tid_a, operation_type="chat")
                assert lease_a is not None
                try:
                    prep_dto = await prep_svc.prepare_confirmation(
                        principal=principal_a,
                        conversation_id=cid_a,
                        source_client_message_id=prep_cmid,
                        lease=lease_a,
                        order_id="ORD-1001",
                        intake=prep_intake,
                        trace_id="trace-crash-prep",
                    )
                    assert prep_dto.ok and prep_dto.confirmation_id is not None
                    orig_expires_at = prep_dto.expires_at
                finally:
                    await lease_mgr.release(lease_a)

                # Simulate crash: persist running user message WITHOUT assistant message
                async with factory() as session:
                    session.add(
                        Message(
                            message_id=f"msg_{uuid.uuid4().hex[:24]}",
                            conversation_id=cid_a,
                            role="user",
                            content=prep_intake.safe_outbound_text,
                            trace_id="trace-crash-prep",
                            idempotency_key=derive_turn_idempotency_key(
                                conversation_id=cid_a,
                                client_message_id=prep_cmid,
                                role="user",
                            ),
                            client_message_id=prep_cmid,
                            request_digest=compute_request_digest(prep_raw, hmac_secret),
                            turn_status="running",
                        )
                    )
                    await session.commit()

                llm_before_prep_recovery = mock_llm.call_count
                s_pr, _r_pr, ev_pr = await _post_sse(
                    client,
                    token=token_a,
                    conversation_id=cid_a,
                    client_message_id=prep_cmid,
                    content=prep_raw,
                )
                assert s_pr == 200
                sr_pr = _find_event(ev_pr, "safe_response")
                assert prep_dto.confirmation_id in sr_pr["content"]
                assert "上海市浦东新区***" in sr_pr["content"]
                assert mock_llm.call_count == llm_before_prep_recovery

                async with factory() as session:
                    confs_a = list(
                        (
                            await session.execute(
                                select(UserConfirmation).where(
                                    UserConfirmation.conversation_id == cid_a
                                )
                            )
                        )
                        .scalars()
                        .all()
                    )
                    assert len(confs_a) == 1
                    assert confs_a[0].expires_at == orig_expires_at

                # (b) Crash after execution commit (confirmation confirmed, order updated,
                #     assistant message missing; even if order changes later, recover ORIGINAL!)
                exec_cmid = "crash-exec-2"
                exec_raw = "确认"
                lease_a2 = await lease_mgr.acquire(tid_a, operation_type="chat")
                assert lease_a2 is not None
                try:
                    exec_dto = await exec_svc.execute_address_change(
                        principal=principal_a,
                        conversation_id=cid_a,
                        consumed_client_message_id=exec_cmid,
                        lease=lease_a2,
                        trace_id="trace-crash-exec",
                        confirmation_id=prep_dto.confirmation_id,
                    )
                    assert exec_dto.ok
                finally:
                    await lease_mgr.release(lease_a2)

                # Mutate order address AFTER committed execution to prove recovery does NOT read it
                await migration_db_session.execute(
                    text("UPDATE orders SET shipping_address = :addr WHERE order_id = 'ORD-1001'"),
                    {"addr": cipher.encrypt(_RAW_ADDR_2)},
                )
                await migration_db_session.commit()

                async with factory() as session:
                    session.add(
                        Message(
                            message_id=f"msg_{uuid.uuid4().hex[:24]}",
                            conversation_id=cid_a,
                            role="user",
                            content=exec_raw,
                            trace_id="trace-crash-exec",
                            idempotency_key=derive_turn_idempotency_key(
                                conversation_id=cid_a,
                                client_message_id=exec_cmid,
                                role="user",
                            ),
                            client_message_id=exec_cmid,
                            request_digest=compute_request_digest(exec_raw, hmac_secret),
                            turn_status="running",
                        )
                    )
                    await session.commit()

                llm_before_exec_recovery = mock_llm.call_count
                s_er, _r_er, ev_er = await _post_sse(
                    client,
                    token=token_a,
                    conversation_id=cid_a,
                    client_message_id=exec_cmid,
                    content=exec_raw,
                )
                assert s_er == 200
                sr_er = _find_event(ev_er, "safe_response")
                assert "已修改完成" in sr_er["content"]
                assert "上海市浦东新区***" in sr_er["content"]
                assert "上海市徐汇区" not in sr_er["content"]
                assert mock_llm.call_count == llm_before_exec_recovery

                async with factory() as session:
                    exec_audits = list(
                        (
                            await session.execute(
                                select(AuditLog).where(
                                    AuditLog.action == "address_change_executed",
                                    AuditLog.resource_id == "ORD-1001",
                                )
                            )
                        )
                        .scalars()
                        .all()
                    )
                    assert len(exec_audits) == 1
    finally:
        await _cleanup_all(migration_db_session)
