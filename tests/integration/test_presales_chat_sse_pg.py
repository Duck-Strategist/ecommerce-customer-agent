"""Real PG 16 + Qdrant SSE integration tests for M2 PR-06 presales chat & citation replay."""

from __future__ import annotations

import json
import math
import uuid
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ecommerce_customer_agent.api.app import create_app
from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.m2_catalog_seed import seed_m2_catalog_samples
from ecommerce_customer_agent.db.m2_eval_seed import seed_m2_eval_samples
from ecommerce_customer_agent.db.seed import seed_all_m1
from ecommerce_customer_agent.db.session import create_session_factory
from ecommerce_customer_agent.graph.checkpoint_schema import setup_checkpoint_tables
from ecommerce_customer_agent.graph.llm import MockLLMClient
from ecommerce_customer_agent.guardrails.output_guardrail import PUBLIC_CITATION_FIELDS
from ecommerce_customer_agent.rag.chunker import (
    MarkdownKnowledgeChunker,
    parse_and_validate_document,
)
from ecommerce_customer_agent.rag.collection import QdrantCollectionManager
from ecommerce_customer_agent.rag.indexer import KnowledgeIndexer
from ecommerce_customer_agent.rag.providers import RerankResult
from ecommerce_customer_agent.rag.publisher import KnowledgePublisher
from ecommerce_customer_agent.rag.retriever import HybridKnowledgeRetriever, RetrievalResult
from ecommerce_customer_agent.rag.sparse import SparseTokenEncoder, get_default_sparse_encoder
from tests.integration._db_cleanup import cleanup_m1_test_tables

KB_ROOT = Path("data/knowledge_base")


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


class _DeterministicLocalEmbeddingProvider:
    """Deterministic local 1024d embedding provider for Tier 1 Qdrant tests (zero cloud calls)."""

    def __init__(self, encoder: SparseTokenEncoder | None = None) -> None:
        self._encoder = encoder or get_default_sparse_encoder()

    @property
    def provider_name(self) -> str:
        return "dashscope"

    @property
    def model_name(self) -> str:
        return "qwen3.7-text-embedding-flash"

    @property
    def vector_dim(self) -> int:
        return 1024

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * 1024
            for tok in self._encoder.tokenize(text):
                idx = (zlib.crc32(tok.encode("utf-8")) & 0xFFFFFFFF) % 1024
                vec[idx] += 2.0
            cleaned = "".join(ch for ch in text.lower() if not ch.isspace())
            for i in range(len(cleaned) - 1):
                bg = cleaned[i : i + 2]
                idx = (zlib.crc32(f"b:{bg}".encode()) & 0xFFFFFFFF) % 1024
                vec[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 0:
                vec = [v / norm for v in vec]
            else:
                vec[0] = 1.0
            vectors.append(vec)
        return vectors

    async def aclose(self) -> None:
        return None


class _DeterministicMockReranker:
    """Deterministic lexical mock reranker guaranteeing scores above threshold for relevant hits."""

    def __init__(self, encoder: SparseTokenEncoder | None = None) -> None:
        self._encoder = encoder or get_default_sparse_encoder()

    @property
    def provider_name(self) -> str:
        return "dashscope"

    @property
    def model_name(self) -> str:
        return "qwen3.7-text-rerank"

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> list[RerankResult]:
        q_tokens = set(self._encoder.tokenize(query))
        results: list[RerankResult] = []
        for idx, doc in enumerate(documents):
            d_tokens = set(self._encoder.tokenize(doc))
            overlap = len(q_tokens & d_tokens) / max(1, len(q_tokens))
            score = round(min(0.99, 0.50 + 0.45 * overlap), 6)
            results.append(RerankResult(index=idx, score=score))
        results.sort(key=lambda r: (-r.score, r.index))
        return results[:top_n] if top_n is not None else results

    async def aclose(self) -> None:
        return None


class _CountingRetrieverWrapper:
    """Wraps a real HybridKnowledgeRetriever to count retrieval invocations."""

    def __init__(self, inner: HybridKnowledgeRetriever) -> None:
        self._inner = inner
        self.calls = 0

    async def retrieve(self, *args: Any, **kwargs: Any) -> RetrievalResult:
        self.calls += 1
        return await self._inner.retrieve(*args, **kwargs)


async def _publish_test_kb(
    collection_manager: QdrantCollectionManager,
    embedding_provider: _DeterministicLocalEmbeddingProvider,
) -> None:
    """Index & publish real synthetic KB documents (manual + versioned policy v1/v2)."""
    chunker = MarkdownKnowledgeChunker()
    indexer = KnowledgeIndexer(
        collection_manager=collection_manager,
        embedding_provider=embedding_provider,
    )
    publisher = KnowledgePublisher(
        collection_manager=collection_manager,
        now_fn=lambda: 1796083100,
        min_verification_lead_seconds=0,
    )

    def _load_kb(rel_path: str) -> Any:
        path = KB_ROOT / rel_path
        return parse_and_validate_document(
            path.read_text(encoding="utf-8"),
            source_path=rel_path,
        )

    # 1. Publish Nova X1 Pro manual v1
    pro_doc = _load_kb("products/nova_x1_pro_manual_v1.md")
    await indexer.ingest_draft(pro_doc)
    res_pro = await publisher.schedule_publish(
        document_id=pro_doc.metadata.document_id,
        new_version=pro_doc.metadata.version,
        switch_at=pro_doc.metadata.effective_from,
        expected_chunks=chunker.chunk_document(pro_doc),
        new_effective_to=pro_doc.metadata.effective_to,
        min_lead_seconds=0,
    )
    assert res_pro.outcome == "published"

    # 2. Publish Return/Exchange Policy v1, then schedule switch to v2 at T=1796083200
    pol_v1 = _load_kb("policies/return_policy_v1.md")
    await indexer.ingest_draft(pol_v1)
    res_v1 = await publisher.schedule_publish(
        document_id=pol_v1.metadata.document_id,
        new_version=pol_v1.metadata.version,
        switch_at=pol_v1.metadata.effective_from,
        expected_chunks=chunker.chunk_document(pol_v1),
        new_effective_to=pol_v1.metadata.effective_to,
        min_lead_seconds=0,
    )
    assert res_v1.outcome == "published"

    pol_v2 = _load_kb("policies/return_policy_v2.md")
    await indexer.ingest_draft(pol_v2)
    res_v2 = await publisher.schedule_publish(
        document_id=pol_v2.metadata.document_id,
        new_version=pol_v2.metadata.version,
        switch_at=1796083200,
        expected_chunks=chunker.chunk_document(pol_v2),
        new_effective_to=pol_v2.metadata.effective_to,
        min_lead_seconds=0,
    )
    assert res_v2.outcome == "published"


async def test_presales_sse_compare_rag_citations_version_switch_replay_and_m1_compat(
    test_settings: Settings,
    app_db_engine: AsyncEngine,
    migration_db_session: AsyncSession,
    isolated_qdrant_collection: QdrantCollectionManager,
) -> None:
    """End-to-end PG + Qdrant SSE presales chat, citation replay on version switch, M1 compat."""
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

    collection_manager = isolated_qdrant_collection
    embedder = _DeterministicLocalEmbeddingProvider()
    reranker = _DeterministicMockReranker()
    await _publish_test_kb(collection_manager, embedder)

    real_retriever = HybridKnowledgeRetriever(
        collection_manager=collection_manager,
        embedding_provider=embedder,
        rerank_provider=reranker,
        rerank_score_threshold=0.35,
    )
    counting_retriever = _CountingRetrieverWrapper(real_retriever)

    clock_state: dict[str, int] = {"as_of": 1798761601}
    llm_instances: list[MockLLMClient] = []

    def _llm_factory() -> MockLLMClient:
        inst = MockLLMClient()
        llm_instances.append(inst)
        return inst

    app = create_app(test_settings, configure_log=False)
    app.state.llm_client_factory = _llm_factory
    app.state.knowledge_retriever_factory = lambda: counting_retriever
    app.state.as_of_provider = lambda: clock_state["as_of"]

    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                token_a = await _issue_token(client, "customer_a")
                conv = await _create_conv(client, token_a)
                conv_id = conv["conversation_id"]

                # 1. Catalog compare over SSE (no citation event)
                resp_cmp = await client.post(
                    "/api/v1/chat/stream",
                    headers={"Authorization": f"Bearer {token_a}"},
                    json={
                        "conversation_id": conv_id,
                        "client_message_id": str(uuid.uuid4()),
                        "content": "Nova X1 Pro 和 Air 电池差多大？重量也列一下，没写的别猜。",
                    },
                )
                assert resp_cmp.status_code == 200
                cmp_events = _parse_sse(resp_cmp.text)
                assert [e[0] for e in cmp_events] == ["status", "safe_response", "done"]
                cmp_text = cmp_events[1][1]["content"]
                assert "5500 mAh" in cmp_text
                assert "5000 mAh" in cmp_text
                assert "178 g" in cmp_text
                assert "未标注" in cmp_text

                # 2. RAG troubleshooting with citations over SSE
                clock_state["as_of"] = 1798761601
                resp_rag = await client.post(
                    "/api/v1/chat/stream",
                    headers={"Authorization": f"Bearer {token_a}"},
                    json={
                        "conversation_id": conv_id,
                        "client_message_id": str(uuid.uuid4()),
                        "content": "我的 Nova X1 Pro 充电时提示 E04，是什么原因？",
                    },
                )
                assert resp_rag.status_code == 200
                rag_events = _parse_sse(resp_rag.text)
                assert [e[0] for e in rag_events] == [
                    "status",
                    "safe_response",
                    "citation",
                    "done",
                ]
                rag_citations = rag_events[2][1]["citations"]
                assert len(rag_citations) >= 1
                for cite in rag_citations:
                    assert set(cite.keys()) == set(PUBLIC_CITATION_FIELDS)
                    assert "rerank_score" not in cite
                    assert cite["document_id"] == "kb-prod-nova-x1-pro-manual"
                    assert cite["version"] == "2026.12.v1"

                # 3. Disconnect after commit at T-1 (v1), switch to T (v2), replay same cmid -> v1!
                clock_state["as_of"] = 1796083199  # T - 1: v1 is effective
                cmid_v1 = str(uuid.uuid4())
                policy_question = "新买的机器出现非人为性能故障，签收后多少天内能申请换货？"

                disconnected = {"fired": False}

                async def _disconnect_after_commit(_cid: str, _tid: str, _lease: Any) -> None:
                    if not disconnected["fired"]:
                        disconnected["fired"] = True
                        raise RuntimeError("simulated_transport_drop_after_commit")

                app.state.after_commit_hook = _disconnect_after_commit
                try:
                    dropped_resp = await client.post(
                        "/api/v1/chat/stream",
                        headers={"Authorization": f"Bearer {token_a}"},
                        json={
                            "conversation_id": conv_id,
                            "client_message_id": cmid_v1,
                            "content": policy_question,
                        },
                    )
                finally:
                    app.state.after_commit_hook = None
                assert disconnected["fired"] is True
                dropped_events = _parse_sse(dropped_resp.text)
                assert [e[0] for e in dropped_events] == ["status", "error"]

                # Inspect persisted history to capture original committed v1 message_id & citations
                hist_resp = await client.get(
                    f"/api/v1/conversations/{conv_id}/messages",
                    headers={"Authorization": f"Bearer {token_a}"},
                )
                assert hist_resp.status_code == 200
                hist_msgs = hist_resp.json()["messages"]
                committed_v1_msg = [m for m in hist_msgs if m["role"] == "assistant"][-1]
                orig_v1_message_id = committed_v1_msg["message_id"]
                orig_v1_content = committed_v1_msg["content"]
                orig_v1_citations = committed_v1_msg["citations"]
                assert orig_v1_citations
                assert all(c["version"] == "2026.06.v1" for c in orig_v1_citations)

                # Switch knowledge effective version clock to T (v2 is now effective in Qdrant)
                clock_state["as_of"] = 1796083200
                llm_count_before_replay = len(llm_instances)
                retriever_calls_before_replay = counting_retriever.calls

                # Retry with ORIGINAL client_message_id -> replays v1 (0 LLM / 0 retriever calls)
                replay_resp = await client.post(
                    "/api/v1/chat/stream",
                    headers={"Authorization": f"Bearer {token_a}"},
                    json={
                        "conversation_id": conv_id,
                        "client_message_id": cmid_v1,
                        "content": policy_question,
                    },
                )
                assert replay_resp.status_code == 200
                replay_events = _parse_sse(replay_resp.text)
                assert [e[0] for e in replay_events] == ["safe_response", "citation", "done"]
                assert replay_events[0][1]["message_id"] == orig_v1_message_id
                assert replay_events[0][1]["content"] == orig_v1_content
                assert replay_events[1][1]["citations"] == orig_v1_citations
                assert replay_events[2][1]["message_id"] == orig_v1_message_id
                assert len(llm_instances) == llm_count_before_replay
                assert counting_retriever.calls == retriever_calls_before_replay

                # Send NEW client_message_id at T -> retrieves NEWLY effective 2026.12.v2!
                cmid_v2 = str(uuid.uuid4())
                v2_resp = await client.post(
                    "/api/v1/chat/stream",
                    headers={"Authorization": f"Bearer {token_a}"},
                    json={
                        "conversation_id": conv_id,
                        "client_message_id": cmid_v2,
                        "content": policy_question,
                    },
                )
                assert v2_resp.status_code == 200
                v2_events = _parse_sse(v2_resp.text)
                assert [e[0] for e in v2_events] == ["status", "safe_response", "citation", "done"]
                v2_citations = v2_events[2][1]["citations"]
                assert v2_citations
                assert all(c["version"] == "2026.12.v2" for c in v2_citations)
                assert v2_events[0 + 1][1]["message_id"] != orig_v1_message_id
                assert counting_retriever.calls == retriever_calls_before_replay + 1

                # 4. Citation-less M1 order lookup preserves exact M1 SSE sequence (no citation)
                cmid_order = str(uuid.uuid4())
                order_resp = await client.post(
                    "/api/v1/chat/stream",
                    headers={"Authorization": f"Bearer {token_a}"},
                    json={
                        "conversation_id": conv_id,
                        "client_message_id": cmid_order,
                        "content": "查一下 ORD-1001",
                    },
                )
                assert order_resp.status_code == 200
                order_events = _parse_sse(order_resp.text)
                assert [e[0] for e in order_events] == ["status", "safe_response", "done"]
                assert "ORD-1001" in order_events[1][1]["content"]

                order_replay = await client.post(
                    "/api/v1/chat/stream",
                    headers={"Authorization": f"Bearer {token_a}"},
                    json={
                        "conversation_id": conv_id,
                        "client_message_id": cmid_order,
                        "content": "查一下 ORD-1001",
                    },
                )
                assert order_replay.status_code == 200
                assert [e[0] for e in _parse_sse(order_replay.text)] == ["safe_response", "done"]
    finally:
        await cleanup_m1_test_tables(migration_db_session)
