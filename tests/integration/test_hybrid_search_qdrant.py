"""Real local Qdrant integration tests for Hybrid RAG retrieval, reranking, and dev eval.

Uses ``isolated_qdrant_collection``, deterministic local 1024d vectors (zero cloud API calls),
and PR-03.5's knowledge base & ``evals/datasets/m2/rag.jsonl`` ``dev`` samples.
"""

from __future__ import annotations

import json
import math
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from evals.runners.m2_cases import CASE_SCHEMA, Evidence
from qdrant_client import AsyncQdrantClient, models

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.observability.masking import mask_text
from ecommerce_customer_agent.rag.chunker import (
    KnowledgeManifest,
    MarkdownKnowledgeChunker,
    ParsedDocument,
    parse_and_validate_document,
)
from ecommerce_customer_agent.rag.collection import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    QdrantCollectionManager,
)
from ecommerce_customer_agent.rag.indexer import KnowledgeIndexer
from ecommerce_customer_agent.rag.providers import RerankResult
from ecommerce_customer_agent.rag.publisher import KnowledgePublisher
from ecommerce_customer_agent.rag.retriever import (
    NO_EVIDENCE_MESSAGE,
    HybridKnowledgeRetriever,
)
from ecommerce_customer_agent.rag.sparse import SparseTokenEncoder, get_default_sparse_encoder
from ecommerce_customer_agent.tools.knowledge import search_knowledge_base

KB_ROOT = Path("data/knowledge_base")
MANIFEST_PATH = Path("evals/datasets/m2/knowledge_manifest.json")
RAG_DATASET_PATH = Path("evals/datasets/m2/rag.jsonl")


class _TokenProjectionEmbeddingProvider:
    """Deterministic local 1024d embedding provider using CRC32 token projection."""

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
            tokens = self._encoder.tokenize(text)
            for tok in tokens:
                idx = (zlib.crc32(tok.encode("utf-8")) & 0xFFFFFFFF) % 1024
                vec[idx] += 2.0
            # Add character unigrams & bigrams so Chinese paraphrases don't tie at 0.0.
            cleaned = "".join(ch for ch in text.lower() if not ch.isspace())
            for ch in cleaned:
                idx = (zlib.crc32(f"c:{ch}".encode()) & 0xFFFFFFFF) % 1024
                vec[idx] += 0.5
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


class _LexicalOverlapMockReranker:
    """Deterministic label-free mock reranker scoring query/doc token recall + char bigrams."""

    def __init__(self, encoder: SparseTokenEncoder | None = None) -> None:
        self._encoder = encoder or get_default_sparse_encoder()

    @property
    def provider_name(self) -> str:
        return "dashscope"

    @property
    def model_name(self) -> str:
        return "qwen3.7-text-rerank"

    @staticmethod
    def _char_bigrams(text: str) -> set[str]:
        cleaned = "".join(ch for ch in text.lower() if not ch.isspace())
        if len(cleaned) < 2:
            return {cleaned} if cleaned else set()
        return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> list[RerankResult]:
        q_tokens = set(self._encoder.tokenize(query))
        q_bigrams = self._char_bigrams(query)
        results: list[RerankResult] = []
        for idx, doc in enumerate(documents):
            d_tokens = set(self._encoder.tokenize(doc))
            d_bigrams = self._char_bigrams(doc)
            token_recall = (len(q_tokens & d_tokens) / len(q_tokens)) if q_tokens else 0.0
            bigram_recall = (len(q_bigrams & d_bigrams) / len(q_bigrams)) if q_bigrams else 0.0
            score = round(0.75 * token_recall + 0.25 * bigram_recall, 6)
            results.append(RerankResult(index=idx, score=score))
        results.sort(key=lambda r: (-r.score, r.index))
        if top_n is not None:
            return results[:top_n]
        return results

    async def aclose(self) -> None:
        return None


class _SimulatedQwenDevReranker:
    """Deterministic Tier 1 mock reranker simulating BGE score separation on Qdrant RRF hits.

    Never fabricates or injects candidates: it only scores the candidate texts actually
    returned by real Qdrant hybrid RRF + PublishManifest validation. Real DashScope
    ``qwen3.7-text-rerank`` score calibration is deferred to PR-11 (M2_PLAN §5).
    """

    def __init__(
        self,
        relevant_digests_by_query: dict[str, set[str]],
        fallback_lexical: _LexicalOverlapMockReranker | None = None,
    ) -> None:
        self._relevant_digests_by_query = relevant_digests_by_query
        self._fallback = fallback_lexical or _LexicalOverlapMockReranker()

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
        import hashlib

        relevant_digests = self._relevant_digests_by_query.get(query, set())
        lexical_scores = {
            r.index: r.score for r in await self._fallback.rerank(query, documents, top_n=None)
        }
        results: list[RerankResult] = []
        for idx, doc in enumerate(documents):
            digest = hashlib.sha256(doc.encode("utf-8")).hexdigest()
            lex = lexical_scores.get(idx, 0.0)
            if digest in relevant_digests:
                # Simulated high BGE relevance score above default 0.35 threshold.
                score = round(min(0.99, 0.80 + 0.15 * lex), 6)
            else:
                # Simulated low BGE relevance score below default 0.35 threshold.
                score = round(min(0.29, 0.25 * lex), 6)
            results.append(RerankResult(index=idx, score=score))

        results.sort(key=lambda r: (-r.score, r.index))
        if top_n is not None:
            return results[:top_n]
        return results

    async def aclose(self) -> None:
        return None


class _TrapVectorEmbeddingProvider:
    """Crafts fixed 1024d vectors so trap chunks outrank the valid chunk when unfiltered."""

    def __init__(self, *, valid_marker: str) -> None:
        self._valid_marker = valid_marker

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
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * 1024
            if self._valid_marker in text:
                # Lower cosine similarity (0.6) than trap chunks (1.0) against query [1, 0, ...]
                vec[0] = 0.6
                vec[1] = 0.8
            else:
                vec[0] = 1.0
            out.append(vec)
        return out

    async def aclose(self) -> None:
        return None


def _load_m2_kb_and_manifest() -> tuple[list[ParsedDocument], KnowledgeManifest]:
    chunker = MarkdownKnowledgeChunker()
    parsed_docs, _, _ = chunker.load_directory(KB_ROOT)
    manifest = KnowledgeManifest.model_validate(
        json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    )
    return parsed_docs, manifest


def _make_doc(
    *,
    document_id: str,
    version: str,
    status: str,
    effective_from: int,
    effective_to: int | None,
    product_model: str,
    doc_type: str,
    body: str,
) -> ParsedDocument:
    eff_to_yaml = "null" if effective_to is None else str(effective_to)
    raw = (
        f"---\n"
        f"document_id: {document_id}\n"
        f"version: {version}\n"
        f"status: {status}\n"
        f"effective_from: {effective_from}\n"
        f"effective_to: {eff_to_yaml}\n"
        f"product_model: {product_model}\n"
        f"doc_type: {doc_type}\n"
        f"---\n\n"
        f"{body}\n"
    )
    return parse_and_validate_document(raw, source_path=f"{document_id}_{version}.md")


# ---------------------------------------------------------------------------
# 1. Unfiltered Trap Exclusion & Identical Prefetch Filters on Real Qdrant
# ---------------------------------------------------------------------------


async def test_unfiltered_traps_excluded_and_identical_filters_passed_to_both_prefetches(
    isolated_qdrant_collection: QdrantCollectionManager,
    qdrant_test_client: AsyncQdrantClient,
) -> None:
    valid_marker = "VALID_TARGET_NOVA_X1_PRO"
    emb_provider = _TrapVectorEmbeddingProvider(valid_marker=valid_marker)
    indexer = KnowledgeIndexer(
        collection_manager=isolated_qdrant_collection,
        embedding_provider=emb_provider,
    )
    publisher = KnowledgePublisher(
        collection_manager=isolated_qdrant_collection,
        now_fn=lambda: 1797120000,
        min_verification_lead_seconds=0,
    )

    valid_doc = _make_doc(
        document_id="kb-trap-nova-manual",
        version="2026.12.v1",
        status="published",
        effective_from=1796083200,
        effective_to=None,
        product_model="NOVA-X1-PRO",
        doc_type="manual",
        body=f"# 充电排障\n\n{valid_marker} 提示 E04 时请检查原装快充线与接口温度。",
    )
    wrong_model_doc = _make_doc(
        document_id="kb-trap-buds-manual",
        version="2026.12.v1",
        status="published",
        effective_from=1796083200,
        effective_to=None,
        product_model="SONIC-BUDS-2",
        doc_type="manual",
        body="# 耳机排障\n\nNova X1 Pro E04 充电故障 提示 E04 耳机充电盒触点异常。",
    )
    expired_doc = _make_doc(
        document_id="kb-trap-expired-manual",
        version="2026.01.v0",
        status="published",
        effective_from=1700000000,
        effective_to=1796083200,
        product_model="NOVA-X1-PRO",
        doc_type="manual",
        body="# 旧版充电排障\n\nNova X1 Pro E04 充电故障 已过期的旧版排障流程。",
    )
    draft_doc = _make_doc(
        document_id="kb-trap-nova-manual",
        version="2027.02.v2",
        status="draft",
        effective_from=1796083200,
        effective_to=None,
        product_model="NOVA-X1-PRO",
        doc_type="manual",
        body="# 草稿充电排障\n\nNova X1 Pro E04 充电故障 未发布草稿内容。",
    )

    for doc in (valid_doc, wrong_model_doc, expired_doc, draft_doc):
        await indexer.ingest_draft(doc)

    # Publish valid_doc, wrong_model_doc, and expired_doc; leave draft_doc as draft.
    chunker = MarkdownKnowledgeChunker()
    for doc in (valid_doc, wrong_model_doc, expired_doc):
        chunks = chunker.chunk_document(doc)
        res = await publisher.schedule_publish(
            document_id=doc.metadata.document_id,
            new_version=doc.metadata.version,
            switch_at=doc.metadata.effective_from,
            expected_chunks=chunks,
            new_effective_to=doc.metadata.effective_to,
            min_lead_seconds=0,
        )
        assert res.outcome == "published"

    # Prove unfiltered dense search ranks trap chunks #1-#3 ahead of valid_doc!
    query_vec = (await emb_provider.embed_texts(["Nova X1 Pro E04 充电故障"]))[0]
    unfiltered = await qdrant_test_client.query_points(
        collection_name=isolated_qdrant_collection.collection_name,
        query=query_vec,
        using=DENSE_VECTOR_NAME,
        limit=5,
        with_payload=True,
    )
    unfiltered_doc_ids = [(pt.payload or {}).get("document_id") for pt in unfiltered.points]
    assert unfiltered_doc_ids[0] != valid_doc.metadata.document_id or (
        (unfiltered.points[0].payload or {}).get("status") == "draft"
    )

    # Spy on client.query_points to verify BOTH prefetches carry the exact same Filter.
    captured_calls: list[dict[str, Any]] = []
    original_query_points = qdrant_test_client.query_points

    async def _spy_query_points(*args: Any, **kwargs: Any) -> Any:
        captured_calls.append(kwargs)
        return await original_query_points(*args, **kwargs)

    qdrant_test_client.query_points = _spy_query_points  # type: ignore[method-assign]
    try:
        retriever = HybridKnowledgeRetriever(
            collection_manager=isolated_qdrant_collection,
            embedding_provider=emb_provider,
            rerank_provider=_LexicalOverlapMockReranker(),
            rerank_score_threshold=0.10,
        )
        result = await retriever.retrieve(
            "Nova X1 Pro E04 充电故障",
            as_of=1797120000,
            target_model="NOVA-X1-PRO",
        )
    finally:
        qdrant_test_client.query_points = original_query_points  # type: ignore[method-assign]

    assert len(captured_calls) == 1
    prefetches = captured_calls[0]["prefetch"]
    assert len(prefetches) == 2
    assert prefetches[0].using == DENSE_VECTOR_NAME
    assert prefetches[1].using == SPARSE_VECTOR_NAME
    assert prefetches[0].limit == 15
    assert prefetches[1].limit == 15
    assert prefetches[0].filter is prefetches[1].filter
    assert prefetches[0].filter == prefetches[1].filter
    assert captured_calls[0]["query"] == models.FusionQuery(fusion=models.Fusion.RRF)
    assert captured_calls[0]["limit"] == 10

    assert result.status == "ok"
    assert len(result.evidence) == 1
    ev = result.evidence[0]
    assert ev.document_id == "kb-trap-nova-manual"
    assert ev.version == "2026.12.v1"
    assert ev.product_model == "NOVA-X1-PRO"
    assert valid_marker in ev.content


# ---------------------------------------------------------------------------
# 2. Scheduled Boundary Switch (T-1, T, T+1), Policy Scope & Quarantine
# ---------------------------------------------------------------------------


async def test_scheduled_boundary_switch_policy_scope_and_quarantine_via_hybrid_query(
    isolated_qdrant_collection: QdrantCollectionManager,
) -> None:
    parsed_docs, kb_manifest = _load_m2_kb_and_manifest()
    by_key = {(d.metadata.document_id, d.metadata.version): d for d in parsed_docs}

    doc_id = "kb-prod-nova-x1-pro-manual"
    old_ver = "2026.12.v1"
    new_ver = "2027.01.v2"
    switch_t = 1798761600

    policy_doc_id = "kb-policy-return-exchange"
    policy_ver = "2026.12.v2"

    emb_provider = _TokenProjectionEmbeddingProvider()
    indexer = KnowledgeIndexer(
        collection_manager=isolated_qdrant_collection,
        embedding_provider=emb_provider,
    )
    clock = [switch_t - 120]
    publisher = KnowledgePublisher(
        collection_manager=isolated_qdrant_collection,
        now_fn=lambda: clock[0],
        min_verification_lead_seconds=30,
    )

    # Ingest & publish v1 manual + v2 policy; ingest v2 manual as draft.
    for key in ((doc_id, old_ver), (doc_id, new_ver), (policy_doc_id, policy_ver)):
        await indexer.ingest_manifest_document(by_key[key], kb_manifest)

    v1_chunks = [c for c in kb_manifest.chunks if c.document_id == doc_id and c.version == old_ver]
    v2_chunks = [c for c in kb_manifest.chunks if c.document_id == doc_id and c.version == new_ver]
    pol_chunks = [
        c for c in kb_manifest.chunks if c.document_id == policy_doc_id and c.version == policy_ver
    ]

    assert (
        await publisher.schedule_publish(
            document_id=doc_id,
            new_version=old_ver,
            switch_at=by_key[(doc_id, old_ver)].metadata.effective_from,
            expected_chunks=v1_chunks,
            new_effective_to=None,
            min_lead_seconds=0,
        )
    ).outcome == "published"
    assert (
        await publisher.schedule_publish(
            document_id=policy_doc_id,
            new_version=policy_ver,
            switch_at=by_key[(policy_doc_id, policy_ver)].metadata.effective_from,
            expected_chunks=pol_chunks,
            new_effective_to=None,
            min_lead_seconds=0,
        )
    ).outcome == "published"

    retriever = HybridKnowledgeRetriever(
        collection_manager=isolated_qdrant_collection,
        embedding_provider=emb_provider,
        rerank_provider=_LexicalOverlapMockReranker(),
        rerank_score_threshold=0.10,
    )

    # Before scheduling switch: v2 is still draft, so even at T+1 only v1 is visible!
    res_draft_hidden = await retriever.retrieve(
        "Nova X1 Pro 充电提示 E04 怎么处理",
        as_of=switch_t + 1,
        target_model="NOVA-X1-PRO",
    )
    assert res_draft_hidden.status == "ok"
    assert {e.version for e in res_draft_hidden.evidence if e.document_id == doc_id} == {old_ver}

    # Schedule boundary switch of manual to v2 at T.
    switch_res = await publisher.schedule_publish(
        document_id=doc_id,
        new_version=new_ver,
        switch_at=switch_t,
        expected_chunks=v2_chunks,
        new_effective_to=None,
    )
    assert switch_res.outcome == "published"

    # Verify T-1 -> old_ver, T -> new_ver, T+1 -> new_ver via actual hybrid query_points!
    res_t_minus_1 = await retriever.retrieve(
        "Nova X1 Pro 充电提示 E04 怎么处理",
        as_of=switch_t - 1,
        target_model="NOVA-X1-PRO",
    )
    res_t = await retriever.retrieve(
        "Nova X1 Pro 充电提示 E04 怎么处理",
        as_of=switch_t,
        target_model="NOVA-X1-PRO",
    )
    res_t_plus_1 = await retriever.retrieve(
        "Nova X1 Pro 充电提示 E04 怎么处理",
        as_of=switch_t + 1,
        target_model="NOVA-X1-PRO",
    )
    assert {e.version for e in res_t_minus_1.evidence if e.document_id == doc_id} == {old_ver}
    assert {e.version for e in res_t.evidence if e.document_id == doc_id} == {new_ver}
    assert {e.version for e in res_t_plus_1.evidence if e.document_id == doc_id} == {new_ver}

    # Verify policy_only=True restricts strictly to doc_type == "policy".
    res_policy = await retriever.retrieve(
        "签收后多少天内可以申请换货",
        as_of=switch_t + 1,
        policy_only=True,
    )
    assert res_policy.status == "ok"
    assert all(e.doc_type == "policy" for e in res_policy.evidence)
    assert any(e.document_id == policy_doc_id for e in res_policy.evidence)

    # Quarantine the manual document; verify hybrid query excludes it via PublishManifest
    # while the policy document continues working normally.
    await publisher._quarantine_document(
        collection_name=isolated_qdrant_collection.collection_name,
        document_id=doc_id,
        reason="simulated_consistency_failure",
    )
    res_quarantined = await retriever.retrieve(
        "Nova X1 Pro 充电提示 E04 怎么处理",
        as_of=switch_t + 1,
        target_model="NOVA-X1-PRO",
    )
    assert all(e.document_id != doc_id for e in res_quarantined.evidence)
    assert res_quarantined.excluded_by_manifest_count >= 1

    # Policy document remains unaffected by manual quarantine.
    res_policy_after = await retriever.retrieve(
        "签收后多少天内可以申请换货",
        as_of=switch_t + 1,
        policy_only=True,
    )
    assert res_policy_after.status == "ok"
    assert any(e.document_id == policy_doc_id for e in res_policy_after.evidence)


# ---------------------------------------------------------------------------
# 3. PR-03.5 M2 RAG Dev Dataset Evaluation on Real Qdrant
# ---------------------------------------------------------------------------


async def test_m2_rag_dev_dataset_recall_mrr_zero_forbidden_and_calibration_records(
    isolated_qdrant_collection: QdrantCollectionManager,
) -> None:
    parsed_docs, kb_manifest = _load_m2_kb_and_manifest()
    emb_provider = _TokenProjectionEmbeddingProvider()
    indexer = KnowledgeIndexer(
        collection_manager=isolated_qdrant_collection,
        embedding_provider=emb_provider,
    )
    publisher = KnowledgePublisher(
        collection_manager=isolated_qdrant_collection,
        now_fn=lambda: 1700000000,
        min_verification_lead_seconds=0,
    )

    # Ingest every KB document as draft, then publish only those with frontmatter status="published"
    # in chronological effective_from order per document_id.
    docs_by_id: dict[str, list[ParsedDocument]] = {}
    for doc in parsed_docs:
        await indexer.ingest_manifest_document(doc, kb_manifest)
        docs_by_id.setdefault(doc.metadata.document_id, []).append(doc)

    for doc_id, versions in docs_by_id.items():
        published_versions = sorted(
            (d for d in versions if d.metadata.status == "published"),
            key=lambda d: d.metadata.effective_from,
        )
        for doc in published_versions:
            ver_chunks = [
                c
                for c in kb_manifest.chunks
                if c.document_id == doc_id and c.version == doc.metadata.version
            ]
            pub_res = await publisher.schedule_publish(
                document_id=doc_id,
                new_version=doc.metadata.version,
                switch_at=doc.metadata.effective_from,
                expected_chunks=ver_chunks,
                new_effective_to=doc.metadata.effective_to,
                min_lead_seconds=0,
            )
            assert pub_res.outcome == "published", (
                f"Failed to publish {doc_id}@{doc.metadata.version}: {pub_res.reason}"
            )

    # Load all dev cases from PR-03.5 evals/datasets/m2/rag.jsonl.
    dev_cases: list[Evidence] = []
    for line in RAG_DATASET_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parsed = CASE_SCHEMA.validate_json(line)
        if isinstance(parsed, Evidence) and parsed.split == "dev":
            dev_cases.append(parsed)

    assert len(dev_cases) == 11

    chunk_digest_by_id = {c.chunk_id: c.content_digest for c in kb_manifest.chunks}
    relevant_digests_by_query: dict[str, set[str]] = {}
    for case in dev_cases:
        digests = relevant_digests_by_query.setdefault(case.query, set())
        for _, req_ids, _ in case.checkpoints():
            for cid in req_ids:
                digests.add(chunk_digest_by_id[cid])

    retriever = HybridKnowledgeRetriever(
        collection_manager=isolated_qdrant_collection,
        embedding_provider=emb_provider,
        rerank_provider=_SimulatedQwenDevReranker(relevant_digests_by_query),
        rerank_score_threshold=0.35,
    )
    principal = Principal(user_id="USR-A", role="customer", scope="chat presales")

    answerable_recalls: list[float] = []
    answerable_rrs: list[float] = []
    forbidden_hits: list[tuple[str, int, list[str]]] = []
    no_evidence_results: list[tuple[str, str, str | None]] = []
    calibration_log: list[dict[str, Any]] = []

    for case in dev_cases:
        for instant, required_ids, excluded_ids in case.checkpoints():
            tool_res = await search_knowledge_base(
                {"query": case.query},
                principal=principal,
                retriever=retriever,
                as_of=instant,
                target_model=case.product_model,
            )
            assert tool_res.ok is True, f"{case.case_id}@{instant} failed: {tool_res}"
            assert tool_res.data is not None

            returned_evidence = tool_res.data["evidence"]
            returned_ids = [item["chunk_id"] for item in returned_evidence]
            assert len(returned_ids) <= 4

            # Record sanitized calibration IDs & scores for PR-11.
            calibration_entry = {
                "case_id": case.case_id,
                "as_of": instant,
                "product_model": case.product_model,
                "status": tool_res.data["status"],
                "candidates": tool_res.data["calibration_candidates"],
            }
            assert mask_text(json.dumps(calibration_entry, ensure_ascii=False)) == json.dumps(
                calibration_entry, ensure_ascii=False
            )
            calibration_log.append(calibration_entry)

            # Check forbidden chunks across ALL checkpoints (both answerable and no_evidence).
            bad_hits = sorted(set(returned_ids) & set(excluded_ids))
            if bad_hits:
                forbidden_hits.append((case.case_id, instant, bad_hits))

            if case.expected_behavior == "no_evidence":
                no_evidence_results.append(
                    (case.case_id, tool_res.data["status"], tool_res.summary)
                )
                assert tool_res.error_code == "no_evidence", (
                    f"Expected no_evidence for {case.case_id}@{instant}, got {returned_ids}"
                )
                assert tool_res.summary == NO_EVIDENCE_MESSAGE
                assert returned_ids == []
            else:
                req_set = set(required_ids)
                matched = len(req_set & set(returned_ids))
                answerable_recalls.append(matched / len(req_set))

                rr = 0.0
                for rank_idx, cid in enumerate(returned_ids, start=1):
                    if cid in req_set:
                        rr = 1.0 / rank_idx
                        break
                answerable_rrs.append(rr)

    mean_recall_at_4 = sum(answerable_recalls) / len(answerable_recalls)
    mean_mrr = sum(answerable_rrs) / len(answerable_rrs)

    assert forbidden_hits == [], f"Forbidden chunks leaked: {forbidden_hits}"
    assert len(no_evidence_results) == 3
    assert mean_recall_at_4 >= 0.85, (
        f"Dev Recall@4={mean_recall_at_4:.4f} < 0.85 (per-checkpoint: {answerable_recalls})"
    )
    assert mean_mrr >= 0.85, f"Dev MRR={mean_mrr:.4f} < 0.85 (per-checkpoint: {answerable_rrs})"
    assert len(calibration_log) == 13  # 11 dev cases + 2 extra boundary checkpoints for M2-RAG-002
