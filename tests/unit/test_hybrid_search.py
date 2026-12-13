"""Unit tests for RAG filters, rerank wrapper, retriever failure semantics, and tool security."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import pytest
from qdrant_client import models

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.observability.masking import REDACTED, mask_value
from ecommerce_customer_agent.rag.collection import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    QdrantCollectionManager,
    VectorSpaceBinding,
)
from ecommerce_customer_agent.rag.filters import (
    build_knowledge_filter,
    normalize_product_model,
    validate_as_of,
)
from ecommerce_customer_agent.rag.providers import (
    RAGProviderHTTPError,
    RAGProviderTimeoutError,
    RerankResult,
)
from ecommerce_customer_agent.rag.publisher import (
    InMemoryPublishManifestStore,
    PublishManifest,
    VerifiedVersionRecord,
)
from ecommerce_customer_agent.rag.rerank import (
    KnowledgeReranker,
    RerankUnavailableError,
)
from ecommerce_customer_agent.rag.retriever import (
    NO_EVIDENCE_MESSAGE,
    HybridKnowledgeRetriever,
    RetrievalUnavailableError,
)
from ecommerce_customer_agent.tools.knowledge import search_knowledge_base

# ---------------------------------------------------------------------------
# Helpers & Fakes
# ---------------------------------------------------------------------------


def _customer_principal(user_id: str = "USR-A") -> Principal:
    return Principal(user_id=user_id, role="customer", scope="chat presales")


def _reviewer_principal(user_id: str = "REV-1") -> Principal:
    return Principal(user_id=user_id, role="reviewer", scope="approvals")


@dataclass(frozen=True)
class _FakeCandidate:
    chunk_id: str
    text: str


class _StaticRerankProvider:
    def __init__(
        self,
        results: Any = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self._results = results
        self._error = error
        self.calls: list[tuple[str, list[str], int | None]] = []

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
        self.calls.append((query, list(documents), top_n))
        if self._error is not None:
            raise self._error
        return cast(list[RerankResult], self._results)

    async def aclose(self) -> None:
        return None


class _ConstantEmbeddingProvider:
    def __init__(self, *, dim: int = 1024, error: Exception | None = None) -> None:
        self._dim = dim
        self._error = error
        self.calls: list[list[str]] = []

    @property
    def provider_name(self) -> str:
        return "dashscope"

    @property
    def model_name(self) -> str:
        return "qwen3.7-text-embedding-flash"

    @property
    def vector_dim(self) -> int:
        return self._dim

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self._error is not None:
            raise self._error
        return [[0.1] * self._dim for _ in texts]

    async def aclose(self) -> None:
        return None


class _FakeQueryResponse:
    def __init__(self, points: list[models.ScoredPoint]) -> None:
        self.points = points


class _FakeQdrantClient:
    def __init__(self, points: list[models.ScoredPoint] | None = None) -> None:
        self._points = points or []
        self.query_calls: list[dict[str, Any]] = []

    async def query_points(self, **kwargs: Any) -> _FakeQueryResponse:
        self.query_calls.append(kwargs)
        return _FakeQueryResponse(self._points)


class _StubCollectionManager(QdrantCollectionManager):
    def __init__(self, fake_client: _FakeQdrantClient) -> None:
        binding = VectorSpaceBinding(
            embedding_provider="dashscope",
            embedding_model="qwen3.7-text-embedding-flash",
            vector_dim=1024,
            sparse_encoder_version="zh-3c-crc32-v1",
        )
        super().__init__(
            fake_client,  # type: ignore[arg-type]
            binding,
            collection_name="eca_kb_unit_test",
        )
        self.verify_read_calls: int = 0

    async def verify_before_read(self, collection_name: str | None = None) -> None:
        self.verify_read_calls += 1


def _make_scored_point(
    *,
    point_id: str,
    chunk_id: str,
    document_id: str = "kb-prod-nova-x1-pro-manual",
    version: str = "2026.12.v1",
    product_model: str = "NOVA-X1-PRO",
    doc_type: str = "manual",
    content: str = "E04 充电异常排查步骤",
    content_digest: str = "digest-1",
    effective_from: int = 1796083200,
    effective_to: int | None = None,
    score: float = 0.5,
) -> models.ScoredPoint:
    return models.ScoredPoint(
        id=point_id,
        version=1,
        score=score,
        payload={
            "document_id": document_id,
            "version": version,
            "status": "published",
            "effective_from": effective_from,
            "effective_to": effective_to,
            "product_model": product_model,
            "doc_type": doc_type,
            "section_title": "充电故障",
            "section_path": "手册 > 充电故障",
            "chunk_id": chunk_id,
            "chunk_index": 0,
            "content": content,
            "content_digest": content_digest,
        },
    )


def _make_manifest_for_points(points: list[models.ScoredPoint]) -> PublishManifest:
    manifest = PublishManifest(updated_at=1797120000)
    by_doc_ver: dict[tuple[str, str], list[models.ScoredPoint]] = {}
    for pt in points:
        p = pt.payload or {}
        by_doc_ver.setdefault((str(p["document_id"]), str(p["version"])), []).append(pt)
    for (doc_id, ver), pts in by_doc_ver.items():
        first = pts[0].payload or {}
        state = manifest.get_or_create_document(doc_id)
        state.verified_versions[ver] = VerifiedVersionRecord(
            document_id=doc_id,
            version=ver,
            status="published",
            effective_from=int(first["effective_from"]),
            effective_to=first["effective_to"],
            product_model=str(first["product_model"]),
            doc_type=first["doc_type"],
            chunk_ids=[str((pt.payload or {})["chunk_id"]) for pt in pts],
            point_ids=[str(pt.id) for pt in pts],
            content_digests={str(pt.id): str((pt.payload or {})["content_digest"]) for pt in pts},
            verified_at=1797120000,
        )
    return manifest


# ---------------------------------------------------------------------------
# 1. Filter Builder Unit Tests
# ---------------------------------------------------------------------------


def test_filter_builder_core_validity_and_half_open_bounds() -> None:
    as_of = 1798761600
    spec, qfilter = build_knowledge_filter(as_of=as_of)

    assert spec.as_of == as_of
    assert spec.target_model is None
    assert spec.doc_type is None
    assert isinstance(qfilter.must, list)
    assert len(qfilter.must) == 3

    # 1) status == "published"
    status_cond = qfilter.must[0]
    assert isinstance(status_cond, models.FieldCondition)
    assert status_cond.key == "status"
    assert isinstance(status_cond.match, models.MatchValue)
    assert status_cond.match.value == "published"

    # 2) effective_from <= as_of
    from_cond = qfilter.must[1]
    assert isinstance(from_cond, models.FieldCondition)
    assert from_cond.key == "effective_from"
    assert isinstance(from_cond.range, models.Range)
    assert from_cond.range.lte == as_of

    # 3) (effective_to IS NULL/absent OR effective_to > as_of)
    to_filter = qfilter.must[2]
    assert isinstance(to_filter, models.Filter)
    assert isinstance(to_filter.should, list)
    assert len(to_filter.should) == 3

    null_cond, empty_cond, gt_cond = to_filter.should
    assert isinstance(null_cond, models.IsNullCondition)
    assert null_cond.is_null.key == "effective_to"
    assert isinstance(empty_cond, models.IsEmptyCondition)
    assert empty_cond.is_empty.key == "effective_to"
    assert isinstance(gt_cond, models.FieldCondition)
    assert gt_cond.key == "effective_to"
    assert isinstance(gt_cond.range, models.Range)
    assert gt_cond.range.gt == as_of
    assert gt_cond.range.gte is None


def test_filter_builder_product_model_and_policy_scoping() -> None:
    assert normalize_product_model("nova x1 pro") == "NOVA-X1-PRO"
    assert normalize_product_model("  sonic_buds_2_lite ") == "SONIC-BUDS-2-LITE"
    assert normalize_product_model("all") == "ALL"

    spec_model, filter_model = build_knowledge_filter(
        as_of=1797120000,
        target_model="nova x1 pro",
    )
    assert spec_model.target_model == "NOVA-X1-PRO"
    assert spec_model.allowed_product_models == ("NOVA-X1-PRO", "ALL")
    assert isinstance(filter_model.must, list)
    assert len(filter_model.must) == 4
    model_cond = filter_model.must[3]
    assert isinstance(model_cond, models.FieldCondition)
    assert model_cond.key == "product_model"
    assert isinstance(model_cond.match, models.MatchAny)
    assert model_cond.match.any == ["NOVA-X1-PRO", "ALL"]

    # target_model="ALL" restricts strictly to ["ALL"].
    spec_all, filter_all = build_knowledge_filter(as_of=1797120000, target_model="ALL")
    assert spec_all.allowed_product_models == ("ALL",)
    assert isinstance(filter_all.must, list)
    all_cond = filter_all.must[3]
    assert isinstance(all_cond, models.FieldCondition)
    assert isinstance(all_cond.match, models.MatchAny)
    assert all_cond.match.any == ["ALL"]

    # policy_only=True sets doc_type == "policy".
    spec_policy, filter_policy = build_knowledge_filter(as_of=1797120000, policy_only=True)
    assert spec_policy.doc_type == "policy"
    assert isinstance(filter_policy.must, list)
    policy_cond = filter_policy.must[3]
    assert isinstance(policy_cond, models.FieldCondition)
    assert policy_cond.key == "doc_type"
    assert isinstance(policy_cond.match, models.MatchValue)
    assert policy_cond.match.value == "policy"

    with pytest.raises(ValueError, match="conflicts"):
        build_knowledge_filter(as_of=1797120000, doc_type="manual", policy_only=True)

    with pytest.raises(ValueError, match="not boolean"):
        validate_as_of(True)
    with pytest.raises(ValueError, match=">= 0"):
        validate_as_of(-1)


async def test_retriever_passes_identical_filter_to_both_prefetches() -> None:
    pt = _make_scored_point(point_id="pt-1", chunk_id="chunk-1")
    fake_client = _FakeQdrantClient(points=[pt])
    manager = _StubCollectionManager(fake_client)
    manifest_store = InMemoryPublishManifestStore()
    await manifest_store.save(manager.collection_name, _make_manifest_for_points([pt]))

    retriever = HybridKnowledgeRetriever(
        collection_manager=manager,
        embedding_provider=_ConstantEmbeddingProvider(),
        rerank_provider=_StaticRerankProvider([RerankResult(index=0, score=0.82)]),
        manifest_store=manifest_store,
        rerank_score_threshold=0.35,
    )

    result = await retriever.retrieve(
        "Nova X1 Pro E04",
        as_of=1797120000,
        target_model="NOVA-X1-PRO",
        policy_only=False,
    )
    assert result.status == "ok"
    assert len(result.evidence) == 1
    assert manager.verify_read_calls == 1
    assert len(fake_client.query_calls) == 1

    call = fake_client.query_calls[0]
    prefetches = call["prefetch"]
    assert len(prefetches) == 2
    dense_p, sparse_p = prefetches
    assert dense_p.using == DENSE_VECTOR_NAME
    assert sparse_p.using == SPARSE_VECTOR_NAME
    assert dense_p.limit == 15
    assert sparse_p.limit == 15
    # Exact same Filter object on both prefetches!
    assert dense_p.filter is sparse_p.filter
    assert dense_p.filter == sparse_p.filter
    assert isinstance(call["query"], models.FusionQuery)
    assert call["query"].fusion == models.Fusion.RRF
    assert call["limit"] == 10
    assert call["with_payload"] is True


# ---------------------------------------------------------------------------
# 2. Rerank Threshold, Top-4, Index Mapping & Failure Tests
# ---------------------------------------------------------------------------


async def test_rerank_threshold_boundaries_top4_and_original_index_mapping() -> None:
    candidates = [_FakeCandidate(chunk_id=f"c-{i}", text=f"body-{i}") for i in range(6)]
    # Deliberately reorder indices and include below, equal, and above threshold scores.
    raw_results = [
        RerankResult(index=4, score=0.95),
        RerankResult(index=1, score=0.80),
        RerankResult(index=5, score=0.60),
        RerankResult(index=2, score=0.35),  # exactly equal to threshold -> INCLUDED
        RerankResult(index=0, score=0.35),  # equal to threshold, but 5th -> truncated by top_k=4
        RerankResult(index=3, score=0.3499),  # strictly below threshold -> excluded
    ]
    reranker = KnowledgeReranker(
        _StaticRerankProvider(raw_results),
        score_threshold=0.35,
        top_k=4,
    )

    outcome = await reranker.rerank("E04 充电异常", candidates, text_fn=lambda c: c.text)
    assert len(outcome.all_scored) == 6
    assert len(outcome.qualified) == 4
    # Verify exact original index mapping after reordering (no chunk misattribution!)
    # and deterministic tie-breaker (index 0 < index 2 at equal score 0.35).
    assert [(r.original_index, r.item.chunk_id, r.score) for r in outcome.qualified] == [
        (4, "c-4", 0.95),
        (1, "c-1", 0.80),
        (5, "c-5", 0.60),
        (0, "c-0", 0.35),
    ]


async def test_rerank_exact_threshold_inclusion_and_below_threshold_exclusion() -> None:
    candidates = [
        _FakeCandidate(chunk_id="below", text="below"),
        _FakeCandidate(chunk_id="equal", text="equal"),
        _FakeCandidate(chunk_id="above", text="above"),
    ]
    raw_results = [
        RerankResult(index=0, score=0.349999),
        RerankResult(index=1, score=0.35),
        RerankResult(index=2, score=0.91),
    ]
    reranker = KnowledgeReranker(
        _StaticRerankProvider(raw_results),
        score_threshold=0.35,
        top_k=4,
    )
    outcome = await reranker.rerank("测试阈值", candidates, text_fn=lambda c: c.text)
    assert [r.item.chunk_id for r in outcome.qualified] == ["above", "equal"]
    assert [r.original_index for r in outcome.qualified] == [2, 1]


@pytest.mark.parametrize(
    "bad_results",
    [
        # Duplicate index
        [RerankResult(index=0, score=0.9), RerankResult(index=0, score=0.8)],
        # Out-of-bounds positive
        [RerankResult(index=2, score=0.9)],
        # Out-of-bounds negative
        [RerankResult(index=-1, score=0.9)],
        # Non-finite score (NaN)
        [RerankResult(index=0, score=float("nan"))],
        # Non-finite score (inf)
        [RerankResult(index=0, score=float("inf"))],
    ],
)
async def test_rerank_rejects_malformed_duplicate_and_oob_indices(
    bad_results: list[RerankResult],
) -> None:
    candidates = [
        _FakeCandidate(chunk_id="c-0", text="t0"),
        _FakeCandidate(chunk_id="c-1", text="t1"),
    ]
    reranker = KnowledgeReranker(_StaticRerankProvider(bad_results), score_threshold=0.35, top_k=4)

    with pytest.raises(RerankUnavailableError) as exc_info:
        await reranker.rerank("query", candidates, text_fn=lambda c: c.text)
    assert exc_info.value.code == "rerank_invalid_response"


async def test_retriever_never_falls_back_to_coarse_rrf_on_rerank_failure() -> None:
    pt = _make_scored_point(point_id="pt-1", chunk_id="chunk-1", score=0.99)
    fake_client = _FakeQdrantClient(points=[pt])
    manager = _StubCollectionManager(fake_client)
    manifest_store = InMemoryPublishManifestStore()
    await manifest_store.save(manager.collection_name, _make_manifest_for_points([pt]))

    # Case A: Rerank timeout
    retriever_timeout = HybridKnowledgeRetriever(
        collection_manager=manager,
        embedding_provider=_ConstantEmbeddingProvider(),
        rerank_provider=_StaticRerankProvider(
            error=RAGProviderTimeoutError("upstream timed out", provider="dashscope")
        ),
        manifest_store=manifest_store,
    )
    with pytest.raises(RetrievalUnavailableError) as exc_info:
        await retriever_timeout.retrieve("E04", as_of=1797120000)
    assert exc_info.value.code == "rerank_unavailable"

    # Case B: Rerank returns invalid duplicate index
    retriever_dup = HybridKnowledgeRetriever(
        collection_manager=manager,
        embedding_provider=_ConstantEmbeddingProvider(),
        rerank_provider=_StaticRerankProvider(
            [RerankResult(index=0, score=0.9), RerankResult(index=0, score=0.8)]
        ),
        manifest_store=manifest_store,
    )
    with pytest.raises(RetrievalUnavailableError) as dup_exc:
        await retriever_dup.retrieve("E04", as_of=1797120000)
    assert dup_exc.value.code == "rerank_unavailable"

    # Case C: Normal zero-hit (all rerank scores below threshold) is NOT an error.
    retriever_zero = HybridKnowledgeRetriever(
        collection_manager=manager,
        embedding_provider=_ConstantEmbeddingProvider(),
        rerank_provider=_StaticRerankProvider([RerankResult(index=0, score=0.12)]),
        manifest_store=manifest_store,
        rerank_score_threshold=0.35,
    )
    zero_res = await retriever_zero.retrieve("无关问题", as_of=1797120000)
    assert zero_res.status == "no_evidence"
    assert zero_res.evidence == []
    assert zero_res.message == NO_EVIDENCE_MESSAGE
    assert len(zero_res.calibration_candidates) == 1
    assert zero_res.calibration_candidates[0].qualified is False
    assert zero_res.calibration_candidates[0].rerank_score == 0.12


# ---------------------------------------------------------------------------
# 3. Tool Security, Distinction & PII Masking Unit Tests
# ---------------------------------------------------------------------------


class _SpyRetriever(HybridKnowledgeRetriever):
    def __init__(
        self,
        *,
        points: list[models.ScoredPoint] | None = None,
        rerank_results: list[RerankResult] | None = None,
        rerank_error: Exception | None = None,
        embedding_error: Exception | None = None,
    ) -> None:
        self.fake_client = _FakeQdrantClient(points=points or [])
        self.stub_manager = _StubCollectionManager(self.fake_client)
        self.manifest_store = InMemoryPublishManifestStore()
        self.retrieve_calls: int = 0
        self.last_call_kwargs: dict[str, Any] = {}
        super().__init__(
            collection_manager=self.stub_manager,
            embedding_provider=_ConstantEmbeddingProvider(error=embedding_error),
            rerank_provider=_StaticRerankProvider(rerank_results or [], error=rerank_error),
            manifest_store=self.manifest_store,
        )

    async def seed_manifest(self, points: list[models.ScoredPoint]) -> None:
        await self.manifest_store.save(
            self.stub_manager.collection_name,
            _make_manifest_for_points(points),
        )

    async def retrieve(self, query: str, **kwargs: Any) -> Any:
        self.retrieve_calls += 1
        self.last_call_kwargs = {"query": query, **kwargs}
        return await super().retrieve(query, **kwargs)


@pytest.mark.parametrize(
    ("forged_args", "expected_code"),
    [
        ({"query": "E04", "user_id": "USR-B"}, "forged_identity_argument"),
        ({"query": "E04", "role": "reviewer"}, "forged_identity_argument"),
        ({"query": "E04", "thread_id": "thr-other"}, "forged_identity_argument"),
        ({"query": "E04", "conversation_id": "conv-other"}, "forged_identity_argument"),
        ({"query": "E04", "as_of": 1900000000}, "forged_filter_argument"),
        ({"query": "E04", "filter": {"status": "draft"}}, "forged_filter_argument"),
        ({"query": "E04", "status": "draft"}, "forged_filter_argument"),
        ({"query": "E04", "effective_from": 0}, "forged_filter_argument"),
        ({"query": "E04", "effective_to": None}, "forged_filter_argument"),
        ({"query": "E04", "doc_type": "manual"}, "forged_filter_argument"),
        ({"query": "E04", "policy_only": False}, "forged_filter_argument"),
        ({"query": "E04", "unexpected_extra": 123}, "invalid_arguments"),
    ],
)
async def test_tool_rejects_forged_args_with_zero_retriever_calls(
    forged_args: dict[str, Any],
    expected_code: str,
) -> None:
    retriever = _SpyRetriever()
    result = await search_knowledge_base(
        forged_args,
        principal=_customer_principal(),
        retriever=retriever,
        as_of=1797120000,
    )
    assert result.ok is False
    assert result.error_code == expected_code
    assert result.data is None
    assert retriever.retrieve_calls == 0


async def test_tool_rejects_reviewer_role_with_zero_retriever_calls() -> None:
    retriever = _SpyRetriever()
    result = await search_knowledge_base(
        {"query": "退货政策"},
        principal=_reviewer_principal(),
        retriever=retriever,
        as_of=1797120000,
    )
    assert result.ok is False
    assert result.error_code == "forbidden_role"
    assert result.data is None
    assert retriever.retrieve_calls == 0


async def test_tool_distinguishes_zero_hit_from_technical_failures_and_masks_pii() -> None:
    # 1) Normal zero-hit (ok=True, error_code="no_evidence", SPEC §4.2 message)
    zero_retriever = _SpyRetriever(points=[], rerank_results=[])
    zero_res = await search_knowledge_base(
        {"query": "我的手机 13812345678 充电异常"},
        principal=_customer_principal(),
        retriever=zero_retriever,
        as_of=1797120000,
    )
    assert zero_res.ok is True
    assert zero_res.error_code == "no_evidence"
    assert zero_res.summary == NO_EVIDENCE_MESSAGE
    assert zero_res.data is not None
    assert zero_res.data["status"] == "no_evidence"
    assert "13812345678" not in str(zero_res.model_dump())

    # 2) Rerank failure with secret/PII in error detail -> ok=False, error_code="rerank_unavailable"
    pt = _make_scored_point(point_id="pt-1", chunk_id="chunk-1")
    secret_phone = "13987654321"
    secret_token = "sk-live-secret-token-99999999"
    rerank_err_retriever = _SpyRetriever(
        points=[pt],
        rerank_error=RAGProviderHTTPError(
            f"HTTP 503 phone={secret_phone} key={secret_token}",
            provider="dashscope",
            status_code=503,
            secrets=(secret_token,),
        ),
    )
    await rerank_err_retriever.seed_manifest([pt])
    err_res = await search_knowledge_base(
        {"query": f"联系 {secret_phone} 排查 E04"},
        principal=_customer_principal(),
        retriever=rerank_err_retriever,
        as_of=1797120000,
    )
    assert err_res.ok is False
    assert err_res.error_code == "rerank_unavailable"
    assert err_res.data is None
    dumped_err = str(err_res.model_dump())
    assert secret_phone not in dumped_err
    assert secret_token not in dumped_err

    # 3) Embedding failure -> ok=False, error_code="retrieval_unavailable"
    emb_err_retriever = _SpyRetriever(
        embedding_error=RAGProviderTimeoutError(
            f"timeout for {secret_phone} Bearer {secret_token}",
            provider="dashscope",
            secrets=(secret_token,),
        ),
    )
    emb_res = await search_knowledge_base(
        {"query": "E04"},
        principal=_customer_principal(),
        retriever=emb_err_retriever,
        as_of=1797120000,
    )
    assert emb_res.ok is False
    assert emb_res.error_code == "retrieval_unavailable"
    assert emb_res.data is None

    # 4) Normal hit sanitizes any accidental PII in payload via unified masking pipeline.
    pii_pt = _make_scored_point(
        point_id="pt-pii",
        chunk_id="chunk-pii",
        content=f"测试联系 {secret_phone} 凭证 {secret_token}",
    )
    hit_retriever = _SpyRetriever(
        points=[pii_pt],
        rerank_results=[RerankResult(index=0, score=0.88)],
    )
    await hit_retriever.seed_manifest([pii_pt])
    hit_res = await search_knowledge_base(
        {"query": "E04", "product_model": "nova x1 pro"},
        principal=_customer_principal(),
        retriever=hit_retriever,
        as_of=1797120000,
    )
    assert hit_res.ok is True
    assert hit_res.error_code is None
    assert hit_res.data is not None
    dumped_hit = str(mask_value(hit_res.model_dump()))
    assert secret_phone not in dumped_hit
    assert secret_token not in dumped_hit
    assert REDACTED in dumped_hit or "139****4321" in dumped_hit
