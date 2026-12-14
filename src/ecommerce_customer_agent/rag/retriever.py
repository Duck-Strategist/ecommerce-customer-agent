"""Qdrant Native Hybrid (Dense + Sparse RRF) retriever with manifest guard and reranking.

Implements SPEC §3.1, §4.1, §4.2 & M2 PR-05:
- Gates every read on ``QdrantCollectionManager.verify_before_read()``.
- Builds a single server-side ``models.Filter`` for fixed UTC second ``as_of`` and
  passes the exact same filter to BOTH dense and sparse ``Prefetch`` queries.
- Executes single round-trip ``client.query_points`` (dense 15 + sparse 15 -> RRF Top-10).
- Cross-checks every fused candidate against the persisted ``PublishManifest``
  (``manifest.is_candidate_valid``) to exclude quarantined/unverified/overlapping/stale chunks.
- Reranks valid candidates via ``KnowledgeReranker`` (score >= threshold, Top-4, strict
  original-index mapping) without ever falling back to coarse RRF on rerank failure.
- Emits structured ``RetrievedEvidence`` (for PR-06 citation verification) and sanitized
  candidate IDs & scores (for PR-11 threshold calibration).
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import models

from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.observability.masking import mask_text
from ecommerce_customer_agent.rag.collection import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    CollectionBindingMismatchError,
    QdrantCollectionManager,
)
from ecommerce_customer_agent.rag.filters import (
    DocType,
    build_knowledge_filter,
)
from ecommerce_customer_agent.rag.providers import (
    DenseEmbeddingProvider,
    RAGProviderError,
    RerankProvider,
)
from ecommerce_customer_agent.rag.publisher import (
    PublishManifestStore,
    QdrantPublishManifestStore,
)
from ecommerce_customer_agent.rag.rerank import (
    DEFAULT_RERANK_TOP_K,
    KnowledgeReranker,
    RerankUnavailableError,
)
from ecommerce_customer_agent.rag.sparse import (
    SparseTokenEncoder,
    get_default_sparse_encoder,
)

logger = get_logger(__name__)

# SPEC §4.2 mandatory fixed degradation message when zero qualified evidence remains.
NO_EVIDENCE_MESSAGE = "当前有效知识库中未检索到明确依据"

DEFAULT_PREFETCH_LIMIT = 15
DEFAULT_RRF_LIMIT = 10
DEFAULT_TOP_K = DEFAULT_RERANK_TOP_K

RetrievalErrorCode = Literal["retrieval_unavailable", "rerank_unavailable"]


class RetrievalUnavailableError(RuntimeError):
    """Technical failure in collection verification, embedding, Qdrant query, or reranking."""

    def __init__(
        self,
        message: str,
        *,
        code: RetrievalErrorCode = "retrieval_unavailable",
    ) -> None:
        super().__init__(mask_text(message))
        self.code: RetrievalErrorCode = code


class RetrievedEvidence(BaseModel):
    """Qualified evidence item ready for PR-06 grounding and SPEC §3.1 citation verification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str
    version: str
    section_title: str
    section_path: str
    chunk_id: str
    point_id: str
    product_model: str
    doc_type: DocType
    content: str
    rerank_score: float
    as_of: int


class CalibrationCandidateRecord(BaseModel):
    """Sanitized candidate ID & score record for PR-11 rerank threshold calibration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str
    point_id: str
    document_id: str
    version: str
    product_model: str
    doc_type: DocType
    rrf_rank: int
    rrf_score: float
    rerank_score: float | None = None
    rerank_rank: int | None = None
    qualified: bool = False


class RetrievalResult(BaseModel):
    """Structured retrieval outcome distinguishing normal hits from normal zero-hit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["ok", "no_evidence"]
    as_of: int
    target_model: str | None = None
    doc_type: DocType | None = None
    evidence: list[RetrievedEvidence] = Field(default_factory=list)
    message: str | None = None
    calibration_candidates: list[CalibrationCandidateRecord] = Field(default_factory=list)
    rerank_threshold: float
    fused_candidate_count: int = 0
    manifest_valid_count: int = 0
    excluded_by_manifest_count: int = 0


@dataclass(frozen=True, slots=True)
class _ValidatedCandidate:
    point_id: str
    chunk_id: str
    document_id: str
    version: str
    section_title: str
    section_path: str
    product_model: str
    doc_type: DocType
    content: str
    rrf_rank: int
    rrf_score: float


def _parse_candidate_payload(
    *,
    point_id: str,
    payload: Mapping[str, Any],
    rrf_rank: int,
    rrf_score: float,
    allowed_models: tuple[str, ...] | None,
    required_doc_type: DocType | None,
) -> _ValidatedCandidate | None:
    """Extract required evidence fields from a Qdrant point payload and enforce scope."""
    document_id = payload.get("document_id")
    version = payload.get("version")
    section_title = payload.get("section_title")
    section_path = payload.get("section_path")
    chunk_id = payload.get("chunk_id")
    product_model = payload.get("product_model")
    doc_type = payload.get("doc_type")
    content = payload.get("content")

    if (
        not isinstance(document_id, str)
        or not isinstance(version, str)
        or not isinstance(section_title, str)
        or not isinstance(section_path, str)
        or not isinstance(chunk_id, str)
        or not isinstance(product_model, str)
        or doc_type not in ("manual", "policy", "faq")
        or not isinstance(content, str)
        or not content.strip()
    ):
        return None

    # Belt-and-suspenders scope check in addition to server-side Qdrant payload filter.
    if allowed_models is not None and product_model not in allowed_models:
        return None
    if required_doc_type is not None and doc_type != required_doc_type:
        return None

    safe_rrf_score = float(rrf_score) if math.isfinite(rrf_score) else 0.0
    return _ValidatedCandidate(
        point_id=point_id,
        chunk_id=chunk_id,
        document_id=document_id,
        version=version,
        section_title=section_title,
        section_path=section_path,
        product_model=product_model,
        doc_type=doc_type,
        content=content,
        rrf_rank=rrf_rank,
        rrf_score=safe_rrf_score,
    )


class HybridKnowledgeRetriever:
    """Single round-trip Qdrant Native Hybrid (Dense + Sparse RRF) retriever + reranker."""

    def __init__(
        self,
        *,
        collection_manager: QdrantCollectionManager,
        embedding_provider: DenseEmbeddingProvider,
        rerank_provider: RerankProvider,
        sparse_encoder: SparseTokenEncoder | None = None,
        manifest_store: PublishManifestStore | None = None,
        rerank_score_threshold: float = 0.35,
        prefetch_limit: int = DEFAULT_PREFETCH_LIMIT,
        rrf_limit: int = DEFAULT_RRF_LIMIT,
        top_k: int = DEFAULT_TOP_K,
        query_timeout: float = 10.0,
    ) -> None:
        if prefetch_limit <= 0:
            raise ValueError("prefetch_limit must be positive")
        if rrf_limit <= 0:
            raise ValueError("rrf_limit must be positive")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if query_timeout <= 0:
            raise ValueError("query_timeout must be positive")

        self._collection_manager = collection_manager
        self._embedding_provider = embedding_provider
        self._sparse_encoder = sparse_encoder or get_default_sparse_encoder()
        self._manifest_store: PublishManifestStore = (
            manifest_store
            if manifest_store is not None
            else QdrantPublishManifestStore(collection_manager.client, timeout=query_timeout)
        )
        self._reranker = KnowledgeReranker(
            rerank_provider,
            score_threshold=rerank_score_threshold,
            top_k=top_k,
        )
        self._prefetch_limit = prefetch_limit
        self._rrf_limit = rrf_limit
        self._top_k = top_k
        self._query_timeout = query_timeout

        self._verify_provider_matches_binding()

    def _verify_provider_matches_binding(self) -> None:
        binding = self._collection_manager.binding
        if (
            self._embedding_provider.provider_name.strip().lower()
            != binding.embedding_provider.strip().lower()
            or self._embedding_provider.model_name.strip() != binding.embedding_model.strip()
            or self._embedding_provider.vector_dim != binding.vector_dim
            or self._sparse_encoder.version.strip() != binding.sparse_encoder_version.strip()
        ):
            raise CollectionBindingMismatchError(
                "Retriever providers do not match collection VectorSpaceBinding: "
                f"expected ({binding.embedding_provider}, {binding.embedding_model}, "
                f"{binding.vector_dim}, {binding.sparse_encoder_version}), "
                f"got ({self._embedding_provider.provider_name}, "
                f"{self._embedding_provider.model_name}, "
                f"{self._embedding_provider.vector_dim}, {self._sparse_encoder.version})"
            )

    @property
    def collection_manager(self) -> QdrantCollectionManager:
        return self._collection_manager

    @property
    def rerank_score_threshold(self) -> float:
        return self._reranker.score_threshold

    async def retrieve(
        self,
        query: str,
        *,
        as_of: int,
        target_model: str | None = None,
        doc_type: DocType | None = None,
        policy_only: bool = False,
        collection_name: str | None = None,
    ) -> RetrievalResult:
        """Execute filtered hybrid retrieval, manifest cross-check, and reranking."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be empty")

        filter_spec, unified_filter = build_knowledge_filter(
            as_of=as_of,
            target_model=target_model,
            doc_type=doc_type,
            policy_only=policy_only,
        )
        target = collection_name or self._collection_manager.collection_name

        # 1. Gate every read on strict Qdrant collection vector-space verification.
        try:
            await self._collection_manager.verify_before_read(target)
        except Exception as exc:
            logger.error(
                "rag_retrieve_collection_verify_failed",
                collection=target,
                error_type=type(exc).__name__,
                detail=mask_text(str(exc)),
            )
            raise RetrievalUnavailableError(
                f"Collection verification failed before read: {exc}",
                code="retrieval_unavailable",
            ) from None

        # 2. Load persisted PublishManifest for query-side quarantine/version verification.
        try:
            manifest = await self._manifest_store.load(target)
        except Exception as exc:
            logger.error(
                "rag_retrieve_manifest_load_failed",
                collection=target,
                error_type=type(exc).__name__,
                detail=mask_text(str(exc)),
            )
            raise RetrievalUnavailableError(
                f"PublishManifest load failed: {exc}",
                code="retrieval_unavailable",
            ) from None

        # 3. Encode query for both dense and deterministic sparse retrieval.
        try:
            dense_vectors = await self._embedding_provider.embed_texts([query])
        except RAGProviderError as exc:
            logger.error(
                "rag_retrieve_embedding_failed",
                collection=target,
                provider=exc.provider,
                code=exc.code,
                detail=exc.safe_detail,
            )
            raise RetrievalUnavailableError(
                f"Dense embedding provider failed: {exc}",
                code="retrieval_unavailable",
            ) from None
        except Exception as exc:
            logger.error(
                "rag_retrieve_embedding_unexpected_error",
                collection=target,
                error_type=type(exc).__name__,
                detail=mask_text(str(exc)),
            )
            raise RetrievalUnavailableError(
                f"Dense embedding failed ({type(exc).__name__}): {exc}",
                code="retrieval_unavailable",
            ) from None

        expected_dim = self._collection_manager.binding.vector_dim
        if len(dense_vectors) != 1 or len(dense_vectors[0]) != expected_dim:
            raise RetrievalUnavailableError(
                "Dense embedding provider returned unexpected vector count or dimension",
                code="retrieval_unavailable",
            )
        dense_vec = dense_vectors[0]
        sparse_vec = self._sparse_encoder.encode_query(query)

        # 4. Single round-trip Qdrant Universal Query API with IDENTICAL filter on both prefetches.
        dense_prefetch = models.Prefetch(
            query=dense_vec,
            using=DENSE_VECTOR_NAME,
            limit=self._prefetch_limit,
            filter=unified_filter,
        )
        sparse_prefetch = models.Prefetch(
            query=models.SparseVector(
                indices=list(sparse_vec.indices),
                values=list(sparse_vec.values),
            ),
            using=SPARSE_VECTOR_NAME,
            limit=self._prefetch_limit,
            filter=unified_filter,
        )

        try:
            query_response = await asyncio.wait_for(
                self._collection_manager.client.query_points(
                    collection_name=target,
                    prefetch=[dense_prefetch, sparse_prefetch],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=self._rrf_limit,
                    with_payload=True,
                    with_vectors=False,
                ),
                timeout=self._query_timeout,
            )
        except TimeoutError:
            logger.error(
                "rag_retrieve_qdrant_timeout",
                collection=target,
                timeout=self._query_timeout,
            )
            raise RetrievalUnavailableError(
                f"Qdrant hybrid query timed out after {self._query_timeout}s",
                code="retrieval_unavailable",
            ) from None
        except Exception as exc:
            logger.error(
                "rag_retrieve_qdrant_error",
                collection=target,
                error_type=type(exc).__name__,
                detail=mask_text(str(exc)),
            )
            raise RetrievalUnavailableError(
                f"Qdrant hybrid query failed ({type(exc).__name__}): {exc}",
                code="retrieval_unavailable",
            ) from None

        fused_points = list(query_response.points)
        fused_count = len(fused_points)

        # 5. Cross-check every fused candidate against the persisted PublishManifest.
        valid_candidates: list[_ValidatedCandidate] = []
        excluded_by_manifest = 0
        for rrf_rank, point in enumerate(fused_points, start=1):
            payload = point.payload or {}
            point_id = str(point.id)
            if not manifest.is_candidate_valid(payload, as_of=filter_spec.as_of, point_id=point_id):
                excluded_by_manifest += 1
                continue
            parsed = _parse_candidate_payload(
                point_id=point_id,
                payload=payload,
                rrf_rank=rrf_rank,
                rrf_score=float(point.score) if point.score is not None else 0.0,
                allowed_models=filter_spec.allowed_product_models,
                required_doc_type=filter_spec.doc_type,
            )
            if parsed is None:
                excluded_by_manifest += 1
                continue
            valid_candidates.append(parsed)

        if not valid_candidates:
            logger.info(
                "rag_retrieve_completed",
                status="no_evidence",
                collection=target,
                as_of=filter_spec.as_of,
                target_model=filter_spec.target_model,
                doc_type=filter_spec.doc_type,
                fused_count=fused_count,
                manifest_valid_count=0,
                excluded_by_manifest=excluded_by_manifest,
                qualified_count=0,
                candidates=[],
            )
            return RetrievalResult(
                status="no_evidence",
                as_of=filter_spec.as_of,
                target_model=filter_spec.target_model,
                doc_type=filter_spec.doc_type,
                evidence=[],
                message=NO_EVIDENCE_MESSAGE,
                calibration_candidates=[],
                rerank_threshold=self._reranker.score_threshold,
                fused_candidate_count=fused_count,
                manifest_valid_count=0,
                excluded_by_manifest_count=excluded_by_manifest,
            )

        # 6. Rerank valid candidates strictly (NEVER fall back to coarse RRF on failure).
        try:
            rerank_outcome = await self._reranker.rerank(
                query,
                valid_candidates,
                text_fn=lambda c: c.content,
            )
        except RerankUnavailableError as exc:
            logger.error(
                "rag_retrieve_rerank_failed",
                collection=target,
                as_of=filter_spec.as_of,
                error_code=exc.code,
                provider=exc.provider,
                detail=mask_text(str(exc)),
            )
            raise RetrievalUnavailableError(
                f"Rerank failed ({exc.code}): {exc}",
                code="rerank_unavailable",
            ) from None

        # 7. Build sanitized calibration records (IDs & scores only) and qualified evidence.
        rerank_score_by_idx: dict[int, tuple[int, float]] = {
            ranked.original_index: (rank_pos, ranked.score)
            for rank_pos, ranked in enumerate(rerank_outcome.all_scored, start=1)
        }
        qualified_indices = {ranked.original_index for ranked in rerank_outcome.qualified}

        calibration_records: list[CalibrationCandidateRecord] = []
        for idx, candidate in enumerate(valid_candidates):
            rank_info = rerank_score_by_idx.get(idx)
            calibration_records.append(
                CalibrationCandidateRecord(
                    chunk_id=candidate.chunk_id,
                    point_id=candidate.point_id,
                    document_id=candidate.document_id,
                    version=candidate.version,
                    product_model=candidate.product_model,
                    doc_type=candidate.doc_type,
                    rrf_rank=candidate.rrf_rank,
                    rrf_score=candidate.rrf_score,
                    rerank_rank=rank_info[0] if rank_info is not None else None,
                    rerank_score=rank_info[1] if rank_info is not None else None,
                    qualified=idx in qualified_indices,
                )
            )

        evidence = [
            RetrievedEvidence(
                document_id=ranked.item.document_id,
                version=ranked.item.version,
                section_title=ranked.item.section_title,
                section_path=ranked.item.section_path,
                chunk_id=ranked.item.chunk_id,
                point_id=ranked.item.point_id,
                product_model=ranked.item.product_model,
                doc_type=ranked.item.doc_type,
                content=ranked.item.content,
                rerank_score=ranked.score,
                as_of=filter_spec.as_of,
            )
            for ranked in rerank_outcome.qualified
        ]

        status: Literal["ok", "no_evidence"] = "ok" if evidence else "no_evidence"
        message = None if evidence else NO_EVIDENCE_MESSAGE

        logger.info(
            "rag_retrieve_completed",
            status=status,
            collection=target,
            as_of=filter_spec.as_of,
            target_model=filter_spec.target_model,
            doc_type=filter_spec.doc_type,
            fused_count=fused_count,
            manifest_valid_count=len(valid_candidates),
            excluded_by_manifest=excluded_by_manifest,
            qualified_count=len(evidence),
            rerank_threshold=self._reranker.score_threshold,
            candidates=[
                {
                    "chunk_id": rec.chunk_id,
                    "rrf_rank": rec.rrf_rank,
                    "rerank_rank": rec.rerank_rank,
                    "rerank_score": rec.rerank_score,
                    "qualified": rec.qualified,
                }
                for rec in calibration_records
            ],
        )

        return RetrievalResult(
            status=status,
            as_of=filter_spec.as_of,
            target_model=filter_spec.target_model,
            doc_type=filter_spec.doc_type,
            evidence=evidence,
            message=message,
            calibration_candidates=calibration_records,
            rerank_threshold=self._reranker.score_threshold,
            fused_candidate_count=fused_count,
            manifest_valid_count=len(valid_candidates),
            excluded_by_manifest_count=excluded_by_manifest,
        )


__all__ = [
    "DEFAULT_PREFETCH_LIMIT",
    "DEFAULT_RRF_LIMIT",
    "DEFAULT_TOP_K",
    "NO_EVIDENCE_MESSAGE",
    "CalibrationCandidateRecord",
    "HybridKnowledgeRetriever",
    "RetrievalErrorCode",
    "RetrievalResult",
    "RetrievalUnavailableError",
    "RetrievedEvidence",
]
