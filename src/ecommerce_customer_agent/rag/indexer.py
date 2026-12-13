"""Idempotent knowledge draft indexer and readback verifier (SPEC §4.1, §4.2).

Responsibilities:
- Gate every Qdrant write on ``QdrantCollectionManager.verify_before_write()``.
- Enforce vector-space compatibility between the configured embedding provider,
  sparse encoder, and target Qdrant collection binding.
- Ingest validated ``ParsedDocument`` chunks as ``draft`` using deterministic
  ``point_id`` / ``chunk_id`` values so retries reuse original Point IDs.
- Reject overwriting an already-published ``(document_id, version)`` with
  different content or chunk sets.
- Read back and verify the complete Point set, SPEC §4.1 metadata, and
  ``content_digest`` values against the expected chunk set or manifest.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from qdrant_client import AsyncQdrantClient, models

from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.observability.masking import mask_text
from ecommerce_customer_agent.rag.chunker import (
    DocumentChunk,
    KnowledgeManifest,
    ManifestChunkEntry,
    MarkdownKnowledgeChunker,
    ParsedDocument,
)
from ecommerce_customer_agent.rag.collection import (
    BINDING_RECORD_STATUS,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    CollectionBindingMismatchError,
    QdrantCollectionManager,
)
from ecommerce_customer_agent.rag.providers import DenseEmbeddingProvider
from ecommerce_customer_agent.rag.sparse import (
    SparseTokenEncoder,
    get_default_sparse_encoder,
)

logger = get_logger(__name__)

VersionStatus = Literal["draft", "published", "archived"]

REQUIRED_PAYLOAD_FIELDS: tuple[str, ...] = (
    "document_id",
    "version",
    "status",
    "effective_from",
    "effective_to",
    "product_model",
    "doc_type",
    "section_title",
    "section_path",
    "chunk_id",
    "chunk_index",
    "content_digest",
)


class KnowledgeIndexError(RuntimeError):
    """Base error for knowledge ingestion and readback verification."""

    def __init__(self, message: str) -> None:
        super().__init__(mask_text(message))


class PublishedVersionImmutableError(KnowledgeIndexError):
    """Raised when attempting to overwrite a published (document_id, version) with new content."""


class ReadbackVerificationError(KnowledgeIndexError):
    """Raised when Qdrant readback fails to match expected points, metadata, or digests."""

    def __init__(self, message: str, *, result: ReadbackVerificationResult | None = None) -> None:
        super().__init__(message)
        self.result = result


@dataclass(frozen=True, slots=True)
class ExpectedChunkSpec:
    """Normalized expected chunk descriptor for readback verification."""

    chunk_id: str
    point_id: str
    document_id: str
    version: str
    product_model: str
    doc_type: Literal["manual", "policy", "faq"]
    section_title: str
    section_path: str
    chunk_index: int
    content_digest: str
    sparse_encoder_version: str | None = None

    @classmethod
    def from_chunk(cls, chunk: DocumentChunk | ManifestChunkEntry) -> ExpectedChunkSpec:
        sparse_version = chunk.sparse_encoder_version if isinstance(chunk, DocumentChunk) else None
        return cls(
            chunk_id=chunk.chunk_id,
            point_id=chunk.point_id,
            document_id=chunk.document_id,
            version=chunk.version,
            product_model=chunk.product_model,
            doc_type=chunk.doc_type,
            section_title=chunk.section_title,
            section_path=chunk.section_path,
            chunk_index=chunk.chunk_index,
            content_digest=chunk.content_digest,
            sparse_encoder_version=sparse_version,
        )


@dataclass(frozen=True, slots=True)
class ReadbackVerificationResult:
    """Detailed outcome of verifying Qdrant points for a (document_id, version)."""

    ok: bool
    document_id: str
    version: str
    expected_count: int
    actual_count: int
    missing_point_ids: tuple[str, ...] = ()
    unexpected_point_ids: tuple[str, ...] = ()
    mismatched_fields: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class IndexedVersionReport:
    """Summary returned after idempotent draft ingestion and readback verification."""

    document_id: str
    version: str
    status: VersionStatus
    chunk_count: int
    point_ids: tuple[str, ...]
    chunk_ids: tuple[str, ...]
    content_digests: dict[str, str]
    reused_existing_points: bool


def _build_version_filter(document_id: str, version: str | None = None) -> models.Filter:
    must: list[models.Condition] = [
        models.FieldCondition(
            key="document_id",
            match=models.MatchValue(value=document_id),
        )
    ]
    if version is not None:
        must.append(
            models.FieldCondition(
                key="version",
                match=models.MatchValue(value=version),
            )
        )
    must_not: list[models.Condition] = [
        models.FieldCondition(
            key="status",
            match=models.MatchValue(value=BINDING_RECORD_STATUS),
        )
    ]
    return models.Filter(must=must, must_not=must_not)


async def scroll_document_points(
    client: AsyncQdrantClient,
    collection_name: str,
    *,
    document_id: str,
    version: str | None = None,
    page_size: int = 128,
    timeout: float = 10.0,
) -> list[models.Record]:
    """Scroll all non-system Qdrant points for a document (or specific document version)."""
    scroll_filter = _build_version_filter(document_id, version)

    async def _collect() -> list[models.Record]:
        records: list[models.Record] = []
        offset: Any = None
        while True:
            batch, next_offset = await client.scroll(
                collection_name=collection_name,
                scroll_filter=scroll_filter,
                limit=page_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            records.extend(batch)
            if next_offset is None:
                break
            offset = next_offset
        return records

    return await asyncio.wait_for(_collect(), timeout=timeout)


def verify_version_records(
    records: Sequence[models.Record],
    expected_specs: Sequence[ExpectedChunkSpec],
    *,
    document_id: str,
    version: str,
    expected_status: VersionStatus,
    expected_effective_from: int,
    expected_effective_to: int | None,
) -> ReadbackVerificationResult:
    """Compare readback Qdrant records against expected chunks, metadata, and digests."""
    expected_by_point: dict[str, ExpectedChunkSpec] = {
        spec.point_id: spec for spec in expected_specs
    }
    actual_by_point: dict[str, models.Record] = {str(rec.id): rec for rec in records}

    missing = tuple(sorted(set(expected_by_point.keys()) - set(actual_by_point.keys())))
    unexpected = tuple(sorted(set(actual_by_point.keys()) - set(expected_by_point.keys())))
    mismatches: list[str] = []

    for point_id in sorted(set(expected_by_point.keys()) & set(actual_by_point.keys())):
        spec = expected_by_point[point_id]
        payload: Mapping[str, Any] = actual_by_point[point_id].payload or {}

        expected_fields: dict[str, Any] = {
            "document_id": spec.document_id,
            "version": spec.version,
            "status": expected_status,
            "effective_from": expected_effective_from,
            "effective_to": expected_effective_to,
            "product_model": spec.product_model,
            "doc_type": spec.doc_type,
            "section_title": spec.section_title,
            "section_path": spec.section_path,
            "chunk_id": spec.chunk_id,
            "chunk_index": spec.chunk_index,
            "content_digest": spec.content_digest,
        }
        if spec.sparse_encoder_version is not None:
            expected_fields["sparse_encoder_version"] = spec.sparse_encoder_version

        for field_name, expected_val in expected_fields.items():
            actual_val = payload.get(field_name)
            if actual_val != expected_val:
                mismatches.append(
                    f"{point_id}:{field_name}:expected={expected_val!r}:actual={actual_val!r}"
                )

        # Verify stored content matches content_digest when content is present.
        content = payload.get("content")
        if isinstance(content, str):
            computed_digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            if computed_digest != spec.content_digest:
                mismatches.append(
                    f"{point_id}:content_sha256:expected={spec.content_digest}:actual={computed_digest}"
                )

    ok = not missing and not unexpected and not mismatches and len(expected_by_point) > 0
    return ReadbackVerificationResult(
        ok=ok,
        document_id=document_id,
        version=version,
        expected_count=len(expected_by_point),
        actual_count=len(actual_by_point),
        missing_point_ids=missing,
        unexpected_point_ids=unexpected,
        mismatched_fields=tuple(mismatches),
    )


def _records_match_published_content(
    records: Sequence[models.Record],
    expected_specs: Sequence[ExpectedChunkSpec],
) -> bool:
    """Return True iff existing records have identical point set, chunk IDs, metadata & digests."""
    if len(records) != len(expected_specs):
        return False
    expected_by_point = {spec.point_id: spec for spec in expected_specs}
    actual_by_point = {str(rec.id): rec for rec in records}
    if set(expected_by_point.keys()) != set(actual_by_point.keys()):
        return False

    for point_id, spec in expected_by_point.items():
        payload: Mapping[str, Any] = actual_by_point[point_id].payload or {}
        if (
            payload.get("document_id") != spec.document_id
            or payload.get("version") != spec.version
            or payload.get("product_model") != spec.product_model
            or payload.get("doc_type") != spec.doc_type
            or payload.get("section_title") != spec.section_title
            or payload.get("section_path") != spec.section_path
            or payload.get("chunk_id") != spec.chunk_id
            or payload.get("chunk_index") != spec.chunk_index
            or payload.get("content_digest") != spec.content_digest
        ):
            return False
    return True


class KnowledgeIndexer:
    """Idempotent Qdrant draft uploader with full readback verification (SPEC §4.1-§4.2)."""

    def __init__(
        self,
        *,
        collection_manager: QdrantCollectionManager,
        embedding_provider: DenseEmbeddingProvider,
        sparse_encoder: SparseTokenEncoder | None = None,
        chunker: MarkdownKnowledgeChunker | None = None,
        batch_size: int = 32,
        readback_timeout: float = 10.0,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if readback_timeout <= 0:
            raise ValueError("readback_timeout must be positive")

        self._collection_manager = collection_manager
        self._embedding_provider = embedding_provider
        self._sparse_encoder = sparse_encoder or get_default_sparse_encoder()
        self._chunker = chunker or MarkdownKnowledgeChunker(sparse_encoder=self._sparse_encoder)
        self._batch_size = batch_size
        self._readback_timeout = readback_timeout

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
                "Indexer providers do not match collection VectorSpaceBinding: "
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
    def chunker(self) -> MarkdownKnowledgeChunker:
        return self._chunker

    async def ingest_draft(
        self,
        parsed: ParsedDocument,
        *,
        collection_name: str | None = None,
        chunks: Sequence[DocumentChunk] | None = None,
    ) -> IndexedVersionReport:
        """Idempotently ingest a document version as ``draft`` and read back to verify."""
        target = collection_name or self._collection_manager.collection_name
        await self._collection_manager.verify_before_write(target)

        doc_chunks = list(chunks) if chunks is not None else self._chunker.chunk_document(parsed)
        if not doc_chunks:
            raise KnowledgeIndexError(
                f"Cannot ingest empty chunk list for "
                f"{parsed.metadata.document_id}@{parsed.metadata.version}"
            )

        document_id = parsed.metadata.document_id
        version = parsed.metadata.version
        for chunk in doc_chunks:
            if chunk.document_id != document_id or chunk.version != version:
                raise KnowledgeIndexError(
                    f"Chunk {chunk.chunk_id} does not match target document {document_id}@{version}"
                )

        expected_specs = [ExpectedChunkSpec.from_chunk(c) for c in doc_chunks]
        expected_point_ids = {spec.point_id for spec in expected_specs}

        # Check existing points for (document_id, version) before writing.
        existing_records = await scroll_document_points(
            self._collection_manager.client,
            target,
            document_id=document_id,
            version=version,
            timeout=self._readback_timeout,
        )

        published_existing = [
            rec for rec in existing_records if (rec.payload or {}).get("status") == "published"
        ]
        if published_existing:
            if not _records_match_published_content(existing_records, expected_specs):
                logger.warning(
                    "knowledge_published_overwrite_rejected",
                    document_id=document_id,
                    version=version,
                    collection=target,
                )
                raise PublishedVersionImmutableError(
                    f"Refusing to overwrite already-published version "
                    f"{document_id}@{version} with different content"
                )
            # Identical published content already present: idempotent no-op without downgrading.
            return IndexedVersionReport(
                document_id=document_id,
                version=version,
                status="published",
                chunk_count=len(doc_chunks),
                point_ids=tuple(sorted(expected_point_ids)),
                chunk_ids=tuple(c.chunk_id for c in doc_chunks),
                content_digests={c.point_id: c.content_digest for c in doc_chunks},
                reused_existing_points=True,
            )

        existing_point_ids = {str(rec.id) for rec in existing_records}
        reused_existing = bool(existing_point_ids) and existing_point_ids == expected_point_ids

        # Remove any stale draft/archived points for this exact version that are no longer in set.
        stale_point_ids = sorted(existing_point_ids - expected_point_ids)
        if stale_point_ids:
            await self._collection_manager.client.delete(
                collection_name=target,
                points_selector=models.PointIdsList(points=list(stale_point_ids)),
                wait=True,
            )

        # Embed & encode in deterministic batches, always writing status="draft".
        for start in range(0, len(doc_chunks), self._batch_size):
            batch_chunks = doc_chunks[start : start + self._batch_size]
            dense_vectors = await self._embedding_provider.embed_texts(
                [c.content for c in batch_chunks]
            )
            if len(dense_vectors) != len(batch_chunks):
                raise KnowledgeIndexError(
                    f"Embedding count mismatch for {document_id}@{version}: "
                    f"expected {len(batch_chunks)}, got {len(dense_vectors)}"
                )

            points: list[models.PointStruct] = []
            for chunk, dense_vec in zip(batch_chunks, dense_vectors, strict=True):
                sparse_vec = self._sparse_encoder.encode_document(chunk.content)
                payload = chunk.to_qdrant_payload()
                payload["status"] = "draft"
                payload["effective_from"] = parsed.metadata.effective_from
                payload["effective_to"] = parsed.metadata.effective_to
                points.append(
                    models.PointStruct(
                        id=chunk.point_id,
                        vector={
                            DENSE_VECTOR_NAME: dense_vec,
                            SPARSE_VECTOR_NAME: models.SparseVector(
                                indices=list(sparse_vec.indices),
                                values=list(sparse_vec.values),
                            ),
                        },
                        payload=payload,
                    )
                )

            await self._collection_manager.client.upsert(
                collection_name=target,
                points=points,
                wait=True,
            )

        # Mandatory readback verification against expected chunk set, metadata, and digests.
        verification = await self.readback_verify_version(
            document_id=document_id,
            version=version,
            expected_chunks=doc_chunks,
            expected_status="draft",
            expected_effective_from=parsed.metadata.effective_from,
            expected_effective_to=parsed.metadata.effective_to,
            collection_name=target,
        )
        if not verification.ok:
            raise ReadbackVerificationError(
                f"Draft readback verification failed for {document_id}@{version}: "
                f"missing={len(verification.missing_point_ids)}, "
                f"unexpected={len(verification.unexpected_point_ids)}, "
                f"mismatches={len(verification.mismatched_fields)}",
                result=verification,
            )

        logger.info(
            "knowledge_draft_ingested",
            document_id=document_id,
            version=version,
            chunk_count=len(doc_chunks),
            reused_existing_points=reused_existing,
            collection=target,
        )
        return IndexedVersionReport(
            document_id=document_id,
            version=version,
            status="draft",
            chunk_count=len(doc_chunks),
            point_ids=tuple(sorted(expected_point_ids)),
            chunk_ids=tuple(c.chunk_id for c in doc_chunks),
            content_digests={c.point_id: c.content_digest for c in doc_chunks},
            reused_existing_points=reused_existing,
        )

    async def ingest_manifest_document(
        self,
        parsed: ParsedDocument,
        manifest: KnowledgeManifest,
        *,
        collection_name: str | None = None,
    ) -> IndexedVersionReport:
        """Validate chunks against a KnowledgeManifest before idempotent draft ingestion."""
        document_id = parsed.metadata.document_id
        version = parsed.metadata.version
        manifest_chunks = [
            entry
            for entry in manifest.chunks
            if entry.document_id == document_id and entry.version == version
        ]
        if not manifest_chunks:
            raise KnowledgeIndexError(
                f"Document {document_id}@{version} not found in KnowledgeManifest"
            )

        doc_chunks = self._chunker.chunk_document(parsed)
        expected_by_point = {entry.point_id: entry for entry in manifest_chunks}
        actual_by_point = {chunk.point_id: chunk for chunk in doc_chunks}
        if set(expected_by_point.keys()) != set(actual_by_point.keys()):
            raise KnowledgeIndexError(
                f"Chunk set for {document_id}@{version} does not match KnowledgeManifest"
            )
        for point_id, entry in expected_by_point.items():
            chunk = actual_by_point[point_id]
            if (
                chunk.chunk_id != entry.chunk_id
                or chunk.content_digest != entry.content_digest
                or chunk.section_path != entry.section_path
                or chunk.chunk_index != entry.chunk_index
            ):
                raise KnowledgeIndexError(
                    f"Chunk metadata/digest mismatch against KnowledgeManifest for "
                    f"{document_id}@{version} point {point_id}"
                )

        return await self.ingest_draft(parsed, collection_name=collection_name, chunks=doc_chunks)

    async def readback_verify_version(
        self,
        *,
        document_id: str,
        version: str,
        expected_chunks: Sequence[DocumentChunk | ManifestChunkEntry | ExpectedChunkSpec],
        expected_status: VersionStatus,
        expected_effective_from: int,
        expected_effective_to: int | None,
        collection_name: str | None = None,
    ) -> ReadbackVerificationResult:
        """Read back all Qdrant points for (document_id, version) and verify completeness."""
        target = collection_name or self._collection_manager.collection_name
        specs = [
            c if isinstance(c, ExpectedChunkSpec) else ExpectedChunkSpec.from_chunk(c)
            for c in expected_chunks
        ]
        try:
            records = await scroll_document_points(
                self._collection_manager.client,
                target,
                document_id=document_id,
                version=version,
                timeout=self._readback_timeout,
            )
        except TimeoutError as exc:
            raise ReadbackVerificationError(
                f"Readback timed out for {document_id}@{version} after {self._readback_timeout}s"
            ) from exc

        return verify_version_records(
            records,
            specs,
            document_id=document_id,
            version=version,
            expected_status=expected_status,
            expected_effective_from=expected_effective_from,
            expected_effective_to=expected_effective_to,
        )


__all__ = [
    "REQUIRED_PAYLOAD_FIELDS",
    "ExpectedChunkSpec",
    "IndexedVersionReport",
    "KnowledgeIndexError",
    "KnowledgeIndexer",
    "PublishedVersionImmutableError",
    "ReadbackVerificationError",
    "ReadbackVerificationResult",
    "VersionStatus",
    "scroll_document_points",
    "verify_version_records",
]
