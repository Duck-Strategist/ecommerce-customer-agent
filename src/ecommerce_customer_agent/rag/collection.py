"""Qdrant collection isolation, vector-space binding, and lifecycle helpers (SPEC §4.2)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.observability.masking import mask_text
from ecommerce_customer_agent.rag.providers import (
    DenseEmbeddingProvider,
    RerankProvider,
    create_embedding_provider,
    create_rerank_provider,
)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse_bm25"
BINDING_METADATA_POINT_ID = str(
    uuid.uuid5(uuid.NAMESPACE_DNS, "ecommerce-customer-agent.qdrant.collection-binding")
)
BINDING_RECORD_TYPE = "collection_binding"
BINDING_RECORD_STATUS = "system_metadata"

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(value: str, *, max_len: int = 24) -> str:
    slug = _SLUG_RE.sub("_", value.strip().lower()).strip("_")
    return (slug or "x")[:max_len].strip("_") or "x"


class RAGCollectionError(RuntimeError):
    """Base error for Qdrant collection lifecycle and binding checks."""

    def __init__(self, message: str) -> None:
        super().__init__(mask_text(message))


class CollectionNotFoundError(RAGCollectionError):
    """Raised when an expected Qdrant collection does not exist."""


class CollectionBindingMismatchError(RAGCollectionError):
    """Raised when a Qdrant collection's vector schema or binding metadata mismatches."""


@dataclass(frozen=True, slots=True)
class VectorSpaceBinding:
    """Explicit vector-space identity bound to every Qdrant collection (SPEC §4.2)."""

    embedding_provider: str
    embedding_model: str
    vector_dim: int
    sparse_encoder_version: str

    def __post_init__(self) -> None:
        if not self.embedding_provider.strip():
            raise ValueError("embedding_provider must not be empty")
        if not self.embedding_model.strip():
            raise ValueError("embedding_model must not be empty")
        if self.vector_dim <= 0:
            raise ValueError("vector_dim must be positive")
        if not self.sparse_encoder_version.strip():
            raise ValueError("sparse_encoder_version must not be empty")

    @classmethod
    def from_settings(cls, settings: Settings) -> VectorSpaceBinding:
        """Build a VectorSpaceBinding from runtime Settings."""
        return cls(
            embedding_provider=settings.embedding_provider.strip().lower(),
            embedding_model=settings.embedding_model.strip(),
            vector_dim=settings.embedding_vector_dim,
            sparse_encoder_version=settings.sparse_encoder_version.strip(),
        )

    @property
    def canonical_dict(self) -> dict[str, Any]:
        return {
            "embedding_provider": self.embedding_provider.strip().lower(),
            "embedding_model": self.embedding_model.strip(),
            "vector_dim": self.vector_dim,
            "sparse_encoder_version": self.sparse_encoder_version.strip(),
        }

    @property
    def fingerprint(self) -> str:
        """Deterministic 12-hex-char digest of the full vector-space binding tuple."""
        serialized = json.dumps(self.canonical_dict, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:12]

    def build_collection_name(
        self,
        prefix: str = "eca_kb",
        *,
        generation: str | None = None,
        test_namespace: str | None = None,
    ) -> str:
        """Build a deterministic collection name bound to this vector space."""
        parts = [
            _slugify(prefix, max_len=24),
            _slugify(self.embedding_provider, max_len=16),
            _slugify(self.embedding_model, max_len=24),
            f"{self.vector_dim}d",
            _slugify(self.sparse_encoder_version, max_len=20),
            self.fingerprint,
        ]
        if generation is not None:
            parts.append(_slugify(generation, max_len=16))
        if test_namespace is not None:
            parts.append(f"t_{_slugify(test_namespace, max_len=16)}")
        return "__".join(parts)

    def to_metadata_payload(self) -> dict[str, Any]:
        """Serialize binding metadata for storage inside the collection."""
        return {
            "_record_type": BINDING_RECORD_TYPE,
            "status": BINDING_RECORD_STATUS,
            **self.canonical_dict,
            "binding_fingerprint": self.fingerprint,
        }

    @classmethod
    def from_metadata_payload(cls, payload: Mapping[str, Any]) -> VectorSpaceBinding:
        """Parse and validate binding metadata stored in a collection."""
        if payload.get("_record_type") != BINDING_RECORD_TYPE:
            raise CollectionBindingMismatchError(
                "Collection binding metadata record is missing or malformed"
            )
        provider = payload.get("embedding_provider")
        model = payload.get("embedding_model")
        dim = payload.get("vector_dim")
        sparse_version = payload.get("sparse_encoder_version")
        stored_fp = payload.get("binding_fingerprint")

        if (
            not isinstance(provider, str)
            or not isinstance(model, str)
            or not isinstance(dim, int)
            or isinstance(dim, bool)
            or not isinstance(sparse_version, str)
            or not isinstance(stored_fp, str)
        ):
            raise CollectionBindingMismatchError(
                "Collection binding metadata has invalid field types"
            )

        parsed = cls(
            embedding_provider=provider.strip().lower(),
            embedding_model=model.strip(),
            vector_dim=dim,
            sparse_encoder_version=sparse_version.strip(),
        )
        if parsed.fingerprint != stored_fp:
            raise CollectionBindingMismatchError("Collection binding metadata fingerprint mismatch")
        return parsed


def create_qdrant_client(settings: Settings) -> AsyncQdrantClient:
    """Create an AsyncQdrantClient from application settings."""
    api_key = (
        settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key is not None else None
    )
    return AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=api_key,
        timeout=max(1, int(math.ceil(settings.qdrant_timeout))),
        check_compatibility=False,
    )


class QdrantCollectionManager:
    """Manages Qdrant collection creation, health checks, and vector-space verification."""

    def __init__(
        self,
        client: AsyncQdrantClient,
        binding: VectorSpaceBinding,
        *,
        collection_prefix: str = "eca_kb",
        collection_name: str | None = None,
        healthcheck_timeout: float = 3.0,
        owns_client: bool = False,
    ) -> None:
        self._client = client
        self._binding = binding
        self._collection_prefix = collection_prefix
        self._collection_name = collection_name or binding.build_collection_name(collection_prefix)
        self._healthcheck_timeout = healthcheck_timeout
        self._owns_client = owns_client

    @property
    def client(self) -> AsyncQdrantClient:
        return self._client

    @property
    def binding(self) -> VectorSpaceBinding:
        return self._binding

    @property
    def collection_name(self) -> str:
        return self._collection_name

    async def check_health(self) -> bool:
        """Probe Qdrant availability within the configured healthcheck timeout."""
        try:
            await asyncio.wait_for(
                self._client.get_collections(),
                timeout=self._healthcheck_timeout,
            )
            return True
        except Exception:
            return False

    async def create_collection(self, collection_name: str | None = None) -> str:
        """Create a new Qdrant collection bound to the configured vector space."""
        target = collection_name or self._collection_name
        await self._client.create_collection(
            collection_name=target,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=self._binding.vector_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        await self._client.upsert(
            collection_name=target,
            points=[
                models.PointStruct(
                    id=BINDING_METADATA_POINT_ID,
                    vector={},
                    payload=self._binding.to_metadata_payload(),
                )
            ],
            wait=True,
        )
        await self.verify_collection(target)
        return target

    async def ensure_collection(self, collection_name: str | None = None) -> str:
        """Verify an existing collection's binding or create it if absent."""
        target = collection_name or self._collection_name
        exists = await self._client.collection_exists(collection_name=target)
        if exists:
            await self.verify_collection(target)
            return target
        return await self.create_collection(target)

    async def create_rebuild_collection(
        self,
        *,
        generation: str | None = None,
        test_namespace: str | None = None,
    ) -> str:
        """Create a brand-new isolated collection for full index rebuilds or tests."""
        gen = generation or f"r{uuid.uuid4().hex[:8]}"
        target = self._binding.build_collection_name(
            self._collection_prefix,
            generation=gen,
            test_namespace=test_namespace,
        )
        return await self.create_collection(target)

    async def verify_collection(self, collection_name: str | None = None) -> None:
        """Verify dense/sparse schema and stored binding metadata before any read/write."""
        target = collection_name or self._collection_name
        exists = await self._client.collection_exists(collection_name=target)
        if not exists:
            raise CollectionNotFoundError(f"Qdrant collection does not exist: {target!r}")

        info = await self._client.get_collection(collection_name=target)
        self._verify_schema(target, info)

        records = await self._client.retrieve(
            collection_name=target,
            ids=[BINDING_METADATA_POINT_ID],
            with_payload=True,
            with_vectors=False,
        )
        if not records or records[0].payload is None:
            raise CollectionBindingMismatchError(
                f"Qdrant collection {target!r} is missing vector-space binding metadata"
            )

        stored_binding = VectorSpaceBinding.from_metadata_payload(records[0].payload)
        if stored_binding != self._binding:
            raise CollectionBindingMismatchError(
                f"Qdrant collection {target!r} binding mismatch: "
                f"expected ({self._binding.embedding_provider}, {self._binding.embedding_model}, "
                f"{self._binding.vector_dim}, {self._binding.sparse_encoder_version}), "
                f"found ({stored_binding.embedding_provider}, {stored_binding.embedding_model}, "
                f"{stored_binding.vector_dim}, {stored_binding.sparse_encoder_version})"
            )

    async def verify_before_read(self, collection_name: str | None = None) -> None:
        """Gate read/search operations on strict collection binding verification."""
        await self.verify_collection(collection_name)

    async def verify_before_write(self, collection_name: str | None = None) -> None:
        """Gate index/publish write operations on strict collection binding verification."""
        await self.verify_collection(collection_name)

    def _verify_schema(self, collection_name: str, info: models.CollectionInfo) -> None:
        params = info.config.params
        vectors = params.vectors
        if not isinstance(vectors, Mapping) or DENSE_VECTOR_NAME not in vectors:
            raise CollectionBindingMismatchError(
                f"Qdrant collection {collection_name!r} is missing named dense vector "
                f"{DENSE_VECTOR_NAME!r}"
            )
        dense_params = vectors[DENSE_VECTOR_NAME]
        if dense_params.size != self._binding.vector_dim:
            raise CollectionBindingMismatchError(
                f"Qdrant collection {collection_name!r} dense vector dimension mismatch: "
                f"expected {self._binding.vector_dim}, found {dense_params.size}"
            )
        if dense_params.distance != models.Distance.COSINE:
            raise CollectionBindingMismatchError(
                f"Qdrant collection {collection_name!r} dense vector distance mismatch: "
                f"expected Cosine, found {dense_params.distance}"
            )

        sparse_vectors = params.sparse_vectors
        if not isinstance(sparse_vectors, Mapping) or SPARSE_VECTOR_NAME not in sparse_vectors:
            raise CollectionBindingMismatchError(
                f"Qdrant collection {collection_name!r} is missing named sparse vector "
                f"{SPARSE_VECTOR_NAME!r}"
            )
        sparse_params = sparse_vectors[SPARSE_VECTOR_NAME]
        if sparse_params.modifier != models.Modifier.IDF:
            raise CollectionBindingMismatchError(
                f"Qdrant collection {collection_name!r} sparse vector {SPARSE_VECTOR_NAME!r} "
                f"must use Modifier.IDF, found {sparse_params.modifier}"
            )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.close()


class RAGPlatform:
    """Lifecycle container for Qdrant and model provider clients when RAG is enabled."""

    def __init__(
        self,
        *,
        qdrant_client: AsyncQdrantClient,
        collection_manager: QdrantCollectionManager,
        embedding_provider: DenseEmbeddingProvider,
        rerank_provider: RerankProvider,
    ) -> None:
        self.qdrant_client = qdrant_client
        self.collection_manager = collection_manager
        self.embedding_provider = embedding_provider
        self.rerank_provider = rerank_provider

    @classmethod
    def from_settings(cls, settings: Settings) -> RAGPlatform:
        """Construct all async RAG platform clients from runtime Settings."""
        client = create_qdrant_client(settings)
        binding = VectorSpaceBinding.from_settings(settings)
        collection_manager = QdrantCollectionManager(
            client,
            binding,
            collection_prefix=settings.qdrant_collection_prefix,
            healthcheck_timeout=settings.qdrant_healthcheck_timeout,
            owns_client=False,
        )
        return cls(
            qdrant_client=client,
            collection_manager=collection_manager,
            embedding_provider=create_embedding_provider(settings),
            rerank_provider=create_rerank_provider(settings),
        )

    async def check_qdrant_health(self) -> bool:
        """Probe Qdrant health safely for /healthz."""
        return await self.collection_manager.check_health()

    async def aclose(self) -> None:
        """Close all managed async clients safely."""
        errors: list[Exception] = []
        for closer in (
            self.embedding_provider.aclose,
            self.rerank_provider.aclose,
            self.qdrant_client.close,
        ):
            try:
                await closer()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise errors[0]
