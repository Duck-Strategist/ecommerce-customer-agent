"""Unit tests for Qdrant collection isolation and vector-space binding verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from qdrant_client import models

from ecommerce_customer_agent.rag.collection import (
    BINDING_METADATA_POINT_ID,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    CollectionBindingMismatchError,
    CollectionNotFoundError,
    QdrantCollectionManager,
    VectorSpaceBinding,
)


@dataclass
class _FakeRecord:
    id: str
    payload: dict[str, Any] | None


class _FakeCollectionParams:
    def __init__(self, vectors: Any, sparse_vectors: Any) -> None:
        self.vectors = vectors
        self.sparse_vectors = sparse_vectors


class _FakeCollectionConfig:
    def __init__(self, params: _FakeCollectionParams) -> None:
        self.params = params


class _FakeCollectionInfo:
    def __init__(self, vectors: Any, sparse_vectors: Any) -> None:
        self.config = _FakeCollectionConfig(_FakeCollectionParams(vectors, sparse_vectors))


class _InMemoryAsyncQdrantClient:
    """Minimal in-memory fake for AsyncQdrantClient collection-management unit tests."""

    def __init__(self, *, healthy: bool = True) -> None:
        self._healthy = healthy
        self._collections: dict[str, _FakeCollectionInfo] = {}
        self._points: dict[str, dict[str, dict[str, Any]]] = {}

    async def get_collections(self) -> list[str]:
        if not self._healthy:
            raise RuntimeError("qdrant unavailable")
        return list(self._collections.keys())

    async def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self._collections

    async def create_collection(
        self,
        *,
        collection_name: str,
        vectors_config: Any,
        sparse_vectors_config: Any,
    ) -> bool:
        self._collections[collection_name] = _FakeCollectionInfo(
            vectors_config, sparse_vectors_config
        )
        self._points[collection_name] = {}
        return True

    async def get_collection(self, collection_name: str) -> _FakeCollectionInfo:
        return self._collections[collection_name]

    async def upsert(
        self,
        *,
        collection_name: str,
        points: list[models.PointStruct],
        wait: bool = True,
    ) -> None:
        _ = wait
        store = self._points[collection_name]
        for pt in points:
            store[str(pt.id)] = dict(pt.payload or {})

    async def retrieve(
        self,
        *,
        collection_name: str,
        ids: list[str],
        with_payload: bool = True,
        with_vectors: bool = False,
    ) -> list[_FakeRecord]:
        _ = (with_payload, with_vectors)
        store = self._points.get(collection_name, {})
        return [_FakeRecord(id=pid, payload=store[pid]) for pid in ids if pid in store]

    async def close(self) -> None:
        return None


def _default_binding() -> VectorSpaceBinding:
    return VectorSpaceBinding(
        embedding_provider="siliconflow",
        embedding_model="BAAI/bge-m3",
        vector_dim=1024,
        sparse_encoder_version="zh-3c-crc32-v1",
    )


def test_same_dimension_different_model_produces_distinct_collection_name() -> None:
    bge = _default_binding()
    dashscope_same_dim = VectorSpaceBinding(
        embedding_provider="dashscope",
        embedding_model="text-embedding-v3",
        vector_dim=1024,
        sparse_encoder_version="zh-3c-crc32-v1",
    )
    different_sparse = VectorSpaceBinding(
        embedding_provider="siliconflow",
        embedding_model="BAAI/bge-m3",
        vector_dim=1024,
        sparse_encoder_version="zh-3c-crc32-v2",
    )

    assert bge.fingerprint != dashscope_same_dim.fingerprint
    assert bge.build_collection_name("eca_kb") != dashscope_same_dim.build_collection_name("eca_kb")
    assert bge.fingerprint != different_sparse.fingerprint
    assert bge.build_collection_name("eca_kb") != different_sparse.build_collection_name("eca_kb")


async def test_collection_manager_creates_and_verifies_binding() -> None:
    fake_client: Any = _InMemoryAsyncQdrantClient()
    binding = _default_binding()
    manager = QdrantCollectionManager(fake_client, binding, collection_prefix="eca_kb")

    name = await manager.ensure_collection()
    assert name == manager.collection_name
    await manager.verify_before_read()
    await manager.verify_before_write()


async def test_collection_manager_rejects_same_dim_different_model_on_read_and_write() -> None:
    fake_client: Any = _InMemoryAsyncQdrantClient()
    bge_manager = QdrantCollectionManager(fake_client, _default_binding())
    collection_name = await bge_manager.create_collection()

    other_model_binding = VectorSpaceBinding(
        embedding_provider="siliconflow",
        embedding_model="text-embedding-v3",
        vector_dim=1024,
        sparse_encoder_version="zh-3c-crc32-v1",
    )
    other_manager = QdrantCollectionManager(
        fake_client,
        other_model_binding,
        collection_name=collection_name,
    )

    with pytest.raises(CollectionBindingMismatchError, match="binding mismatch"):
        await other_manager.verify_before_read()

    with pytest.raises(CollectionBindingMismatchError, match="binding mismatch"):
        await other_manager.verify_before_write()


async def test_collection_manager_rejects_wrong_sparse_encoder_version() -> None:
    fake_client: Any = _InMemoryAsyncQdrantClient()
    v1_manager = QdrantCollectionManager(fake_client, _default_binding())
    collection_name = await v1_manager.create_collection()

    v2_binding = VectorSpaceBinding(
        embedding_provider="siliconflow",
        embedding_model="BAAI/bge-m3",
        vector_dim=1024,
        sparse_encoder_version="zh-3c-crc32-v2",
    )
    v2_manager = QdrantCollectionManager(
        fake_client,
        v2_binding,
        collection_name=collection_name,
    )

    with pytest.raises(CollectionBindingMismatchError, match="binding mismatch"):
        await v2_manager.verify_before_read()


async def test_collection_manager_rejects_missing_idf_modifier() -> None:
    fake_client: Any = _InMemoryAsyncQdrantClient()
    binding = _default_binding()
    name = "bad_sparse_collection"
    await fake_client.create_collection(
        collection_name=name,
        vectors_config={
            DENSE_VECTOR_NAME: models.VectorParams(size=1024, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: models.SparseVectorParams(modifier=models.Modifier.NONE)
        },
    )
    await fake_client.upsert(
        collection_name=name,
        points=[
            models.PointStruct(
                id=BINDING_METADATA_POINT_ID,
                vector={},
                payload=binding.to_metadata_payload(),
            )
        ],
    )

    manager = QdrantCollectionManager(fake_client, binding, collection_name=name)
    with pytest.raises(CollectionBindingMismatchError, match="Modifier.IDF"):
        await manager.verify_before_write()


async def test_collection_manager_rejects_wrong_distance_and_wrong_dim() -> None:
    fake_client: Any = _InMemoryAsyncQdrantClient()
    binding = _default_binding()

    await fake_client.create_collection(
        collection_name="wrong_distance",
        vectors_config={
            DENSE_VECTOR_NAME: models.VectorParams(size=1024, distance=models.Distance.DOT)
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )
    manager = QdrantCollectionManager(fake_client, binding, collection_name="wrong_distance")
    with pytest.raises(CollectionBindingMismatchError, match="distance mismatch"):
        await manager.verify_before_read()

    await fake_client.create_collection(
        collection_name="wrong_dim",
        vectors_config={
            DENSE_VECTOR_NAME: models.VectorParams(size=768, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )
    dim_manager = QdrantCollectionManager(fake_client, binding, collection_name="wrong_dim")
    with pytest.raises(CollectionBindingMismatchError, match="dimension mismatch"):
        await dim_manager.verify_before_read()


async def test_collection_manager_rejects_missing_collection_and_missing_metadata() -> None:
    fake_client: Any = _InMemoryAsyncQdrantClient()
    binding = _default_binding()
    manager = QdrantCollectionManager(fake_client, binding, collection_name="does_not_exist")

    with pytest.raises(CollectionNotFoundError):
        await manager.verify_before_read()

    await fake_client.create_collection(
        collection_name="no_meta",
        vectors_config={
            DENSE_VECTOR_NAME: models.VectorParams(size=1024, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )
    no_meta_manager = QdrantCollectionManager(fake_client, binding, collection_name="no_meta")
    with pytest.raises(CollectionBindingMismatchError, match="missing vector-space binding"):
        await no_meta_manager.verify_before_read()


async def test_collection_manager_rebuild_creates_distinct_collection() -> None:
    fake_client: Any = _InMemoryAsyncQdrantClient()
    manager = QdrantCollectionManager(fake_client, _default_binding(), collection_prefix="eca_kb")
    original = await manager.create_collection()
    rebuilt = await manager.create_rebuild_collection(generation="g2")

    assert rebuilt != original
    assert await fake_client.collection_exists(original)
    assert await fake_client.collection_exists(rebuilt)
    await manager.verify_before_read(rebuilt)


async def test_collection_manager_healthcheck_reports_bool() -> None:
    healthy_client: Any = _InMemoryAsyncQdrantClient(healthy=True)
    unhealthy_client: Any = _InMemoryAsyncQdrantClient(healthy=False)

    assert await QdrantCollectionManager(healthy_client, _default_binding()).check_health() is True
    assert (
        await QdrantCollectionManager(unhealthy_client, _default_binding()).check_health() is False
    )
