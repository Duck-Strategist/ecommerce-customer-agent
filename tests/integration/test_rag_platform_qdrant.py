"""Integration tests for Qdrant collection isolation and /healthz (offline, fixed vectors)."""

from __future__ import annotations

import uuid

import httpx
import pytest
from qdrant_client import AsyncQdrantClient, models

from ecommerce_customer_agent.api.app import create_app
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.session import DatabaseManager
from ecommerce_customer_agent.rag.collection import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    CollectionBindingMismatchError,
    QdrantCollectionManager,
    RAGPlatform,
    VectorSpaceBinding,
)


class _HealthyFakeDB(DatabaseManager):
    async def check_health(self) -> bool:
        return True

    async def dispose(self) -> None:
        return None


async def test_qdrant_isolated_collection_binding_and_mismatch_rejection(
    isolated_qdrant_collection: QdrantCollectionManager,
    qdrant_test_client: AsyncQdrantClient,
) -> None:
    manager = isolated_qdrant_collection
    collection_name = manager.collection_name

    # Verify schema and binding metadata on real Qdrant
    await manager.verify_before_write()
    await manager.verify_before_read()

    # Upsert a fixed local 1024d dense + deterministic sparse vector (zero cloud API calls)
    point_id = str(uuid.uuid4())
    fixed_dense = [0.01] * 1024
    fixed_sparse = models.SparseVector(indices=[101, 202], values=[0.6, 0.4])
    await qdrant_test_client.upsert(
        collection_name=collection_name,
        points=[
            models.PointStruct(
                id=point_id,
                vector={
                    DENSE_VECTOR_NAME: fixed_dense,
                    SPARSE_VECTOR_NAME: fixed_sparse,
                },
                payload={
                    "document_id": "doc-test-01",
                    "version": "2026.12.v1",
                    "status": "published",
                },
            )
        ],
        wait=True,
    )

    # Same dimension (1024) but different embedding model must be rejected before read/write
    wrong_model_manager = QdrantCollectionManager(
        qdrant_test_client,
        VectorSpaceBinding(
            embedding_provider="dashscope",
            embedding_model="text-embedding-v3",
            vector_dim=1024,
            sparse_encoder_version="zh-3c-crc32-v1",
        ),
        collection_name=collection_name,
    )
    with pytest.raises(CollectionBindingMismatchError, match="binding mismatch"):
        await wrong_model_manager.verify_before_read()
    with pytest.raises(CollectionBindingMismatchError, match="binding mismatch"):
        await wrong_model_manager.verify_before_write()

    # Different sparse encoder version must also be rejected
    wrong_sparse_manager = QdrantCollectionManager(
        qdrant_test_client,
        VectorSpaceBinding(
            embedding_provider="dashscope",
            embedding_model="qwen3.7-text-embedding-flash",
            vector_dim=1024,
            sparse_encoder_version="zh-3c-crc32-v2",
        ),
        collection_name=collection_name,
    )
    with pytest.raises(CollectionBindingMismatchError, match="binding mismatch"):
        await wrong_sparse_manager.verify_before_read()


async def test_qdrant_rebuild_collection_creates_distinct_verified_space(
    isolated_qdrant_collection: QdrantCollectionManager,
    qdrant_test_client: AsyncQdrantClient,
) -> None:
    rebuilt_name = await isolated_qdrant_collection.create_rebuild_collection(
        test_namespace=uuid.uuid4().hex[:8]
    )
    try:
        assert rebuilt_name != isolated_qdrant_collection.collection_name
        await isolated_qdrant_collection.verify_before_read(rebuilt_name)
    finally:
        if await qdrant_test_client.collection_exists(collection_name=rebuilt_name):
            await qdrant_test_client.delete_collection(collection_name=rebuilt_name)


async def test_healthz_with_real_qdrant_when_rag_enabled(test_qdrant_url: str) -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        rag_enabled=True,
        qdrant_url=test_qdrant_url,
    )
    rag_platform = RAGPlatform.from_settings(settings)
    try:
        app = create_app(
            settings,
            db_manager=_HealthyFakeDB(settings),
            rag_platform=rag_platform,
            configure_log=False,
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/healthz")

        assert resp.status_code == 200
        assert resp.json() == {
            "status": "ok",
            "components": {
                "postgres": "ok",
                "qdrant": "ok",
                "langfuse": "disabled",
            },
        }
    finally:
        await rag_platform.aclose()
