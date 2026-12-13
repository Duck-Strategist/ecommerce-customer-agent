"""Real Qdrant integration tests for draft ingestion, scheduled publishing, and fault recovery.

Uses ``isolated_qdrant_collection``, fixed deterministic 1024d local vectors
(zero cloud API calls), and PR-03.5's knowledge base & ``knowledge_manifest.json``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from qdrant_client import AsyncQdrantClient, models

from ecommerce_customer_agent.rag.chunker import (
    KnowledgeManifest,
    MarkdownKnowledgeChunker,
    ParsedDocument,
    parse_and_validate_document,
)
from ecommerce_customer_agent.rag.collection import QdrantCollectionManager
from ecommerce_customer_agent.rag.indexer import (
    KnowledgeIndexer,
    PublishedVersionImmutableError,
    scroll_document_points,
)
from ecommerce_customer_agent.rag.publisher import (
    ConcurrentPublishError,
    KnowledgePublisher,
)

KB_ROOT = Path("data/knowledge_base")
MANIFEST_PATH = Path("evals/datasets/m2/knowledge_manifest.json")


class _DeterministicLocalEmbeddingProvider:
    """Offline 1024d deterministic embedding provider matching SiliconFlow BAAI/bge-m3 binding."""

    @property
    def provider_name(self) -> str:
        return "siliconflow"

    @property
    def model_name(self) -> str:
        return "BAAI/bge-m3"

    @property
    def vector_dim(self) -> int:
        return 1024

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            # Deterministic unit-ish 1024d vector derived from sha256 bytes.
            base = [((digest[i % len(digest)] / 255.0) - 0.5) for i in range(1024)]
            vectors.append(base)
        return vectors

    async def aclose(self) -> None:
        return None


def _load_m2_kb_and_manifest() -> tuple[dict[tuple[str, str], ParsedDocument], KnowledgeManifest]:
    chunker = MarkdownKnowledgeChunker()
    parsed_docs, _, _ = chunker.load_directory(KB_ROOT)
    by_key = {(d.metadata.document_id, d.metadata.version): d for d in parsed_docs}
    manifest = KnowledgeManifest.model_validate(
        json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    )
    return by_key, manifest


async def _query_visible_versions_in_qdrant(
    client: AsyncQdrantClient,
    collection_name: str,
    publisher: KnowledgePublisher,
    *,
    document_id: str,
    as_of: int,
) -> set[str]:
    """Read real Qdrant points and filter via persisted PublishManifest at fixed UTC ``as_of``."""
    manifest = await publisher.load_manifest(collection_name)
    records = await scroll_document_points(
        client,
        collection_name,
        document_id=document_id,
    )
    visible: set[str] = set()
    for rec in records:
        payload = rec.payload or {}
        if manifest.is_candidate_valid(payload, as_of=as_of, point_id=str(rec.id)):
            ver = payload.get("version")
            if isinstance(ver, str):
                visible.add(ver)
    return visible


async def test_fixed_clock_scheduled_switch_and_post_t_archiving(
    isolated_qdrant_collection: QdrantCollectionManager,
    qdrant_test_client: AsyncQdrantClient,
) -> None:
    docs_by_key, kb_manifest = _load_m2_kb_and_manifest()
    doc_id = "kb-prod-nova-x1-pro-manual"
    old_ver = "2026.12.v1"
    new_ver = "2027.01.v2"
    switch_t = 1798761600  # 2027-01-01T00:00:00Z (matches M2-RAG-001)

    v1_doc = docs_by_key[(doc_id, old_ver)]
    v2_doc = docs_by_key[(doc_id, new_ver)]
    v1_chunks = [c for c in kb_manifest.chunks if c.document_id == doc_id and c.version == old_ver]
    v2_chunks = [c for c in kb_manifest.chunks if c.document_id == doc_id and c.version == new_ver]

    indexer = KnowledgeIndexer(
        collection_manager=isolated_qdrant_collection,
        embedding_provider=_DeterministicLocalEmbeddingProvider(),
    )

    # 1. Ingest v1 as draft and publish initial version immediately (min_lead_seconds=0).
    v1_report = await indexer.ingest_manifest_document(v1_doc, kb_manifest)
    assert v1_report.status == "draft"
    assert v1_report.chunk_count == len(v1_chunks)

    clock = [switch_t - 120]
    publisher = KnowledgePublisher(
        collection_manager=isolated_qdrant_collection,
        now_fn=lambda: clock[0],
        min_verification_lead_seconds=30,
    )
    init_res = await publisher.schedule_publish(
        document_id=doc_id,
        new_version=old_ver,
        switch_at=v1_doc.metadata.effective_from,
        expected_chunks=v1_chunks,
        new_effective_to=None,
        min_lead_seconds=0,
    )
    assert init_res.outcome == "published"

    # 2. Ingest v2 as draft; draft must NOT be visible even at T+1!
    v2_report = await indexer.ingest_manifest_document(v2_doc, kb_manifest)
    assert v2_report.status == "draft"
    assert v2_report.chunk_count == len(v2_chunks)
    assert await _query_visible_versions_in_qdrant(
        qdrant_test_client,
        isolated_qdrant_collection.collection_name,
        publisher,
        document_id=doc_id,
        as_of=switch_t + 1,
    ) == {old_ver}

    # 3. Schedule publish of v2 at T (with clock at T - 120s).
    switch_res = await publisher.schedule_publish(
        document_id=doc_id,
        new_version=new_ver,
        switch_at=switch_t,
        expected_chunks=v2_chunks,
        new_effective_to=None,
    )
    assert switch_res.outcome == "published"
    assert switch_res.old_version == old_ver

    # 4. Verify visibility at T-1 (old), T (new), T+1 (new).
    assert await _query_visible_versions_in_qdrant(
        qdrant_test_client,
        isolated_qdrant_collection.collection_name,
        publisher,
        document_id=doc_id,
        as_of=switch_t - 1,
    ) == {old_ver}
    assert await _query_visible_versions_in_qdrant(
        qdrant_test_client,
        isolated_qdrant_collection.collection_name,
        publisher,
        document_id=doc_id,
        as_of=switch_t,
    ) == {new_ver}
    assert await _query_visible_versions_in_qdrant(
        qdrant_test_client,
        isolated_qdrant_collection.collection_name,
        publisher,
        document_id=doc_id,
        as_of=switch_t + 1,
    ) == {new_ver}

    # 5. Archive before T must skip; archive at/after T must archive v1 in Qdrant.
    clock[0] = switch_t - 1
    early_arch = await publisher.archive_after_switch(document_id=doc_id)
    assert early_arch.skipped_not_yet_due is True
    assert early_arch.archived_versions == ()

    clock[0] = switch_t
    due_arch = await publisher.archive_after_switch(document_id=doc_id)
    assert due_arch.archived_versions == (old_ver,)
    assert due_arch.quarantined is False

    # Verify v1 points in real Qdrant now have status == "archived".
    v1_records = await scroll_document_points(
        qdrant_test_client,
        isolated_qdrant_collection.collection_name,
        document_id=doc_id,
        version=old_ver,
    )
    assert len(v1_records) == len(v1_chunks)
    assert all((r.payload or {}).get("status") == "archived" for r in v1_records)


async def test_idempotent_draft_retry_and_published_immutability(
    isolated_qdrant_collection: QdrantCollectionManager,
    qdrant_test_client: AsyncQdrantClient,
) -> None:
    docs_by_key, kb_manifest = _load_m2_kb_and_manifest()
    doc_id = "kb-prod-nova-x1-pro-manual"
    ver = "2026.12.v1"
    v1_doc = docs_by_key[(doc_id, ver)]
    v1_chunks = [c for c in kb_manifest.chunks if c.document_id == doc_id and c.version == ver]

    indexer = KnowledgeIndexer(
        collection_manager=isolated_qdrant_collection,
        embedding_provider=_DeterministicLocalEmbeddingProvider(),
    )

    first = await indexer.ingest_manifest_document(v1_doc, kb_manifest)
    assert first.reused_existing_points is False

    # Idempotent retry reuses the exact same deterministic Point IDs.
    retry = await indexer.ingest_manifest_document(v1_doc, kb_manifest)
    assert retry.reused_existing_points is True
    assert retry.point_ids == first.point_ids

    # Publish v1.
    publisher = KnowledgePublisher(
        collection_manager=isolated_qdrant_collection,
        now_fn=lambda: 1796083200,
        min_verification_lead_seconds=0,
    )
    pub_res = await publisher.schedule_publish(
        document_id=doc_id,
        new_version=ver,
        switch_at=v1_doc.metadata.effective_from,
        expected_chunks=v1_chunks,
        min_lead_seconds=0,
    )
    assert pub_res.outcome == "published"

    # Attempt to overwrite the SAME published (document_id, version) with different content.
    mutated_raw = (
        f"---\n"
        f"document_id: {doc_id}\n"
        f"version: {ver}\n"
        f"status: draft\n"
        f"effective_from: {v1_doc.metadata.effective_from}\n"
        f"effective_to: null\n"
        f"product_model: {v1_doc.metadata.product_model}\n"
        f"doc_type: {v1_doc.metadata.doc_type}\n"
        f"---\n\n"
        f"# 修改后的冲突内容\n\n"
        f"这是试图覆盖已发布同版本的不同正文内容。\n"
    )
    mutated_doc = parse_and_validate_document(mutated_raw, source_path="mutated.md")
    with pytest.raises(PublishedVersionImmutableError):
        await indexer.ingest_draft(mutated_doc)

    # Verify original published points in Qdrant were untouched.
    records = await scroll_document_points(
        qdrant_test_client,
        isolated_qdrant_collection.collection_name,
        document_id=doc_id,
        version=ver,
    )
    assert {str(r.id) for r in records} == set(first.point_ids)
    assert all((r.payload or {}).get("status") == "published" for r in records)


async def test_fault_injection_partial_write_missing_chunk_and_concurrent_publish(
    isolated_qdrant_collection: QdrantCollectionManager,
    qdrant_test_client: AsyncQdrantClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docs_by_key, kb_manifest = _load_m2_kb_and_manifest()
    doc_id = "kb-prod-nova-x1-pro-manual"
    old_ver = "2026.12.v1"
    new_ver = "2027.01.v2"
    switch_t = 1798761600

    v1_doc = docs_by_key[(doc_id, old_ver)]
    v2_doc = docs_by_key[(doc_id, new_ver)]
    v1_chunks = [c for c in kb_manifest.chunks if c.document_id == doc_id and c.version == old_ver]
    v2_chunks = [c for c in kb_manifest.chunks if c.document_id == doc_id and c.version == new_ver]
    assert len(v2_chunks) >= 2

    indexer = KnowledgeIndexer(
        collection_manager=isolated_qdrant_collection,
        embedding_provider=_DeterministicLocalEmbeddingProvider(),
    )
    await indexer.ingest_manifest_document(v1_doc, kb_manifest)
    await indexer.ingest_manifest_document(v2_doc, kb_manifest)

    publisher = KnowledgePublisher(
        collection_manager=isolated_qdrant_collection,
        now_fn=lambda: switch_t - 120,
        min_verification_lead_seconds=30,
    )
    assert (
        await publisher.schedule_publish(
            document_id=doc_id,
            new_version=old_ver,
            switch_at=v1_doc.metadata.effective_from,
            expected_chunks=v1_chunks,
            min_lead_seconds=0,
        )
    ).outcome == "published"

    # Fault 1: Partial write on new version (only update 1st point of new_ver) -> clean rollback.
    orig_set_payload = qdrant_test_client.set_payload
    partial_injected = {"done": False}

    async def _partial_set_payload(**kwargs: Any) -> Any:
        payload = kwargs.get("payload", {})
        points = kwargs.get("points", [])
        if (
            not partial_injected["done"]
            and payload.get("status") == "published"
            and len(points) > 1
        ):
            partial_injected["done"] = True
            kwargs["points"] = points[:1]
        return await orig_set_payload(**kwargs)

    monkeypatch.setattr(qdrant_test_client, "set_payload", _partial_set_payload)
    rb_res = await publisher.schedule_publish(
        document_id=doc_id,
        new_version=new_ver,
        switch_at=switch_t,
        expected_chunks=v2_chunks,
    )
    monkeypatch.setattr(qdrant_test_client, "set_payload", orig_set_payload)
    assert rb_res.outcome == "rolled_back"
    assert rb_res.quarantined is False
    # Old version must still be intact and visible even at switch_t.
    assert await _query_visible_versions_in_qdrant(
        qdrant_test_client,
        isolated_qdrant_collection.collection_name,
        publisher,
        document_id=doc_id,
        as_of=switch_t,
    ) == {old_ver}

    # Fault 2: Missing draft chunk -> rejected cleanly before mutating old version.
    await qdrant_test_client.delete(
        collection_name=isolated_qdrant_collection.collection_name,
        points_selector=models.PointIdsList(points=[v2_chunks[0].point_id]),
        wait=True,
    )
    missing_res = await publisher.schedule_publish(
        document_id=doc_id,
        new_version=new_ver,
        switch_at=switch_t,
        expected_chunks=v2_chunks,
    )
    assert missing_res.outcome == "rolled_back"
    assert missing_res.quarantined is False

    # Re-ingest draft cleanly, then test Fault 3: Concurrent publish on same document_id.
    await indexer.ingest_manifest_document(v2_doc, kb_manifest)
    started = asyncio.Event()
    release = asyncio.Event()

    async def _pausing_set_payload(**kwargs: Any) -> Any:
        if not started.is_set():
            started.set()
            await release.wait()
        return await orig_set_payload(**kwargs)

    monkeypatch.setattr(qdrant_test_client, "set_payload", _pausing_set_payload)
    task1 = asyncio.create_task(
        publisher.schedule_publish(
            document_id=doc_id,
            new_version=new_ver,
            switch_at=switch_t,
            expected_chunks=v2_chunks,
        )
    )
    await started.wait()

    with pytest.raises(ConcurrentPublishError):
        await publisher.schedule_publish(
            document_id=doc_id,
            new_version=new_ver,
            switch_at=switch_t,
            expected_chunks=v2_chunks,
        )

    release.set()
    res1 = await task1
    monkeypatch.setattr(qdrant_test_client, "set_payload", orig_set_payload)
    assert res1.outcome == "published"


async def test_fault_injection_overlap_timeout_and_crash_restart_reconciliation(
    isolated_qdrant_collection: QdrantCollectionManager,
    qdrant_test_client: AsyncQdrantClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docs_by_key, kb_manifest = _load_m2_kb_and_manifest()
    doc_a = "kb-prod-nova-x1-pro-manual"
    doc_b = "kb-prod-nova-x1-air-manual"
    switch_t = 1798761600

    a_v1_doc = docs_by_key[(doc_a, "2026.12.v1")]
    a_v2_doc = docs_by_key[(doc_a, "2027.01.v2")]
    b_v1_doc = docs_by_key[(doc_b, "2026.12.v1")]

    a_v1_chunks = [
        c for c in kb_manifest.chunks if c.document_id == doc_a and c.version == "2026.12.v1"
    ]
    a_v2_chunks = [
        c for c in kb_manifest.chunks if c.document_id == doc_a and c.version == "2027.01.v2"
    ]
    b_v1_chunks = [
        c for c in kb_manifest.chunks if c.document_id == doc_b and c.version == "2026.12.v1"
    ]

    indexer = KnowledgeIndexer(
        collection_manager=isolated_qdrant_collection,
        embedding_provider=_DeterministicLocalEmbeddingProvider(),
    )
    await indexer.ingest_manifest_document(a_v1_doc, kb_manifest)
    await indexer.ingest_manifest_document(a_v2_doc, kb_manifest)
    await indexer.ingest_manifest_document(b_v1_doc, kb_manifest)

    publisher = KnowledgePublisher(
        collection_manager=isolated_qdrant_collection,
        now_fn=lambda: switch_t - 120,
        min_verification_lead_seconds=30,
    )
    assert (
        await publisher.schedule_publish(
            document_id=doc_a,
            new_version="2026.12.v1",
            switch_at=a_v1_doc.metadata.effective_from,
            expected_chunks=a_v1_chunks,
            min_lead_seconds=0,
        )
    ).outcome == "published"
    assert (
        await publisher.schedule_publish(
            document_id=doc_b,
            new_version="2026.12.v1",
            switch_at=b_v1_doc.metadata.effective_from,
            expected_chunks=b_v1_chunks,
            min_lead_seconds=0,
        )
    ).outcome == "published"

    # Fault 4: Readback timeout during dual-version verify -> clean rollback + deferred T.
    orig_scroll = qdrant_test_client.scroll
    scroll_count = {"n": 0}

    async def _timeout_second_scroll(**kwargs: Any) -> Any:
        scroll_count["n"] += 1
        if scroll_count["n"] == 2:
            raise TimeoutError("simulated Qdrant readback timeout")
        return await orig_scroll(**kwargs)

    monkeypatch.setattr(qdrant_test_client, "scroll", _timeout_second_scroll)
    timeout_res = await publisher.schedule_publish(
        document_id=doc_a,
        new_version="2027.01.v2",
        switch_at=switch_t,
        expected_chunks=a_v2_chunks,
    )
    monkeypatch.setattr(qdrant_test_client, "scroll", orig_scroll)
    assert timeout_res.outcome == "deferred"
    assert timeout_res.quarantined is False
    assert timeout_res.deferred_switch_at is not None

    # Fault 5: Mid-publish crash + restart reconciliation -> restores old version cleanly.
    orig_set_payload = qdrant_test_client.set_payload
    crash_counter = {"n": 0}

    async def _crash_mid_publish(**kwargs: Any) -> Any:
        crash_counter["n"] += 1
        if crash_counter["n"] == 1:
            # First write closes old version's effective_to = T, then process crashes!
            await orig_set_payload(**kwargs)
            return None
        raise BaseException("simulated hard process crash mid-publish")

    monkeypatch.setattr(qdrant_test_client, "set_payload", _crash_mid_publish)
    with pytest.raises(BaseException, match="simulated hard process crash"):
        await publisher.schedule_publish(
            document_id=doc_a,
            new_version="2027.01.v2",
            switch_at=switch_t,
            expected_chunks=a_v2_chunks,
        )
    monkeypatch.setattr(qdrant_test_client, "set_payload", orig_set_payload)

    # Simulate restart with a brand-new KnowledgePublisher reading persisted manifest from Qdrant.
    restarted_publisher = KnowledgePublisher(
        collection_manager=isolated_qdrant_collection,
        now_fn=lambda: switch_t - 60,
        min_verification_lead_seconds=30,
    )
    rec_items = await restarted_publisher.reconcile_unfinished_publishes()
    assert len(rec_items) == 1
    assert rec_items[0].document_id == doc_a
    assert rec_items[0].outcome == "rolled_back"
    # Verify doc_a v1 is restored to original [effective_from, None) and serving normally.
    assert await _query_visible_versions_in_qdrant(
        qdrant_test_client,
        isolated_qdrant_collection.collection_name,
        restarted_publisher,
        document_id=doc_a,
        as_of=switch_t,
    ) == {"2026.12.v1"}

    # Fault 6: Corrupt Qdrant with overlapping published interval -> doc_a is QUARANTINED
    # while doc_b continues serving normally!
    await qdrant_test_client.set_payload(
        collection_name=isolated_qdrant_collection.collection_name,
        payload={
            "status": "published",
            "effective_from": a_v1_doc.metadata.effective_from + 10,
            "effective_to": None,
        },
        points=[c.point_id for c in a_v2_chunks],
        wait=True,
    )
    # Re-ingest a dummy v3 draft or attempt publish on doc_a -> overlap detected -> quarantine!
    # We use a fresh v3 draft for doc_a so pre-publish draft verify passes and overlap check fires.
    v3_raw = (
        f"---\n"
        f"document_id: {doc_a}\n"
        f"version: 2027.02.v3\n"
        f"status: draft\n"
        f"effective_from: {switch_t + 3600}\n"
        f"effective_to: null\n"
        f"product_model: NOVA-X1-PRO\n"
        f"doc_type: manual\n"
        f"---\n\n"
        f"# Nova X1 Pro 第三版说明\n\n"
        f"用于验证重叠区间隔离行为的合成测试章节。\n"
    )
    v3_doc = parse_and_validate_document(v3_raw, source_path="v3.md")
    v3_chunks = indexer.chunker.chunk_document(v3_doc)
    await indexer.ingest_draft(v3_doc, chunks=v3_chunks)

    overlap_res = await restarted_publisher.schedule_publish(
        document_id=doc_a,
        new_version="2027.02.v3",
        switch_at=switch_t + 3600,
        expected_chunks=v3_chunks,
    )
    assert overlap_res.outcome == "quarantined"
    assert overlap_res.quarantined is True

    # doc_a must serve NOTHING now, while doc_b remains 100% healthy and visible!
    assert (
        await _query_visible_versions_in_qdrant(
            qdrant_test_client,
            isolated_qdrant_collection.collection_name,
            restarted_publisher,
            document_id=doc_a,
            as_of=switch_t,
        )
        == set()
    )
    assert await _query_visible_versions_in_qdrant(
        qdrant_test_client,
        isolated_qdrant_collection.collection_name,
        restarted_publisher,
        document_id=doc_b,
        as_of=switch_t,
    ) == {"2026.12.v1"}
