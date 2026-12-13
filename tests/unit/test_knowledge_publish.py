"""Unit tests for knowledge publishing, concurrency, rollback, quarantine, and PII masking."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from qdrant_client import models
from scripts.knowledge.publish import main as publish_cli_main

from ecommerce_customer_agent.observability.logging import configure_logging
from ecommerce_customer_agent.rag.chunker import (
    DocumentChunk,
    derive_chunk_id,
    derive_point_id,
)
from ecommerce_customer_agent.rag.collection import (
    QdrantCollectionManager,
    VectorSpaceBinding,
)
from ecommerce_customer_agent.rag.publisher import (
    ConcurrentPublishError,
    DocumentQuarantinedError,
    InMemoryPublishManifestStore,
    KnowledgePublisher,
    PendingSwitchRecord,
    PublishManifest,
    VerifiedVersionRecord,
    check_intervals_non_overlapping,
    is_version_visible_at,
)


def _make_chunk(
    *,
    document_id: str,
    version: str,
    chunk_index: int,
    content: str,
    status: str = "draft",
    effective_from: int = 1000,
    effective_to: int | None = None,
    product_model: str = "NOVA-X1-PRO",
    doc_type: str = "manual",
) -> DocumentChunk:
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    section_path = f"Manual > Section {chunk_index}"
    chunk_id = derive_chunk_id(
        document_id=document_id,
        version=version,
        section_path=section_path,
        chunk_index=chunk_index,
        content_digest=digest,
    )
    point_id = derive_point_id(chunk_id)
    return DocumentChunk(
        chunk_id=chunk_id,
        point_id=point_id,
        document_id=document_id,
        version=version,
        status=status,  # type: ignore[arg-type]
        effective_from=effective_from,
        effective_to=effective_to,
        product_model=product_model,
        doc_type=doc_type,  # type: ignore[arg-type]
        section_title=f"Section {chunk_index}",
        section_path=section_path,
        chunk_index=chunk_index,
        content=content,
        content_digest=digest,
        token_count=len(content),
        sparse_encoder_version="zh-3c-crc32-v1",
    )


class _FakeQdrantClient:
    """Minimal in-memory async Qdrant client stub for deterministic unit testing."""

    def __init__(self) -> None:
        self.points: dict[str, dict[str, Any]] = {}
        self.fail_set_payload_on_call: int | None = None
        self.fail_set_payload_exc: Exception | None = None
        self.fail_scroll_on_call: int | None = None
        self.fail_scroll_exc: Exception | None = None
        self.pause_set_payload_event: asyncio.Event | None = None
        self.set_payload_started_event: asyncio.Event | None = None
        self.partial_set_payload_limit: int | None = None
        self._set_payload_calls = 0
        self._scroll_calls = 0

    def seed_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        for chunk in chunks:
            self.points[chunk.point_id] = chunk.to_qdrant_payload()

    async def scroll(
        self,
        *,
        collection_name: str,
        scroll_filter: models.Filter,
        limit: int = 128,
        offset: Any = None,
        with_payload: bool = True,
        with_vectors: bool = False,
    ) -> tuple[list[models.Record], Any]:
        del collection_name, limit, offset, with_payload, with_vectors
        self._scroll_calls += 1
        if self.fail_scroll_on_call == self._scroll_calls and self.fail_scroll_exc is not None:
            raise self.fail_scroll_exc

        doc_id: str | None = None
        ver: str | None = None
        for cond in scroll_filter.must or []:
            if isinstance(cond, models.FieldCondition) and isinstance(
                cond.match, models.MatchValue
            ):
                if cond.key == "document_id":
                    doc_id = str(cond.match.value)
                elif cond.key == "version":
                    ver = str(cond.match.value)

        matched: list[models.Record] = []
        for pid, payload in self.points.items():
            if payload.get("status") == "system_metadata":
                continue
            if doc_id is not None and payload.get("document_id") != doc_id:
                continue
            if ver is not None and payload.get("version") != ver:
                continue
            matched.append(models.Record(id=pid, payload=dict(payload)))
        return matched, None

    async def set_payload(
        self,
        *,
        collection_name: str,
        payload: dict[str, Any],
        points: list[str],
        wait: bool = True,
    ) -> None:
        del collection_name, wait
        self._set_payload_calls += 1
        if self.set_payload_started_event is not None:
            self.set_payload_started_event.set()
        if self.pause_set_payload_event is not None:
            await self.pause_set_payload_event.wait()
        if (
            self.fail_set_payload_on_call == self._set_payload_calls
            and self.fail_set_payload_exc is not None
        ):
            raise self.fail_set_payload_exc

        target_points = (
            points[: self.partial_set_payload_limit]
            if self.partial_set_payload_limit is not None
            else points
        )
        for pid in target_points:
            if pid in self.points:
                self.points[pid].update(payload)


class _FakeCollectionManager(QdrantCollectionManager):
    """Collection manager stub bypassing network verification for pure unit tests."""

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
            collection_name="unit_test_collection",
        )

    async def verify_before_write(self, collection_name: str | None = None) -> None:
        del collection_name
        return None


def test_interval_overlap_detection_and_visibility_boundaries() -> None:
    # Adjacent half-open intervals [100, 200) and [200, None) must NOT overlap.
    ok, err = check_intervals_non_overlapping([("v1", 100, 200), ("v2", 200, None)])
    assert ok is True
    assert err is None

    # Overlapping intervals [100, 201) and [200, None) MUST fail.
    ok, err = check_intervals_non_overlapping([("v1", 100, 201), ("v2", 200, None)])
    assert ok is False
    assert err is not None and "Overlapping" in err

    # Two open-ended intervals MUST fail.
    ok, err = check_intervals_non_overlapping([("v1", 100, None), ("v2", 200, None)])
    assert ok is False

    # Reversed / empty interval [200, 200) MUST fail.
    ok, err = check_intervals_non_overlapping([("v1", 200, 200)])
    assert ok is False

    # Visibility half-open checks at T-1, T, T+1.
    assert is_version_visible_at("published", 100, 200, 199) is True
    assert is_version_visible_at("published", 100, 200, 200) is False
    assert is_version_visible_at("published", 200, None, 199) is False
    assert is_version_visible_at("published", 200, None, 200) is True
    assert is_version_visible_at("published", 200, None, 201) is True
    assert is_version_visible_at("draft", 100, None, 200) is False
    assert is_version_visible_at("archived", 100, None, 200) is False


def test_publish_manifest_candidate_validation_and_quarantine_isolation() -> None:
    manifest = PublishManifest(updated_at=100)
    doc_a = manifest.get_or_create_document("doc-a")
    doc_a.verified_versions["v1"] = VerifiedVersionRecord(
        document_id="doc-a",
        version="v1",
        status="published",
        effective_from=100,
        effective_to=200,
        product_model="NOVA-X1-PRO",
        doc_type="manual",
        chunk_ids=["doc-a@v1#000-aaa"],
        point_ids=["pid-a1"],
        content_digests={"pid-a1": "digest-a1"},
        verified_at=100,
    )
    doc_a.verified_versions["v2"] = VerifiedVersionRecord(
        document_id="doc-a",
        version="v2",
        status="published",
        effective_from=200,
        effective_to=None,
        product_model="NOVA-X1-PRO",
        doc_type="manual",
        chunk_ids=["doc-a@v2#000-bbb"],
        point_ids=["pid-a2"],
        content_digests={"pid-a2": "digest-a2"},
        verified_at=150,
    )

    payload_v1 = {
        "document_id": "doc-a",
        "version": "v1",
        "status": "published",
        "effective_from": 100,
        "effective_to": 200,
        "chunk_id": "doc-a@v1#000-aaa",
        "content_digest": "digest-a1",
    }
    payload_v2 = {
        "document_id": "doc-a",
        "version": "v2",
        "status": "published",
        "effective_from": 200,
        "effective_to": None,
        "chunk_id": "doc-a@v2#000-bbb",
        "content_digest": "digest-a2",
    }

    # T-1 -> v1 only; T -> v2 only; T+1 -> v2 only.
    assert manifest.is_candidate_valid(payload_v1, as_of=199, point_id="pid-a1") is True
    assert manifest.is_candidate_valid(payload_v2, as_of=199, point_id="pid-a2") is False
    assert manifest.is_candidate_valid(payload_v1, as_of=200, point_id="pid-a1") is False
    assert manifest.is_candidate_valid(payload_v2, as_of=200, point_id="pid-a2") is True
    assert manifest.is_candidate_valid(payload_v2, as_of=201, point_id="pid-a2") is True

    # Tampered content_digest must be rejected.
    tampered = dict(payload_v2, content_digest="wrong-digest")
    assert manifest.is_candidate_valid(tampered, as_of=200, point_id="pid-a2") is False

    # Quarantining doc-a blocks all candidates for doc-a.
    doc_a.quarantined = True
    assert manifest.is_candidate_valid(payload_v2, as_of=200, point_id="pid-a2") is False
    assert manifest.get_visible_version("doc-a", as_of=200) is None


async def test_concurrent_publish_same_document_rejected_while_other_doc_succeeds() -> None:
    fake_client = _FakeQdrantClient()
    store = InMemoryPublishManifestStore()
    manager = _FakeCollectionManager(fake_client)

    v1_a = [_make_chunk(document_id="doc-a", version="v1", chunk_index=0, content="A v1")]
    v1_b = [_make_chunk(document_id="doc-b", version="v1", chunk_index=0, content="B v1")]
    fake_client.seed_chunks(v1_a + v1_b)

    started = asyncio.Event()
    release = asyncio.Event()
    fake_client.set_payload_started_event = started
    fake_client.pause_set_payload_event = release

    publisher = KnowledgePublisher(
        collection_manager=manager,
        manifest_store=store,
        now_fn=lambda: 1000,
        min_verification_lead_seconds=30,
    )

    task_a1 = asyncio.create_task(
        publisher.schedule_publish(
            document_id="doc-a",
            new_version="v1",
            switch_at=1100,
            expected_chunks=v1_a,
        )
    )
    await started.wait()

    # Concurrent publish on the SAME document_id must be rejected immediately.
    with pytest.raises(ConcurrentPublishError):
        await publisher.schedule_publish(
            document_id="doc-a",
            new_version="v1",
            switch_at=1200,
            expected_chunks=v1_a,
        )

    # Release and complete task_a1, then verify doc-b publishes cleanly.
    release.set()
    res_a = await task_a1
    assert res_a.outcome == "published"

    fake_client.pause_set_payload_event = None
    fake_client.set_payload_started_event = None
    res_b = await publisher.schedule_publish(
        document_id="doc-b",
        new_version="v1",
        switch_at=1100,
        expected_chunks=v1_b,
    )
    assert res_b.outcome == "published"


async def test_lead_time_deferral_and_rollback_on_partial_write() -> None:
    fake_client = _FakeQdrantClient()
    store = InMemoryPublishManifestStore()
    manager = _FakeCollectionManager(fake_client)

    old_chunks = [
        _make_chunk(
            document_id="doc-a",
            version="v1",
            chunk_index=0,
            content="Old content 0",
            status="published",
            effective_from=500,
            effective_to=None,
        ),
        _make_chunk(
            document_id="doc-a",
            version="v1",
            chunk_index=1,
            content="Old content 1",
            status="published",
            effective_from=500,
            effective_to=None,
        ),
    ]
    new_chunks = [
        _make_chunk(
            document_id="doc-a",
            version="v2",
            chunk_index=0,
            content="New content 0",
            status="draft",
            effective_from=1100,
        ),
        _make_chunk(
            document_id="doc-a",
            version="v2",
            chunk_index=1,
            content="New content 1",
            status="draft",
            effective_from=1100,
        ),
    ]
    fake_client.seed_chunks(old_chunks + new_chunks)

    publisher = KnowledgePublisher(
        collection_manager=manager,
        manifest_store=store,
        now_fn=lambda: 1090,
        min_verification_lead_seconds=30,
    )

    # Remaining time = 10s < 30s -> deferred before any mutation.
    deferred = await publisher.schedule_publish(
        document_id="doc-a",
        new_version="v2",
        switch_at=1100,
        expected_chunks=new_chunks,
    )
    assert deferred.outcome == "deferred"
    assert deferred.deferred_switch_at == 1120

    # Simulate partial write (only 1 of 2 points updated) -> rollback restores v1 cleanly.
    fake_client.partial_set_payload_limit = 1
    publisher_ok_clock = KnowledgePublisher(
        collection_manager=manager,
        manifest_store=store,
        now_fn=lambda: 1000,
        min_verification_lead_seconds=30,
    )
    # Allow rollback to update all points after detecting partial write.
    orig_set_payload = fake_client.set_payload

    async def _partial_then_full(**kwargs: Any) -> None:
        if fake_client._set_payload_calls >= 2:
            fake_client.partial_set_payload_limit = None
        await orig_set_payload(**kwargs)

    fake_client.set_payload = _partial_then_full  # type: ignore[method-assign]
    rb_res = await publisher_ok_clock.schedule_publish(
        document_id="doc-a",
        new_version="v2",
        switch_at=1100,
        expected_chunks=new_chunks,
    )
    assert rb_res.outcome == "rolled_back"
    assert rb_res.quarantined is False
    # Old version must be restored to [500, None) and new version back to draft.
    for c in old_chunks:
        assert fake_client.points[c.point_id]["status"] == "published"
        assert fake_client.points[c.point_id]["effective_to"] is None
    for c in new_chunks:
        assert fake_client.points[c.point_id]["status"] == "draft"


async def test_quarantine_and_pii_masked_alert_logging_on_unrecoverable_failure() -> None:
    log_stream = io.StringIO()
    configure_logging(log_level="INFO", stream=log_stream)

    fake_client = _FakeQdrantClient()
    store = InMemoryPublishManifestStore()
    manager = _FakeCollectionManager(fake_client)

    old_chunks = [
        _make_chunk(
            document_id="doc-a",
            version="v1",
            chunk_index=0,
            content="Old A",
            status="published",
            effective_from=500,
            effective_to=None,
        )
    ]
    new_chunks = [
        _make_chunk(
            document_id="doc-a",
            version="v2",
            chunk_index=0,
            content="New A",
            status="draft",
            effective_from=1100,
        )
    ]
    healthy_chunks = [
        _make_chunk(
            document_id="doc-healthy",
            version="v1",
            chunk_index=0,
            content="Healthy B",
            status="draft",
            effective_from=500,
        )
    ]
    fake_client.seed_chunks(old_chunks + new_chunks + healthy_chunks)

    publisher = KnowledgePublisher(
        collection_manager=manager,
        manifest_store=store,
        now_fn=lambda: 1000,
        min_verification_lead_seconds=30,
    )
    # Publish healthy doc first.
    res_healthy = await publisher.schedule_publish(
        document_id="doc-healthy",
        new_version="v1",
        switch_at=1100,
        expected_chunks=healthy_chunks,
    )
    assert res_healthy.outcome == "published"

    # Inject a failure containing raw PII & secrets during BOTH update AND rollback.
    raw_phone = "13812345678"
    raw_token = "Bearer sk-secret-token-99999"
    raw_api_key = "sk-live-secret1234567890"
    secret_exc = RuntimeError(
        f"Upstream error for phone {raw_phone} with {raw_token} and key {raw_api_key}"
    )

    async def _always_fail_set_payload(**kwargs: Any) -> None:
        del kwargs
        raise secret_exc

    fake_client.set_payload = _always_fail_set_payload  # type: ignore[method-assign]

    res_fail = await publisher.schedule_publish(
        document_id="doc-a",
        new_version="v2",
        switch_at=1100,
        expected_chunks=new_chunks,
    )
    assert res_fail.outcome == "quarantined"
    assert res_fail.quarantined is True
    assert res_fail.reason is not None

    # Assert ZERO raw PII or secrets in result reason, persisted manifest, or JSON logs!
    manifest = await store.load("unit_test_collection")
    doc_a_state = manifest.documents["doc-a"]
    assert doc_a_state.quarantined is True
    assert doc_a_state.quarantine_reason is not None

    log_output = log_stream.getvalue()
    assert "knowledge_document_quarantined" in log_output
    for sensitive in (raw_phone, "sk-secret-token-99999", raw_api_key):
        assert sensitive not in res_fail.reason
        assert sensitive not in doc_a_state.quarantine_reason
        assert sensitive not in log_output

    # Quarantined doc blocks subsequent publishes, while doc-healthy remains completely valid.
    with pytest.raises(DocumentQuarantinedError):
        await publisher.schedule_publish(
            document_id="doc-a",
            new_version="v2",
            switch_at=1200,
            expected_chunks=new_chunks,
        )
    assert manifest.get_visible_version("doc-healthy", as_of=1100) is not None
    assert manifest.get_visible_version("doc-a", as_of=1100) is None


async def test_restart_reconciliation_completes_or_rolls_back_unfinished_publishes() -> None:
    fake_client = _FakeQdrantClient()
    store = InMemoryPublishManifestStore()
    manager = _FakeCollectionManager(fake_client)

    old_c = _make_chunk(
        document_id="doc-rec",
        version="v1",
        chunk_index=0,
        content="Old rec",
        status="published",
        effective_from=500,
        effective_to=1100,
    )
    new_c = _make_chunk(
        document_id="doc-rec",
        version="v2",
        chunk_index=0,
        content="New rec",
        status="published",
        effective_from=1100,
        effective_to=None,
    )
    fake_client.seed_chunks([old_c, new_c])

    # Case 1: Crash happened AFTER both versions updated cleanly, before manifest commit (now < T).
    manifest = PublishManifest(updated_at=1000)
    st = manifest.get_or_create_document("doc-rec")
    st.pending_switch = PendingSwitchRecord(
        operation_id="pub-crash-01",
        document_id="doc-rec",
        new_version="v2",
        old_version="v1",
        switch_at=1100,
        new_effective_to=None,
        old_original_effective_from=500,
        old_original_effective_to=None,
        new_product_model="NOVA-X1-PRO",
        new_doc_type="manual",
        old_product_model="NOVA-X1-PRO",
        old_doc_type="manual",
        new_expected_point_ids=[new_c.point_id],
        new_expected_chunk_ids=[new_c.chunk_id],
        new_expected_digests={new_c.point_id: new_c.content_digest},
        old_expected_point_ids=[old_c.point_id],
        old_expected_chunk_ids=[old_c.chunk_id],
        old_expected_digests={old_c.point_id: old_c.content_digest},
        phase="updating_versions",
        started_at=1000,
        updated_at=1000,
    )
    await store.save("unit_test_collection", manifest)

    clock = [1050]
    restarted_pub = KnowledgePublisher(
        collection_manager=manager,
        manifest_store=store,
        now_fn=lambda: clock[0],
    )
    items = await restarted_pub.reconcile_unfinished_publishes()
    assert len(items) == 1
    assert items[0].outcome == "completed"

    # Advance clock past T -> reconcile archives v1.
    clock[0] = 1100
    items_after_t = await restarted_pub.reconcile_unfinished_publishes()
    assert len(items_after_t) == 1
    assert items_after_t[0].outcome == "archived"
    assert fake_client.points[old_c.point_id]["status"] == "archived"


def test_cli_dry_run_commands(capsys: pytest.CaptureFixture[str]) -> None:
    kb_dir = Path("data/knowledge_base")
    manifest_path = Path("evals/datasets/m2/knowledge_manifest.json")

    rc_ingest = publish_cli_main(
        [
            "ingest-draft",
            "--kb-dir",
            str(kb_dir),
            "--document-id",
            "kb-prod-nova-x1-pro-manual",
            "--version",
            "2027.01.v2",
            "--dry-run",
        ]
    )
    assert rc_ingest == 0
    out_ingest = json.loads(capsys.readouterr().out)
    assert out_ingest["dry_run"] is True
    assert len(out_ingest["planned_documents"]) == 1
    assert out_ingest["planned_documents"][0]["version"] == "2027.01.v2"

    rc_pub = publish_cli_main(
        [
            "publish",
            "--document-id",
            "kb-prod-nova-x1-pro-manual",
            "--version",
            "2027.01.v2",
            "--switch-at",
            "1798761600",
            "--manifest",
            str(manifest_path),
            "--dry-run",
        ]
    )
    assert rc_pub == 0
    out_pub = json.loads(capsys.readouterr().out)
    assert out_pub["dry_run"] is True
    assert out_pub["expected_chunk_count"] >= 1
