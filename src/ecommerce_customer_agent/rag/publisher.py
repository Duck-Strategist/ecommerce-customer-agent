"""Single-entry knowledge publisher, persisted publish manifest, and crash recovery (SPEC §4.1).

Responsibilities:
- Persist a ``PublishManifest`` alongside the Qdrant knowledge collection using a
  deterministic reserved system metadata point (``status="system_metadata"``),
  tracking ``verified_versions``, in-flight ``pending_switch`` operations, and
  ``quarantined`` documents.
- Provide query-side validation helpers (for PR-05 and tests) to verify that a
  candidate point matches the persisted verified manifest, is not quarantined,
  and is visible at a fixed UTC epoch second ``as_of`` under half-open interval
  semantics ``[effective_from, effective_to)``.
- Enforce per-``document_id`` serialization (in-process async lock + persisted
  ``pending_switch`` check) and reject concurrent publishes for the same document.
- Execute scheduled boundary switches at UTC second ``T`` with pre-switch
  verification lead time, dual-version readback verification before ``T``,
  post-``T`` archiving of the superseded version, clean rollback on recoverable
  failures, and document-level quarantine + masked alerting when consistency
  cannot be proven.
- Reconcile unfinished publishes on startup/restart via
  ``reconcile_unfinished_publishes()``.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import AsyncQdrantClient, models

from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.observability.masking import mask_text
from ecommerce_customer_agent.rag.chunker import DocumentChunk, ManifestChunkEntry
from ecommerce_customer_agent.rag.collection import (
    BINDING_RECORD_STATUS,
    QdrantCollectionManager,
)
from ecommerce_customer_agent.rag.indexer import (
    ExpectedChunkSpec,
    VersionStatus,
    scroll_document_points,
    verify_version_records,
)

logger = get_logger(__name__)

PUBLISH_MANIFEST_SCHEMA_VERSION = "1.0"
PUBLISH_MANIFEST_POINT_ID = str(
    uuid.uuid5(uuid.NAMESPACE_DNS, "ecommerce-customer-agent.qdrant.publish-manifest")
)
PUBLISH_MANIFEST_RECORD_TYPE = "publish_manifest"

PublishPhase = Literal[
    "started",
    "updating_versions",
    "verifying",
    "awaiting_archive",
    "rolling_back",
]
PublishOutcome = Literal["published", "deferred", "rolled_back", "quarantined"]
ReconcileOutcome = Literal[
    "completed",
    "archived",
    "still_awaiting_archive",
    "rolled_back",
    "quarantined",
]


class KnowledgePublishError(RuntimeError):
    """Base error for knowledge publishing and lifecycle state transitions."""

    def __init__(self, message: str) -> None:
        super().__init__(mask_text(message))


class ConcurrentPublishError(KnowledgePublishError):
    """Raised when a concurrent publish is attempted for the same document_id."""


class DocumentQuarantinedError(KnowledgePublishError):
    """Raised when attempting to publish to a quarantined document."""


class VerifiedVersionRecord(BaseModel):
    """Persisted record of a verified published or archived document version."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    version: str
    status: Literal["published", "archived"]
    effective_from: int
    effective_to: int | None = None
    product_model: str
    doc_type: Literal["manual", "policy", "faq"]
    chunk_ids: list[str]
    point_ids: list[str]
    content_digests: dict[str, str]
    verified_at: int


class PendingSwitchRecord(BaseModel):
    """Persisted in-flight switch operation used for concurrency checks and crash recovery."""

    model_config = ConfigDict(extra="forbid")

    operation_id: str
    document_id: str
    new_version: str
    old_version: str | None = None
    switch_at: int
    new_effective_to: int | None = None
    old_original_effective_from: int | None = None
    old_original_effective_to: int | None = None
    new_product_model: str
    new_doc_type: Literal["manual", "policy", "faq"]
    old_product_model: str | None = None
    old_doc_type: Literal["manual", "policy", "faq"] | None = None
    new_expected_point_ids: list[str]
    new_expected_chunk_ids: list[str]
    new_expected_digests: dict[str, str]
    old_expected_point_ids: list[str] = Field(default_factory=list)
    old_expected_chunk_ids: list[str] = Field(default_factory=list)
    old_expected_digests: dict[str, str] = Field(default_factory=dict)
    phase: PublishPhase
    started_at: int
    updated_at: int


class DocumentPublishState(BaseModel):
    """Per-document persisted publish state."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    quarantined: bool = False
    quarantine_reason: str | None = None
    quarantined_at: int | None = None
    verified_versions: dict[str, VerifiedVersionRecord] = Field(default_factory=dict)
    pending_switch: PendingSwitchRecord | None = None


def is_version_visible_at(
    status: str,
    effective_from: int,
    effective_to: int | None,
    as_of: int,
) -> bool:
    """Return True iff a version is published and active at UTC second ``as_of``.

    Uses half-open interval semantics ``[effective_from, effective_to)``.
    """
    if status != "published":
        return False
    if as_of < effective_from:
        return False
    return effective_to is None or as_of < effective_to


def check_intervals_non_overlapping(
    intervals: Sequence[tuple[str, int, int | None]],
) -> tuple[bool, str | None]:
    """Verify half-open ``[start, end)`` intervals are valid and mutually non-overlapping."""
    for label, start, end in intervals:
        if start < 0:
            return False, f"Invalid negative effective_from for {label}: {start}"
        if end is not None and end <= start:
            return False, f"Invalid empty/reversed interval for {label}: [{start}, {end})"

    ordered = sorted(
        intervals,
        key=lambda item: (item[1], float("inf") if item[2] is None else item[2]),
    )
    for idx in range(len(ordered) - 1):
        label_a, start_a, end_a = ordered[idx]
        label_b, start_b, end_b = ordered[idx + 1]
        if end_a is None or start_b < end_a:
            return (
                False,
                f"Overlapping intervals between {label_a} [{start_a}, {end_a}) "
                f"and {label_b} [{start_b}, {end_b})",
            )
    return True, None


class PublishManifest(BaseModel):
    """Persisted publish registry stored alongside a Qdrant knowledge collection."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = PUBLISH_MANIFEST_SCHEMA_VERSION
    updated_at: int = 0
    documents: dict[str, DocumentPublishState] = Field(default_factory=dict)

    def get_or_create_document(self, document_id: str) -> DocumentPublishState:
        state = self.documents.get(document_id)
        if state is None:
            state = DocumentPublishState(document_id=document_id)
            self.documents[document_id] = state
        return state

    def is_document_quarantined(self, document_id: str) -> bool:
        state = self.documents.get(document_id)
        return bool(state is not None and state.quarantined)

    def get_visible_version(
        self,
        document_id: str,
        *,
        as_of: int,
    ) -> VerifiedVersionRecord | None:
        """Return the unique verified published version active at ``as_of``, or None."""
        state = self.documents.get(document_id)
        if state is None or state.quarantined:
            return None

        matches = [
            rec
            for rec in state.verified_versions.values()
            if is_version_visible_at(rec.status, rec.effective_from, rec.effective_to, as_of)
        ]
        if len(matches) != 1:
            return None
        return matches[0]

    def is_candidate_valid(
        self,
        payload: Mapping[str, Any],
        *,
        as_of: int,
        point_id: str | None = None,
    ) -> bool:
        """Query-side guard: return True iff a Qdrant candidate matches the verified manifest."""
        document_id = payload.get("document_id")
        version = payload.get("version")
        status = payload.get("status")
        chunk_id = payload.get("chunk_id")
        content_digest = payload.get("content_digest")
        effective_from = payload.get("effective_from")
        effective_to = payload.get("effective_to")

        if (
            not isinstance(document_id, str)
            or not isinstance(version, str)
            or not isinstance(status, str)
            or not isinstance(chunk_id, str)
            or not isinstance(content_digest, str)
            or not isinstance(effective_from, int)
            or isinstance(effective_from, bool)
        ):
            return False
        if effective_to is not None and (
            not isinstance(effective_to, int) or isinstance(effective_to, bool)
        ):
            return False

        state = self.documents.get(document_id)
        if state is None or state.quarantined:
            return False

        # Fail closed if published verified versions for this document overlap.
        published_intervals = [
            (rec.version, rec.effective_from, rec.effective_to)
            for rec in state.verified_versions.values()
            if rec.status == "published"
        ]
        non_overlapping, _ = check_intervals_non_overlapping(published_intervals)
        if not non_overlapping:
            return False

        verified = state.verified_versions.get(version)
        if verified is None:
            return False
        if verified.status != "published" or status != "published":
            return False
        if effective_from != verified.effective_from or effective_to != verified.effective_to:
            return False
        if not is_version_visible_at(status, effective_from, effective_to, as_of):
            return False
        if chunk_id not in verified.chunk_ids:
            return False
        if point_id is not None:
            if point_id not in verified.point_ids:
                return False
            if verified.content_digests.get(point_id) != content_digest:
                return False
        else:
            if content_digest not in verified.content_digests.values():
                return False
        return True


@runtime_checkable
class PublishManifestStore(Protocol):
    """Persistence abstraction for the collection-scoped PublishManifest."""

    async def load(self, collection_name: str) -> PublishManifest: ...

    async def save(self, collection_name: str, manifest: PublishManifest) -> None: ...


class QdrantPublishManifestStore:
    """Stores PublishManifest inside the target Qdrant collection as system metadata."""

    def __init__(self, client: AsyncQdrantClient, *, timeout: float = 10.0) -> None:
        self._client = client
        self._timeout = timeout

    async def load(self, collection_name: str) -> PublishManifest:
        records = await asyncio.wait_for(
            self._client.retrieve(
                collection_name=collection_name,
                ids=[PUBLISH_MANIFEST_POINT_ID],
                with_payload=True,
                with_vectors=False,
            ),
            timeout=self._timeout,
        )
        if not records or records[0].payload is None:
            return PublishManifest()
        payload = records[0].payload
        if payload.get("_record_type") != PUBLISH_MANIFEST_RECORD_TYPE:
            raise KnowledgePublishError(
                f"Corrupted publish manifest metadata point in collection {collection_name!r}"
            )
        raw_manifest = payload.get("manifest")
        if not isinstance(raw_manifest, dict):
            raise KnowledgePublishError(
                f"Missing manifest object in publish manifest point for {collection_name!r}"
            )
        return PublishManifest.model_validate(raw_manifest)

    async def save(self, collection_name: str, manifest: PublishManifest) -> None:
        payload: dict[str, Any] = {
            "_record_type": PUBLISH_MANIFEST_RECORD_TYPE,
            "status": BINDING_RECORD_STATUS,
            "manifest": manifest.model_dump(mode="json"),
        }
        await asyncio.wait_for(
            self._client.upsert(
                collection_name=collection_name,
                points=[
                    models.PointStruct(
                        id=PUBLISH_MANIFEST_POINT_ID,
                        vector={},
                        payload=payload,
                    )
                ],
                wait=True,
            ),
            timeout=self._timeout,
        )


class InMemoryPublishManifestStore:
    """In-memory PublishManifestStore for isolated unit tests."""

    def __init__(self) -> None:
        self._manifests: dict[str, PublishManifest] = {}

    async def load(self, collection_name: str) -> PublishManifest:
        existing = self._manifests.get(collection_name)
        if existing is None:
            return PublishManifest()
        return PublishManifest.model_validate(existing.model_dump(mode="json"))

    async def save(self, collection_name: str, manifest: PublishManifest) -> None:
        self._manifests[collection_name] = PublishManifest.model_validate(
            manifest.model_dump(mode="json")
        )


@dataclass(frozen=True, slots=True)
class PublishResult:
    """Structured result of a scheduled publish operation."""

    outcome: PublishOutcome
    document_id: str
    new_version: str
    old_version: str | None
    switch_at: int
    deferred_switch_at: int | None = None
    reason: str | None = None
    quarantined: bool = False


@dataclass(frozen=True, slots=True)
class ArchiveResult:
    """Structured result of a post-T archive operation."""

    document_id: str
    archived_versions: tuple[str, ...]
    skipped_not_yet_due: bool = False
    quarantined: bool = False
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ReconciliationItem:
    """Outcome for a single unfinished publish reconciled at startup/restart."""

    document_id: str
    operation_id: str
    new_version: str
    old_version: str | None
    outcome: ReconcileOutcome
    reason: str | None = None


def _extract_version_interval(
    records: Sequence[models.Record],
    *,
    version: str,
) -> tuple[bool, int | None, int | None, str | None]:
    """Extract and validate uniform (effective_from, effective_to) for a version."""
    if not records:
        return False, None, None, f"No points found for version {version}"
    first_payload = records[0].payload or {}
    eff_from = first_payload.get("effective_from")
    eff_to = first_payload.get("effective_to")
    if not isinstance(eff_from, int) or isinstance(eff_from, bool):
        return False, None, None, f"Invalid effective_from on version {version}"
    if eff_to is not None and (not isinstance(eff_to, int) or isinstance(eff_to, bool)):
        return False, None, None, f"Invalid effective_to on version {version}"

    for rec in records[1:]:
        p = rec.payload or {}
        if p.get("effective_from") != eff_from or p.get("effective_to") != eff_to:
            return (
                False,
                None,
                None,
                f"Inconsistent effective interval across points of version {version}",
            )
    return True, eff_from, eff_to, None


class KnowledgePublisher:
    """Single publish entry point with per-document serialization and crash recovery."""

    def __init__(
        self,
        *,
        collection_manager: QdrantCollectionManager,
        manifest_store: PublishManifestStore | None = None,
        now_fn: Callable[[], int] | None = None,
        min_verification_lead_seconds: int = 30,
        readback_timeout: float = 10.0,
    ) -> None:
        if min_verification_lead_seconds < 0:
            raise ValueError("min_verification_lead_seconds must be >= 0")
        if readback_timeout <= 0:
            raise ValueError("readback_timeout must be positive")

        self._collection_manager = collection_manager
        self._manifest_store: PublishManifestStore = (
            manifest_store
            if manifest_store is not None
            else QdrantPublishManifestStore(collection_manager.client, timeout=readback_timeout)
        )
        self._now_fn: Callable[[], int] = now_fn or (lambda: int(time.time()))
        self._min_lead_seconds = min_verification_lead_seconds
        self._readback_timeout = readback_timeout
        self._doc_locks: dict[str, asyncio.Lock] = {}
        self._manifest_lock = asyncio.Lock()

    @property
    def collection_manager(self) -> QdrantCollectionManager:
        return self._collection_manager

    def _get_doc_lock(self, document_id: str) -> asyncio.Lock:
        lock = self._doc_locks.get(document_id)
        if lock is None:
            lock = asyncio.Lock()
            self._doc_locks[document_id] = lock
        return lock

    async def load_manifest(self, collection_name: str | None = None) -> PublishManifest:
        target = collection_name or self._collection_manager.collection_name
        return await self._manifest_store.load(target)

    async def _update_manifest(
        self,
        collection_name: str,
        mutator: Callable[[PublishManifest], None],
    ) -> PublishManifest:
        async with self._manifest_lock:
            manifest = await self._manifest_store.load(collection_name)
            mutator(manifest)
            manifest.updated_at = self._now_fn()
            await self._manifest_store.save(collection_name, manifest)
            return manifest

    async def _set_points_payload(
        self,
        *,
        collection_name: str,
        point_ids: Sequence[str],
        payload: dict[str, Any],
    ) -> None:
        if not point_ids:
            return
        await asyncio.wait_for(
            self._collection_manager.client.set_payload(
                collection_name=collection_name,
                payload=payload,
                points=list(point_ids),
                wait=True,
            ),
            timeout=self._readback_timeout,
        )

    async def _quarantine_document(
        self,
        *,
        collection_name: str,
        document_id: str,
        reason: str,
        operation_id: str | None = None,
    ) -> None:
        safe_reason = mask_text(reason)
        now = self._now_fn()

        def _mutate(manifest: PublishManifest) -> None:
            state = manifest.get_or_create_document(document_id)
            state.quarantined = True
            state.quarantine_reason = safe_reason
            state.quarantined_at = now

        await self._update_manifest(collection_name, _mutate)
        logger.error(
            "knowledge_document_quarantined",
            document_id=document_id,
            collection=collection_name,
            operation_id=operation_id,
            reason=safe_reason,
            quarantined_at=now,
        )

    async def schedule_publish(
        self,
        *,
        document_id: str,
        new_version: str,
        switch_at: int,
        expected_chunks: Sequence[DocumentChunk | ManifestChunkEntry | ExpectedChunkSpec],
        new_effective_to: int | None = None,
        old_version: str | None = None,
        collection_name: str | None = None,
        min_lead_seconds: int | None = None,
    ) -> PublishResult:
        """Schedule and verify a document version switch at UTC epoch second ``switch_at``."""
        target = collection_name or self._collection_manager.collection_name
        await self._collection_manager.verify_before_write(target)

        if switch_at < 0:
            raise KnowledgePublishError(f"switch_at must be >= 0, got {switch_at}")
        if new_effective_to is not None and new_effective_to <= switch_at:
            raise KnowledgePublishError(
                f"new_effective_to ({new_effective_to}) must be > switch_at ({switch_at})"
            )
        if not expected_chunks:
            raise KnowledgePublishError(
                f"expected_chunks must not be empty for {document_id}@{new_version}"
            )

        specs = [
            c if isinstance(c, ExpectedChunkSpec) else ExpectedChunkSpec.from_chunk(c)
            for c in expected_chunks
        ]
        for spec in specs:
            if spec.document_id != document_id or spec.version != new_version:
                raise KnowledgePublishError(
                    f"Expected chunk {spec.chunk_id} does not belong to {document_id}@{new_version}"
                )

        lead_seconds = self._min_lead_seconds if min_lead_seconds is None else min_lead_seconds
        if lead_seconds < 0:
            raise KnowledgePublishError("min_lead_seconds must be >= 0")

        lock = self._get_doc_lock(document_id)
        if lock.locked():
            raise ConcurrentPublishError(
                f"Concurrent publish already in progress for document_id={document_id!r}"
            )

        async with lock:
            manifest = await self._manifest_store.load(target)
            doc_state = manifest.documents.get(document_id)
            if doc_state is not None and doc_state.quarantined:
                raise DocumentQuarantinedError(
                    f"Document {document_id!r} is quarantined: {doc_state.quarantine_reason}"
                )
            if doc_state is not None and doc_state.pending_switch is not None:
                raise ConcurrentPublishError(
                    f"Document {document_id!r} already has pending publish operation "
                    f"{doc_state.pending_switch.operation_id!r} "
                    f"(phase={doc_state.pending_switch.phase!r})"
                )

            now = self._now_fn()
            if lead_seconds > 0 and (switch_at - now) < lead_seconds:
                deferred_at = now + lead_seconds
                reason = (
                    f"Insufficient pre-switch verification lead time before T={switch_at}: "
                    f"remaining={switch_at - now}s < required={lead_seconds}s"
                )
                logger.warning(
                    "knowledge_publish_deferred",
                    document_id=document_id,
                    new_version=new_version,
                    switch_at=switch_at,
                    deferred_switch_at=deferred_at,
                    reason=mask_text(reason),
                )
                return PublishResult(
                    outcome="deferred",
                    document_id=document_id,
                    new_version=new_version,
                    old_version=old_version,
                    switch_at=switch_at,
                    deferred_switch_at=deferred_at,
                    reason=mask_text(reason),
                )

            return await self._execute_publish_locked(
                target=target,
                manifest=manifest,
                document_id=document_id,
                new_version=new_version,
                switch_at=switch_at,
                specs=specs,
                new_effective_to=new_effective_to,
                requested_old_version=old_version,
                lead_seconds=lead_seconds,
            )

    async def _execute_publish_locked(
        self,
        *,
        target: str,
        manifest: PublishManifest,
        document_id: str,
        new_version: str,
        switch_at: int,
        specs: list[ExpectedChunkSpec],
        new_effective_to: int | None,
        requested_old_version: str | None,
        lead_seconds: int,
    ) -> PublishResult:
        # Step 1: Read all current Qdrant points for this document_id.
        try:
            all_records = await scroll_document_points(
                self._collection_manager.client,
                target,
                document_id=document_id,
                timeout=self._readback_timeout,
            )
        except TimeoutError:
            deferred_at = self._now_fn() + max(lead_seconds, 1)
            reason = (
                f"Pre-publish readback timed out for {document_id}@{new_version} "
                f"after {self._readback_timeout}s"
            )
            logger.warning(
                "knowledge_publish_deferred",
                document_id=document_id,
                new_version=new_version,
                switch_at=switch_at,
                deferred_switch_at=deferred_at,
                reason=mask_text(reason),
            )
            return PublishResult(
                outcome="deferred",
                document_id=document_id,
                new_version=new_version,
                old_version=requested_old_version,
                switch_at=switch_at,
                deferred_switch_at=deferred_at,
                reason=mask_text(reason),
            )

        records_by_version: dict[str, list[models.Record]] = {}
        for rec in all_records:
            ver = (rec.payload or {}).get("version")
            if isinstance(ver, str):
                records_by_version.setdefault(ver, []).append(rec)

        # Verify new version draft points completely before any mutation.
        new_records = records_by_version.get(new_version, [])
        if not new_records:
            reason = f"Draft points missing for {document_id}@{new_version}"
            return PublishResult(
                outcome="rolled_back",
                document_id=document_id,
                new_version=new_version,
                old_version=requested_old_version,
                switch_at=switch_at,
                reason=mask_text(reason),
            )

        # Draft points may carry their frontmatter effective_from/effective_to prior to switch.
        ok_new_iv, draft_eff_from, draft_eff_to, iv_err = _extract_version_interval(
            new_records, version=new_version
        )
        if not ok_new_iv or draft_eff_from is None:
            reason = iv_err or f"Invalid draft interval for {document_id}@{new_version}"
            return PublishResult(
                outcome="rolled_back",
                document_id=document_id,
                new_version=new_version,
                old_version=requested_old_version,
                switch_at=switch_at,
                reason=mask_text(reason),
            )

        draft_check = verify_version_records(
            new_records,
            specs,
            document_id=document_id,
            version=new_version,
            expected_status="draft",
            expected_effective_from=draft_eff_from,
            expected_effective_to=draft_eff_to,
        )
        if not draft_check.ok:
            reason = (
                f"Draft verification failed for {document_id}@{new_version}: "
                f"missing={len(draft_check.missing_point_ids)}, "
                f"unexpected={len(draft_check.unexpected_point_ids)}, "
                f"mismatches={len(draft_check.mismatched_fields)}"
            )
            return PublishResult(
                outcome="rolled_back",
                document_id=document_id,
                new_version=new_version,
                old_version=requested_old_version,
                switch_at=switch_at,
                reason=mask_text(reason),
            )

        # Detect existing published versions for this document_id.
        published_versions: dict[str, list[models.Record]] = {}
        for ver, recs in records_by_version.items():
            if ver == new_version:
                continue
            statuses = {(r.payload or {}).get("status") for r in recs}
            if "published" in statuses:
                if statuses != {"published"}:
                    reason = (
                        f"Mixed statuses detected on existing version {document_id}@{ver}: "
                        f"{sorted(str(s) for s in statuses)}"
                    )
                    await self._quarantine_document(
                        collection_name=target,
                        document_id=document_id,
                        reason=reason,
                    )
                    return PublishResult(
                        outcome="quarantined",
                        document_id=document_id,
                        new_version=new_version,
                        old_version=ver,
                        switch_at=switch_at,
                        reason=mask_text(reason),
                        quarantined=True,
                    )
                published_versions[ver] = recs

        # Validate existing published versions are non-overlapping.
        existing_intervals: list[tuple[str, int, int | None]] = []
        parsed_pub_intervals: dict[str, tuple[int, int | None]] = {}
        for ver, recs in published_versions.items():
            ok_iv, eff_from, eff_to, err = _extract_version_interval(recs, version=ver)
            if not ok_iv or eff_from is None:
                reason = err or f"Invalid interval on published version {document_id}@{ver}"
                await self._quarantine_document(
                    collection_name=target,
                    document_id=document_id,
                    reason=reason,
                )
                return PublishResult(
                    outcome="quarantined",
                    document_id=document_id,
                    new_version=new_version,
                    old_version=ver,
                    switch_at=switch_at,
                    reason=mask_text(reason),
                    quarantined=True,
                )
            existing_intervals.append((ver, eff_from, eff_to))
            parsed_pub_intervals[ver] = (eff_from, eff_to)

        non_overlap, overlap_err = check_intervals_non_overlapping(existing_intervals)
        if not non_overlap:
            reason = overlap_err or f"Existing published intervals overlap for {document_id}"
            await self._quarantine_document(
                collection_name=target,
                document_id=document_id,
                reason=reason,
            )
            return PublishResult(
                outcome="quarantined",
                document_id=document_id,
                new_version=new_version,
                old_version=requested_old_version,
                switch_at=switch_at,
                reason=mask_text(reason),
                quarantined=True,
            )

        # Resolve old_version to close at switch_at (if any).
        resolved_old_version: str | None = requested_old_version
        if resolved_old_version is not None:
            if resolved_old_version not in published_versions:
                raise KnowledgePublishError(
                    f"Specified old_version {document_id}@{resolved_old_version} is not published"
                )
        else:
            # Find any published version whose interval covers switch_at (or stays open).
            overlapping_with_new = [
                ver
                for ver, (eff_from, eff_to) in parsed_pub_intervals.items()
                if (eff_to is None or switch_at < eff_to)
                and (new_effective_to is None or eff_from < new_effective_to)
            ]
            if len(overlapping_with_new) > 1:
                reason = (
                    f"Multiple published versions overlap switch boundary T={switch_at} "
                    f"for {document_id}: {sorted(overlapping_with_new)}"
                )
                await self._quarantine_document(
                    collection_name=target,
                    document_id=document_id,
                    reason=reason,
                )
                return PublishResult(
                    outcome="quarantined",
                    document_id=document_id,
                    new_version=new_version,
                    old_version=None,
                    switch_at=switch_at,
                    reason=mask_text(reason),
                    quarantined=True,
                )
            if len(overlapping_with_new) == 1:
                resolved_old_version = overlapping_with_new[0]

        old_orig_from: int | None = None
        old_orig_to: int | None = None
        old_point_ids: list[str] = []
        old_chunk_ids: list[str] = []
        old_digests: dict[str, str] = {}
        old_product_model: str | None = None
        old_doc_type: Literal["manual", "policy", "faq"] | None = None

        if resolved_old_version is not None:
            old_recs = published_versions[resolved_old_version]
            old_orig_from, old_orig_to = parsed_pub_intervals[resolved_old_version]
            if switch_at <= old_orig_from:
                raise KnowledgePublishError(
                    f"switch_at ({switch_at}) must be strictly greater than old version "
                    f"{document_id}@{resolved_old_version} effective_from ({old_orig_from})"
                )
            old_point_ids = sorted(str(r.id) for r in old_recs)
            for rec in old_recs:
                p = rec.payload or {}
                cid = p.get("chunk_id")
                cdig = p.get("content_digest")
                if isinstance(cid, str):
                    old_chunk_ids.append(cid)
                if isinstance(cdig, str):
                    old_digests[str(rec.id)] = cdig
            old_chunk_ids.sort()
            first_old_payload = old_recs[0].payload or {}
            old_product_model = str(first_old_payload.get("product_model", "ALL"))
            raw_old_doc_type = first_old_payload.get("doc_type")
            if raw_old_doc_type in ("manual", "policy", "faq"):
                old_doc_type = raw_old_doc_type

            # Cross-check old version against persisted manifest if already tracked.
            existing_doc_state = manifest.documents.get(document_id)
            if (
                existing_doc_state is not None
                and resolved_old_version in existing_doc_state.verified_versions
            ):
                verified_old = existing_doc_state.verified_versions[resolved_old_version]
                if (
                    sorted(verified_old.point_ids) != old_point_ids
                    or verified_old.content_digests != old_digests
                ):
                    reason = (
                        f"Existing published version {document_id}@{resolved_old_version} "
                        f"diverged from verified publish manifest"
                    )
                    await self._quarantine_document(
                        collection_name=target,
                        document_id=document_id,
                        reason=reason,
                    )
                    return PublishResult(
                        outcome="quarantined",
                        document_id=document_id,
                        new_version=new_version,
                        old_version=resolved_old_version,
                        switch_at=switch_at,
                        reason=mask_text(reason),
                        quarantined=True,
                    )

        # Persist pending_switch BEFORE mutating Qdrant payloads (enables crash recovery).
        operation_id = f"pub-{uuid.uuid4().hex[:12]}"
        now_ts = self._now_fn()
        pending = PendingSwitchRecord(
            operation_id=operation_id,
            document_id=document_id,
            new_version=new_version,
            old_version=resolved_old_version,
            switch_at=switch_at,
            new_effective_to=new_effective_to,
            old_original_effective_from=old_orig_from,
            old_original_effective_to=old_orig_to,
            new_product_model=specs[0].product_model,
            new_doc_type=specs[0].doc_type,
            old_product_model=old_product_model,
            old_doc_type=old_doc_type,
            new_expected_point_ids=sorted(s.point_id for s in specs),
            new_expected_chunk_ids=sorted(s.chunk_id for s in specs),
            new_expected_digests={s.point_id: s.content_digest for s in specs},
            old_expected_point_ids=old_point_ids,
            old_expected_chunk_ids=old_chunk_ids,
            old_expected_digests=old_digests,
            phase="updating_versions",
            started_at=now_ts,
            updated_at=now_ts,
        )

        def _set_pending(m: PublishManifest) -> None:
            st = m.get_or_create_document(document_id)
            st.pending_switch = pending

        await self._update_manifest(target, _set_pending)

        # Step 3: Close old version's interval (effective_to = T) & publish new version.
        try:
            if resolved_old_version is not None and old_point_ids:
                await self._set_points_payload(
                    collection_name=target,
                    point_ids=old_point_ids,
                    payload={"effective_to": switch_at},
                )
            await self._set_points_payload(
                collection_name=target,
                point_ids=[s.point_id for s in specs],
                payload={
                    "status": "published",
                    "effective_from": switch_at,
                    "effective_to": new_effective_to,
                },
            )
        except Exception as exc:
            is_timeout = isinstance(exc, TimeoutError)
            reason = f"Payload update failed for {document_id}@{new_version}: {exc}"
            return await self._rollback_or_quarantine(
                target=target,
                pending=pending,
                reason=reason,
                was_timeout_or_deadline=is_timeout,
                lead_seconds=lead_seconds,
            )

        # Mark phase="verifying" before readback.
        pending.phase = "verifying"
        pending.updated_at = self._now_fn()
        await self._update_manifest(target, _set_pending)

        # Step 4: Before T, read back EVERY point of BOTH old and new versions.
        if lead_seconds > 0 and self._now_fn() >= switch_at:
            reason = (
                f"Pre-switch verification deadline missed for {document_id}@{new_version}: "
                f"now={self._now_fn()} >= T={switch_at}"
            )
            return await self._rollback_or_quarantine(
                target=target,
                pending=pending,
                reason=reason,
                was_timeout_or_deadline=True,
                lead_seconds=lead_seconds,
            )

        ok_verify, verify_err, timed_out = await self._verify_switched_state(
            target=target,
            pending=pending,
            new_specs=specs,
        )
        if not ok_verify:
            return await self._rollback_or_quarantine(
                target=target,
                pending=pending,
                reason=verify_err or f"Dual-version readback failed for {document_id}",
                was_timeout_or_deadline=timed_out,
                lead_seconds=lead_seconds,
            )

        # Re-check clock after readback to guarantee verification completed strictly before T.
        if lead_seconds > 0 and self._now_fn() >= switch_at:
            reason = (
                f"Readback verification finished after switch boundary T={switch_at} "
                f"for {document_id}@{new_version}"
            )
            return await self._rollback_or_quarantine(
                target=target,
                pending=pending,
                reason=reason,
                was_timeout_or_deadline=True,
                lead_seconds=lead_seconds,
            )

        # Commit verified versions into persisted PublishManifest.
        verified_at = self._now_fn()

        def _commit_verified(m: PublishManifest) -> None:
            st = m.get_or_create_document(document_id)
            st.verified_versions[new_version] = VerifiedVersionRecord(
                document_id=document_id,
                version=new_version,
                status="published",
                effective_from=switch_at,
                effective_to=new_effective_to,
                product_model=pending.new_product_model,
                doc_type=pending.new_doc_type,
                chunk_ids=list(pending.new_expected_chunk_ids),
                point_ids=list(pending.new_expected_point_ids),
                content_digests=dict(pending.new_expected_digests),
                verified_at=verified_at,
            )
            if (
                resolved_old_version is not None
                and old_orig_from is not None
                and pending.old_doc_type is not None
            ):
                st.verified_versions[resolved_old_version] = VerifiedVersionRecord(
                    document_id=document_id,
                    version=resolved_old_version,
                    status="published",
                    effective_from=old_orig_from,
                    effective_to=switch_at,
                    product_model=pending.old_product_model or "ALL",
                    doc_type=pending.old_doc_type,
                    chunk_ids=list(pending.old_expected_chunk_ids),
                    point_ids=list(pending.old_expected_point_ids),
                    content_digests=dict(pending.old_expected_digests),
                    verified_at=verified_at,
                )
                pending.phase = "awaiting_archive"
                pending.updated_at = verified_at
                st.pending_switch = pending
            else:
                st.pending_switch = None

        await self._update_manifest(target, _commit_verified)
        logger.info(
            "knowledge_version_published",
            document_id=document_id,
            new_version=new_version,
            old_version=resolved_old_version,
            switch_at=switch_at,
            operation_id=operation_id,
            collection=target,
        )
        return PublishResult(
            outcome="published",
            document_id=document_id,
            new_version=new_version,
            old_version=resolved_old_version,
            switch_at=switch_at,
        )

    async def _verify_switched_state(
        self,
        *,
        target: str,
        pending: PendingSwitchRecord,
        new_specs: Sequence[ExpectedChunkSpec] | None = None,
    ) -> tuple[bool, str | None, bool]:
        """Read back ALL points of the document and verify both versions and non-overlap."""
        try:
            all_records = await scroll_document_points(
                self._collection_manager.client,
                target,
                document_id=pending.document_id,
                timeout=self._readback_timeout,
            )
        except TimeoutError:
            return (
                False,
                f"Dual-version readback timed out for {pending.document_id}@{pending.new_version}",
                True,
            )
        except Exception as exc:
            return (
                False,
                f"Dual-version readback failed for {pending.document_id}: {exc}",
                False,
            )

        by_version: dict[str, list[models.Record]] = {}
        for rec in all_records:
            ver = (rec.payload or {}).get("version")
            if isinstance(ver, str):
                by_version.setdefault(ver, []).append(rec)

        # 1. Verify new version completeness, status, interval, and digests.
        new_recs = by_version.get(pending.new_version, [])
        if new_specs is not None:
            new_res = verify_version_records(
                new_recs,
                new_specs,
                document_id=pending.document_id,
                version=pending.new_version,
                expected_status="published",
                expected_effective_from=pending.switch_at,
                expected_effective_to=pending.new_effective_to,
            )
            if not new_res.ok:
                return (
                    False,
                    f"New version readback failed for {pending.document_id}@{pending.new_version}: "
                    f"missing={len(new_res.missing_point_ids)}, "
                    f"unexpected={len(new_res.unexpected_point_ids)}, "
                    f"mismatches={len(new_res.mismatched_fields)}",
                    False,
                )
        else:
            ok_new, err_new = self._verify_records_against_pending(
                new_recs,
                expected_point_ids=pending.new_expected_point_ids,
                expected_digests=pending.new_expected_digests,
                expected_status="published",
                expected_effective_from=pending.switch_at,
                expected_effective_to=pending.new_effective_to,
                label=f"{pending.document_id}@{pending.new_version}",
            )
            if not ok_new:
                return False, err_new, False

        # 2. Verify old version completeness, status, closed interval [old_from, T), and digests.
        if pending.old_version is not None:
            if pending.old_original_effective_from is None:
                return False, "Missing old_original_effective_from in pending_switch", False
            old_recs = by_version.get(pending.old_version, [])
            ok_old, err_old = self._verify_records_against_pending(
                old_recs,
                expected_point_ids=pending.old_expected_point_ids,
                expected_digests=pending.old_expected_digests,
                expected_status="published",
                expected_effective_from=pending.old_original_effective_from,
                expected_effective_to=pending.switch_at,
                label=f"{pending.document_id}@{pending.old_version}",
            )
            if not ok_old:
                return False, err_old, False

        # 3. Verify ALL published versions for this document have non-overlapping [from, to).
        published_intervals: list[tuple[str, int, int | None]] = []
        for ver, recs in by_version.items():
            statuses = {(r.payload or {}).get("status") for r in recs}
            if "published" not in statuses:
                continue
            if statuses != {"published"}:
                return (
                    False,
                    f"Partial status update detected on {pending.document_id}@{ver}",
                    False,
                )
            ok_iv, eff_from, eff_to, err_iv = _extract_version_interval(recs, version=ver)
            if not ok_iv or eff_from is None:
                return False, err_iv or f"Invalid interval on {pending.document_id}@{ver}", False
            published_intervals.append((ver, eff_from, eff_to))

        non_overlap, overlap_err = check_intervals_non_overlapping(published_intervals)
        if not non_overlap:
            return False, overlap_err, False

        return True, None, False

    @staticmethod
    def _verify_records_against_pending(
        records: Sequence[models.Record],
        *,
        expected_point_ids: Sequence[str],
        expected_digests: Mapping[str, str],
        expected_status: VersionStatus,
        expected_effective_from: int,
        expected_effective_to: int | None,
        label: str,
    ) -> tuple[bool, str | None]:
        actual_by_id = {str(r.id): r for r in records}
        expected_set = set(expected_point_ids)
        if set(actual_by_id.keys()) != expected_set:
            missing = len(expected_set - set(actual_by_id.keys()))
            extra = len(set(actual_by_id.keys()) - expected_set)
            return False, f"Point set mismatch for {label}: missing={missing}, unexpected={extra}"

        for pid in sorted(expected_set):
            payload = actual_by_id[pid].payload or {}
            if payload.get("status") != expected_status:
                return (
                    False,
                    f"Status mismatch for {label} point {pid}: "
                    f"expected {expected_status!r}, got {payload.get('status')!r}",
                )
            if payload.get("effective_from") != expected_effective_from:
                return (
                    False,
                    f"effective_from mismatch for {label} point {pid}: "
                    f"expected {expected_effective_from}, got {payload.get('effective_from')}",
                )
            if payload.get("effective_to") != expected_effective_to:
                return (
                    False,
                    f"effective_to mismatch for {label} point {pid}: "
                    f"expected {expected_effective_to}, got {payload.get('effective_to')}",
                )
            if payload.get("content_digest") != expected_digests.get(pid):
                return False, f"content_digest mismatch for {label} point {pid}"
        return True, None

    async def _rollback_or_quarantine(
        self,
        *,
        target: str,
        pending: PendingSwitchRecord,
        reason: str,
        was_timeout_or_deadline: bool,
        lead_seconds: int,
    ) -> PublishResult:
        """Roll back new version to draft & restore old version; quarantine if unprovable."""
        safe_reason = mask_text(reason)
        pending.phase = "rolling_back"
        pending.updated_at = self._now_fn()

        with contextlib.suppress(Exception):
            await self._update_manifest(
                target,
                lambda m: setattr(
                    m.get_or_create_document(pending.document_id), "pending_switch", pending
                ),
            )

        # Attempt rollback mutations in Qdrant.
        try:
            await self._set_points_payload(
                collection_name=target,
                point_ids=pending.new_expected_point_ids,
                payload={"status": "draft"},
            )
            if (
                pending.old_version is not None
                and pending.old_expected_point_ids
                and pending.old_original_effective_from is not None
            ):
                await self._set_points_payload(
                    collection_name=target,
                    point_ids=pending.old_expected_point_ids,
                    payload={
                        "status": "published",
                        "effective_from": pending.old_original_effective_from,
                        "effective_to": pending.old_original_effective_to,
                    },
                )
        except Exception as rb_exc:
            quarantine_reason = f"{safe_reason}; rollback write failed: {rb_exc}"
            await self._quarantine_document(
                collection_name=target,
                document_id=pending.document_id,
                reason=quarantine_reason,
                operation_id=pending.operation_id,
            )
            return PublishResult(
                outcome="quarantined",
                document_id=pending.document_id,
                new_version=pending.new_version,
                old_version=pending.old_version,
                switch_at=pending.switch_at,
                reason=mask_text(quarantine_reason),
                quarantined=True,
            )

        # Read-back verify that rollback restored full consistency.
        ok_rb, rb_err = await self._verify_rollback_state(target=target, pending=pending)
        if not ok_rb:
            quarantine_reason = f"{safe_reason}; rollback verification failed: {rb_err}"
            await self._quarantine_document(
                collection_name=target,
                document_id=pending.document_id,
                reason=quarantine_reason,
                operation_id=pending.operation_id,
            )
            return PublishResult(
                outcome="quarantined",
                document_id=pending.document_id,
                new_version=pending.new_version,
                old_version=pending.old_version,
                switch_at=pending.switch_at,
                reason=mask_text(quarantine_reason),
                quarantined=True,
            )

        # Rollback proven consistent: restore manifest and clear pending_switch.
        now_ts = self._now_fn()

        def _restore_manifest(m: PublishManifest) -> None:
            st = m.get_or_create_document(pending.document_id)
            st.verified_versions.pop(pending.new_version, None)
            if (
                pending.old_version is not None
                and pending.old_original_effective_from is not None
                and pending.old_doc_type is not None
            ):
                st.verified_versions[pending.old_version] = VerifiedVersionRecord(
                    document_id=pending.document_id,
                    version=pending.old_version,
                    status="published",
                    effective_from=pending.old_original_effective_from,
                    effective_to=pending.old_original_effective_to,
                    product_model=pending.old_product_model or "ALL",
                    doc_type=pending.old_doc_type,
                    chunk_ids=list(pending.old_expected_chunk_ids),
                    point_ids=list(pending.old_expected_point_ids),
                    content_digests=dict(pending.old_expected_digests),
                    verified_at=now_ts,
                )
            st.pending_switch = None

        await self._update_manifest(target, _restore_manifest)
        deferred_at = now_ts + max(lead_seconds, 1) if was_timeout_or_deadline else None
        outcome: PublishOutcome = "deferred" if was_timeout_or_deadline else "rolled_back"
        logger.warning(
            "knowledge_publish_rolled_back",
            document_id=pending.document_id,
            new_version=pending.new_version,
            old_version=pending.old_version,
            outcome=outcome,
            deferred_switch_at=deferred_at,
            operation_id=pending.operation_id,
            reason=safe_reason,
        )
        return PublishResult(
            outcome=outcome,
            document_id=pending.document_id,
            new_version=pending.new_version,
            old_version=pending.old_version,
            switch_at=pending.switch_at,
            deferred_switch_at=deferred_at,
            reason=safe_reason,
            quarantined=False,
        )

    async def _verify_rollback_state(
        self,
        *,
        target: str,
        pending: PendingSwitchRecord,
    ) -> tuple[bool, str | None]:
        """Prove that new version is no longer published and old version is fully restored."""
        try:
            all_records = await scroll_document_points(
                self._collection_manager.client,
                target,
                document_id=pending.document_id,
                timeout=self._readback_timeout,
            )
        except TimeoutError:
            return False, f"Rollback readback timed out for {pending.document_id}"
        except Exception as exc:
            return False, f"Rollback readback failed for {pending.document_id}: {exc}"

        by_version: dict[str, list[models.Record]] = {}
        for rec in all_records:
            ver = (rec.payload or {}).get("version")
            if isinstance(ver, str):
                by_version.setdefault(ver, []).append(rec)

        # Ensure NO point of new_version remains published.
        for rec in by_version.get(pending.new_version, []):
            if (rec.payload or {}).get("status") == "published":
                return (
                    False,
                    f"New version {pending.document_id}@{pending.new_version} "
                    f"still has published point {rec.id} after rollback",
                )

        # Ensure old version (if any) is completely intact with original interval.
        if pending.old_version is not None:
            if pending.old_original_effective_from is None:
                return False, "Missing old_original_effective_from during rollback verify"
            old_recs = by_version.get(pending.old_version, [])
            ok_old, err_old = self._verify_records_against_pending(
                old_recs,
                expected_point_ids=pending.old_expected_point_ids,
                expected_digests=pending.old_expected_digests,
                expected_status="published",
                expected_effective_from=pending.old_original_effective_from,
                expected_effective_to=pending.old_original_effective_to,
                label=f"{pending.document_id}@{pending.old_version}",
            )
            if not ok_old:
                return False, err_old

        # Ensure all remaining published versions are non-overlapping.
        published_intervals: list[tuple[str, int, int | None]] = []
        for ver, recs in by_version.items():
            statuses = {(r.payload or {}).get("status") for r in recs}
            if "published" not in statuses:
                continue
            if statuses != {"published"}:
                return False, f"Mixed statuses on {pending.document_id}@{ver} after rollback"
            ok_iv, eff_from, eff_to, err_iv = _extract_version_interval(recs, version=ver)
            if not ok_iv or eff_from is None:
                return False, err_iv or f"Invalid interval on {pending.document_id}@{ver}"
            published_intervals.append((ver, eff_from, eff_to))

        non_overlap, overlap_err = check_intervals_non_overlapping(published_intervals)
        if not non_overlap:
            return False, overlap_err
        return True, None

    async def archive_after_switch(
        self,
        *,
        document_id: str,
        collection_name: str | None = None,
    ) -> ArchiveResult:
        """Archive superseded versions strictly after ``now >= effective_to`` (T)."""
        target = collection_name or self._collection_manager.collection_name
        await self._collection_manager.verify_before_write(target)

        lock = self._get_doc_lock(document_id)
        if lock.locked():
            raise ConcurrentPublishError(
                f"Concurrent publish/archive already in progress for document_id={document_id!r}"
            )

        async with lock:
            return await self._archive_locked(target=target, document_id=document_id)

    async def _archive_locked(
        self,
        *,
        target: str,
        document_id: str,
    ) -> ArchiveResult:
        manifest = await self._manifest_store.load(target)
        doc_state = manifest.documents.get(document_id)
        if doc_state is None:
            return ArchiveResult(document_id=document_id, archived_versions=())
        if doc_state.quarantined:
            raise DocumentQuarantinedError(
                f"Document {document_id!r} is quarantined: {doc_state.quarantine_reason}"
            )

        now = self._now_fn()
        pending = doc_state.pending_switch
        if pending is not None and pending.phase == "awaiting_archive" and now < pending.switch_at:
            return ArchiveResult(
                document_id=document_id,
                archived_versions=(),
                skipped_not_yet_due=True,
                reason=f"Switch boundary T={pending.switch_at} not yet reached (now={now})",
            )

        due_versions = [
            ver
            for ver, rec in doc_state.verified_versions.items()
            if rec.status == "published"
            and rec.effective_to is not None
            and now >= rec.effective_to
        ]
        if not due_versions:
            return ArchiveResult(
                document_id=document_id,
                archived_versions=(),
                skipped_not_yet_due=bool(
                    pending is not None and pending.phase == "awaiting_archive"
                ),
            )

        archived: list[str] = []
        for ver in sorted(due_versions):
            rec = doc_state.verified_versions[ver]
            try:
                await self._set_points_payload(
                    collection_name=target,
                    point_ids=rec.point_ids,
                    payload={"status": "archived"},
                )
                readback_recs = await scroll_document_points(
                    self._collection_manager.client,
                    target,
                    document_id=document_id,
                    version=ver,
                    timeout=self._readback_timeout,
                )
                ok_arch, arch_err = self._verify_records_against_pending(
                    readback_recs,
                    expected_point_ids=rec.point_ids,
                    expected_digests=rec.content_digests,
                    expected_status="archived",
                    expected_effective_from=rec.effective_from,
                    expected_effective_to=rec.effective_to,
                    label=f"{document_id}@{ver}",
                )
                if not ok_arch:
                    raise KnowledgePublishError(
                        arch_err or f"Archive readback failed for {document_id}@{ver}"
                    )
            except Exception as exc:
                reason = f"Failed to archive expired version {document_id}@{ver}: {exc}"
                await self._quarantine_document(
                    collection_name=target,
                    document_id=document_id,
                    reason=reason,
                )
                return ArchiveResult(
                    document_id=document_id,
                    archived_versions=tuple(archived),
                    quarantined=True,
                    reason=mask_text(reason),
                )
            archived.append(ver)

        def _mark_archived(m: PublishManifest) -> None:
            st = m.get_or_create_document(document_id)
            for ver in archived:
                if ver in st.verified_versions:
                    st.verified_versions[ver].status = "archived"
            if (
                st.pending_switch is not None
                and st.pending_switch.phase == "awaiting_archive"
                and (
                    st.pending_switch.old_version is None
                    or st.pending_switch.old_version in archived
                )
            ):
                st.pending_switch = None

        await self._update_manifest(target, _mark_archived)
        logger.info(
            "knowledge_versions_archived",
            document_id=document_id,
            archived_versions=archived,
            collection=target,
        )
        return ArchiveResult(
            document_id=document_id,
            archived_versions=tuple(archived),
        )

    async def reconcile_unfinished_publishes(
        self,
        *,
        collection_name: str | None = None,
    ) -> list[ReconciliationItem]:
        """Startup/restart reconciliation for persisted ``pending_switch`` operations."""
        target = collection_name or self._collection_manager.collection_name
        await self._collection_manager.verify_before_write(target)

        manifest = await self._manifest_store.load(target)
        pending_doc_ids = sorted(
            doc_id
            for doc_id, state in manifest.documents.items()
            if state.pending_switch is not None and not state.quarantined
        )

        results: list[ReconciliationItem] = []
        for doc_id in pending_doc_ids:
            lock = self._get_doc_lock(doc_id)
            async with lock:
                latest_manifest = await self._manifest_store.load(target)
                state = latest_manifest.documents.get(doc_id)
                if state is None or state.quarantined or state.pending_switch is None:
                    continue
                pending = state.pending_switch
                item = await self._reconcile_single_locked(target=target, pending=pending)
                results.append(item)

        return results

    async def _reconcile_single_locked(
        self,
        *,
        target: str,
        pending: PendingSwitchRecord,
    ) -> ReconciliationItem:
        now = self._now_fn()

        if pending.phase == "awaiting_archive":
            if now >= pending.switch_at:
                arch_res = await self._archive_locked(
                    target=target,
                    document_id=pending.document_id,
                )
                if arch_res.quarantined:
                    return ReconciliationItem(
                        document_id=pending.document_id,
                        operation_id=pending.operation_id,
                        new_version=pending.new_version,
                        old_version=pending.old_version,
                        outcome="quarantined",
                        reason=arch_res.reason,
                    )
                return ReconciliationItem(
                    document_id=pending.document_id,
                    operation_id=pending.operation_id,
                    new_version=pending.new_version,
                    old_version=pending.old_version,
                    outcome="archived",
                )
            # Before T: re-verify dual-version integrity.
            ok_v, v_err, _ = await self._verify_switched_state(target=target, pending=pending)
            if ok_v:
                return ReconciliationItem(
                    document_id=pending.document_id,
                    operation_id=pending.operation_id,
                    new_version=pending.new_version,
                    old_version=pending.old_version,
                    outcome="still_awaiting_archive",
                )
            rb_res = await self._rollback_or_quarantine(
                target=target,
                pending=pending,
                reason=v_err or "Inconsistent awaiting_archive state detected on restart",
                was_timeout_or_deadline=False,
                lead_seconds=self._min_lead_seconds,
            )
            return ReconciliationItem(
                document_id=pending.document_id,
                operation_id=pending.operation_id,
                new_version=pending.new_version,
                old_version=pending.old_version,
                outcome="quarantined" if rb_res.quarantined else "rolled_back",
                reason=rb_res.reason,
            )

        # In-flight phases: started | updating_versions | verifying | rolling_back
        if pending.phase != "rolling_back" and now < pending.switch_at:
            ok_v, v_err, _ = await self._verify_switched_state(target=target, pending=pending)
            if ok_v:
                # Both versions are already completely updated and valid before T -> finalize.
                verified_at = self._now_fn()

                def _finalize(m: PublishManifest) -> None:
                    st = m.get_or_create_document(pending.document_id)
                    st.verified_versions[pending.new_version] = VerifiedVersionRecord(
                        document_id=pending.document_id,
                        version=pending.new_version,
                        status="published",
                        effective_from=pending.switch_at,
                        effective_to=pending.new_effective_to,
                        product_model=pending.new_product_model,
                        doc_type=pending.new_doc_type,
                        chunk_ids=list(pending.new_expected_chunk_ids),
                        point_ids=list(pending.new_expected_point_ids),
                        content_digests=dict(pending.new_expected_digests),
                        verified_at=verified_at,
                    )
                    if (
                        pending.old_version is not None
                        and pending.old_original_effective_from is not None
                        and pending.old_doc_type is not None
                    ):
                        st.verified_versions[pending.old_version] = VerifiedVersionRecord(
                            document_id=pending.document_id,
                            version=pending.old_version,
                            status="published",
                            effective_from=pending.old_original_effective_from,
                            effective_to=pending.switch_at,
                            product_model=pending.old_product_model or "ALL",
                            doc_type=pending.old_doc_type,
                            chunk_ids=list(pending.old_expected_chunk_ids),
                            point_ids=list(pending.old_expected_point_ids),
                            content_digests=dict(pending.old_expected_digests),
                            verified_at=verified_at,
                        )
                        pending.phase = "awaiting_archive"
                        pending.updated_at = verified_at
                        st.pending_switch = pending
                    else:
                        st.pending_switch = None

                await self._update_manifest(target, _finalize)
                return ReconciliationItem(
                    document_id=pending.document_id,
                    operation_id=pending.operation_id,
                    new_version=pending.new_version,
                    old_version=pending.old_version,
                    outcome="completed",
                )
            reason = (
                v_err
                or f"Unfinished publish {pending.operation_id} incomplete on restart; rolling back"
            )
        else:
            reason = (
                f"Unfinished publish {pending.operation_id} in phase={pending.phase!r} "
                f"at now={now} (T={pending.switch_at}); rolling back"
            )

        rb_res = await self._rollback_or_quarantine(
            target=target,
            pending=pending,
            reason=reason,
            was_timeout_or_deadline=False,
            lead_seconds=self._min_lead_seconds,
        )
        return ReconciliationItem(
            document_id=pending.document_id,
            operation_id=pending.operation_id,
            new_version=pending.new_version,
            old_version=pending.old_version,
            outcome="quarantined" if rb_res.quarantined else "rolled_back",
            reason=rb_res.reason,
        )


__all__ = [
    "PUBLISH_MANIFEST_POINT_ID",
    "PUBLISH_MANIFEST_RECORD_TYPE",
    "PUBLISH_MANIFEST_SCHEMA_VERSION",
    "ArchiveResult",
    "ConcurrentPublishError",
    "DocumentPublishState",
    "DocumentQuarantinedError",
    "InMemoryPublishManifestStore",
    "KnowledgePublishError",
    "KnowledgePublisher",
    "PendingSwitchRecord",
    "PublishManifest",
    "PublishManifestStore",
    "PublishOutcome",
    "PublishPhase",
    "PublishResult",
    "QdrantPublishManifestStore",
    "ReconcileOutcome",
    "ReconciliationItem",
    "VerifiedVersionRecord",
    "check_intervals_non_overlapping",
    "is_version_visible_at",
]
