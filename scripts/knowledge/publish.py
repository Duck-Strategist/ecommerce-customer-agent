"""CLI for idempotent knowledge draft ingestion, scheduled publishing, archiving, and recovery.

Usage examples:
  uv run python -m scripts.knowledge.publish ingest-draft --kb-dir data/knowledge_base --dry-run
  uv run python -m scripts.knowledge.publish publish --document-id kb-prod-nova-x1-pro-manual \
      --version 2027.01.v2 --switch-at 1798761600 \
      --manifest evals/datasets/m2/knowledge_manifest.json
  uv run python -m scripts.knowledge.publish archive --document-id kb-prod-nova-x1-pro-manual
  uv run python -m scripts.knowledge.publish reconcile
  uv run python -m scripts.knowledge.publish status
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.observability.logging import configure_logging, get_logger
from ecommerce_customer_agent.observability.masking import mask_text
from ecommerce_customer_agent.rag.chunker import (
    KnowledgeManifest,
    MarkdownKnowledgeChunker,
    ParsedDocument,
    parse_and_validate_document,
)
from ecommerce_customer_agent.rag.collection import (
    QdrantCollectionManager,
    VectorSpaceBinding,
    create_qdrant_client,
)
from ecommerce_customer_agent.rag.indexer import KnowledgeIndexer
from ecommerce_customer_agent.rag.providers import create_embedding_provider
from ecommerce_customer_agent.rag.publisher import KnowledgePublisher

logger = get_logger(__name__)

DEFAULT_KB_DIR = Path("data/knowledge_base")
DEFAULT_MANIFEST_PATH = Path("evals/datasets/m2/knowledge_manifest.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scripts.knowledge.publish",
        description=(
            "Idempotent knowledge draft ingestion, scheduled publishing, and crash recovery."
        ),
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="Override target Qdrant collection name (defaults to binding-derived collection).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Structured log level (default: INFO).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # ingest-draft
    p_ingest = subparsers.add_parser(
        "ingest-draft",
        help="Validate, chunk, and idempotently ingest Markdown document(s) as draft.",
    )
    p_ingest.add_argument(
        "--kb-dir",
        type=Path,
        default=DEFAULT_KB_DIR,
        help="Knowledge base directory containing products/ and policies/.",
    )
    p_ingest.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Ingest a single Markdown file instead of scanning --kb-dir.",
    )
    p_ingest.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional KnowledgeManifest JSON file to cross-verify chunks before ingestion.",
    )
    p_ingest.add_argument(
        "--document-id",
        default=None,
        help="Filter ingestion to a specific document_id.",
    )
    p_ingest.add_argument(
        "--version",
        default=None,
        help="Filter ingestion to a specific version.",
    )
    p_ingest.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and report planned draft chunks without writing to Qdrant.",
    )

    # publish
    p_pub = subparsers.add_parser(
        "publish",
        help="Schedule and verify a version switch at UTC epoch second T.",
    )
    p_pub.add_argument("--document-id", required=True, help="Target document_id.")
    p_pub.add_argument("--version", required=True, help="Draft version to publish.")
    p_pub.add_argument(
        "--switch-at",
        type=int,
        required=True,
        help="Switch boundary T in UTC epoch seconds.",
    )
    p_pub.add_argument(
        "--effective-to",
        type=int,
        default=None,
        help="Optional expiry UTC epoch second for the new version.",
    )
    p_pub.add_argument(
        "--old-version",
        default=None,
        help="Optional explicit superseded version to close at T.",
    )
    p_pub.add_argument(
        "--min-lead-seconds",
        type=int,
        default=30,
        help="Minimum pre-switch verification lead time in seconds (default: 30).",
    )
    p_pub.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="KnowledgeManifest JSON providing expected chunks and digests.",
    )
    p_pub.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate expected chunks and print switch plan without mutating Qdrant.",
    )

    # archive
    p_arch = subparsers.add_parser(
        "archive",
        help="Archive superseded versions whose effective_to <= now (after T).",
    )
    p_arch.add_argument(
        "--document-id",
        default=None,
        help="Target document_id (if omitted, checks all documents in PublishManifest).",
    )
    p_arch.add_argument(
        "--dry-run",
        action="store_true",
        help="Report eligible versions without mutating Qdrant.",
    )

    # reconcile
    p_rec = subparsers.add_parser(
        "reconcile",
        help="Reconcile unfinished pending_switch operations on startup/recovery.",
    )
    p_rec.add_argument(
        "--dry-run",
        action="store_true",
        help="List unfinished pending_switch operations without mutating Qdrant.",
    )

    # status
    subparsers.add_parser(
        "status",
        help="Inspect persisted PublishManifest state for the target collection.",
    )

    return parser


def _load_manifest(path: Path) -> KnowledgeManifest:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return KnowledgeManifest.model_validate(raw)


def _load_target_documents(args: argparse.Namespace) -> list[ParsedDocument]:
    chunker = MarkdownKnowledgeChunker()
    if args.file is not None:
        raw_text = args.file.read_text(encoding="utf-8")
        docs = [parse_and_validate_document(raw_text, source_path=args.file.as_posix())]
    else:
        docs, _, _ = chunker.load_directory(args.kb_dir)

    filtered: list[ParsedDocument] = []
    for doc in docs:
        if args.document_id and doc.metadata.document_id != args.document_id:
            continue
        if args.version and doc.metadata.version != args.version:
            continue
        filtered.append(doc)
    return filtered


async def _run_command(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    settings = Settings()
    binding = VectorSpaceBinding.from_settings(settings)
    collection_name = args.collection or binding.build_collection_name(
        settings.qdrant_collection_prefix
    )

    if args.command == "ingest-draft":
        docs = _load_target_documents(args)
        manifest = _load_manifest(args.manifest) if args.manifest is not None else None
        chunker = MarkdownKnowledgeChunker()
        if args.dry_run:
            planned = []
            for doc in docs:
                chunks = chunker.chunk_document(doc)
                planned.append(
                    {
                        "document_id": doc.metadata.document_id,
                        "version": doc.metadata.version,
                        "chunk_count": len(chunks),
                        "point_ids": [c.point_id for c in chunks],
                    }
                )
            return 0, {
                "command": "ingest-draft",
                "dry_run": True,
                "collection": collection_name,
                "planned_documents": planned,
            }

        client = create_qdrant_client(settings)
        embedding_provider = create_embedding_provider(settings)
        manager = QdrantCollectionManager(
            client,
            binding,
            collection_prefix=settings.qdrant_collection_prefix,
            collection_name=collection_name,
        )
        try:
            indexer = KnowledgeIndexer(
                collection_manager=manager,
                embedding_provider=embedding_provider,
                chunker=chunker,
            )
            ingested = []
            for doc in docs:
                if manifest is not None:
                    report = await indexer.ingest_manifest_document(
                        doc, manifest, collection_name=collection_name
                    )
                else:
                    report = await indexer.ingest_draft(doc, collection_name=collection_name)
                ingested.append(
                    {
                        "document_id": report.document_id,
                        "version": report.version,
                        "status": report.status,
                        "chunk_count": report.chunk_count,
                        "reused_existing_points": report.reused_existing_points,
                    }
                )
            return 0, {
                "command": "ingest-draft",
                "dry_run": False,
                "collection": collection_name,
                "ingested": ingested,
            }
        finally:
            await embedding_provider.aclose()
            await client.close()

    if args.command == "publish":
        manifest = _load_manifest(args.manifest)
        expected_chunks = [
            entry
            for entry in manifest.chunks
            if entry.document_id == args.document_id and entry.version == args.version
        ]
        if not expected_chunks:
            return 2, {
                "command": "publish",
                "error": (
                    f"Document {args.document_id}@{args.version} not found in "
                    f"{args.manifest.as_posix()}"
                ),
            }
        if args.dry_run:
            return 0, {
                "command": "publish",
                "dry_run": True,
                "collection": collection_name,
                "document_id": args.document_id,
                "version": args.version,
                "switch_at": args.switch_at,
                "effective_to": args.effective_to,
                "old_version": args.old_version,
                "expected_chunk_count": len(expected_chunks),
            }

        client = create_qdrant_client(settings)
        manager = QdrantCollectionManager(
            client,
            binding,
            collection_prefix=settings.qdrant_collection_prefix,
            collection_name=collection_name,
        )
        try:
            publisher = KnowledgePublisher(
                collection_manager=manager,
                min_verification_lead_seconds=args.min_lead_seconds,
            )
            res = await publisher.schedule_publish(
                document_id=args.document_id,
                new_version=args.version,
                switch_at=args.switch_at,
                expected_chunks=expected_chunks,
                new_effective_to=args.effective_to,
                old_version=args.old_version,
                collection_name=collection_name,
                min_lead_seconds=args.min_lead_seconds,
            )
            exit_code = 0 if res.outcome == "published" else 1
            return exit_code, {
                "command": "publish",
                "dry_run": False,
                "collection": collection_name,
                "outcome": res.outcome,
                "document_id": res.document_id,
                "new_version": res.new_version,
                "old_version": res.old_version,
                "switch_at": res.switch_at,
                "deferred_switch_at": res.deferred_switch_at,
                "quarantined": res.quarantined,
                "reason": res.reason,
            }
        finally:
            await client.close()

    client = create_qdrant_client(settings)
    manager = QdrantCollectionManager(
        client,
        binding,
        collection_prefix=settings.qdrant_collection_prefix,
        collection_name=collection_name,
    )
    try:
        publisher = KnowledgePublisher(collection_manager=manager)
        if args.command == "status":
            pub_manifest = await publisher.load_manifest(collection_name)
            return 0, {
                "command": "status",
                "collection": collection_name,
                "manifest": pub_manifest.model_dump(mode="json"),
            }

        if args.command == "archive":
            pub_manifest = await publisher.load_manifest(collection_name)
            doc_ids = (
                [args.document_id] if args.document_id else sorted(pub_manifest.documents.keys())
            )
            if args.dry_run:
                return 0, {
                    "command": "archive",
                    "dry_run": True,
                    "collection": collection_name,
                    "document_ids": doc_ids,
                }
            archive_items = []
            any_quarantined = False
            for doc_id in doc_ids:
                ares = await publisher.archive_after_switch(
                    document_id=doc_id, collection_name=collection_name
                )
                any_quarantined = any_quarantined or ares.quarantined
                archive_items.append(
                    {
                        "document_id": ares.document_id,
                        "archived_versions": list(ares.archived_versions),
                        "skipped_not_yet_due": ares.skipped_not_yet_due,
                        "quarantined": ares.quarantined,
                        "reason": ares.reason,
                    }
                )
            return (1 if any_quarantined else 0), {
                "command": "archive",
                "dry_run": False,
                "collection": collection_name,
                "results": archive_items,
            }

        if args.command == "reconcile":
            pub_manifest = await publisher.load_manifest(collection_name)
            pending_ops = [
                {
                    "document_id": doc_id,
                    "operation_id": st.pending_switch.operation_id,
                    "phase": st.pending_switch.phase,
                    "new_version": st.pending_switch.new_version,
                    "old_version": st.pending_switch.old_version,
                    "switch_at": st.pending_switch.switch_at,
                }
                for doc_id, st in sorted(pub_manifest.documents.items())
                if st.pending_switch is not None and not st.quarantined
            ]
            if args.dry_run:
                return 0, {
                    "command": "reconcile",
                    "dry_run": True,
                    "collection": collection_name,
                    "pending_operations": pending_ops,
                }
            reconciled = await publisher.reconcile_unfinished_publishes(
                collection_name=collection_name
            )
            any_quarantined = any(item.outcome == "quarantined" for item in reconciled)
            return (1 if any_quarantined else 0), {
                "command": "reconcile",
                "dry_run": False,
                "collection": collection_name,
                "reconciled": [
                    {
                        "document_id": item.document_id,
                        "operation_id": item.operation_id,
                        "new_version": item.new_version,
                        "old_version": item.old_version,
                        "outcome": item.outcome,
                        "reason": item.reason,
                    }
                    for item in reconciled
                ],
            }

        return 2, {"error": f"Unknown command: {args.command}"}
    finally:
        await client.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    configure_logging(log_level=args.log_level, stream=sys.stderr)
    try:
        exit_code, payload = asyncio.run(_run_command(args))
    except Exception as exc:
        safe_error = mask_text(str(exc))
        logger.error("knowledge_publish_cli_failed", command=args.command, error=safe_error)
        print(json.dumps({"command": args.command, "error": safe_error}, ensure_ascii=False))
        return 1

    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
