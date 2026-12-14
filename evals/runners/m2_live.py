"""Opt-in PR-06.5 audit against an isolated local PG/Qdrant and real DashScope models."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from langchain_core.messages import HumanMessage
from openai import DefaultAsyncHttpxClient
from pydantic import SecretStr
from qdrant_client import models
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.m2_catalog_seed import (
    M2_PRICE_CHANGE_SCENARIO,
    apply_catalog_price_change,
    seed_m2_catalog_samples,
)
from ecommerce_customer_agent.db.m2_eval_seed import seed_m2_eval_samples
from ecommerce_customer_agent.db.repositories.orders import OrderRepository
from ecommerce_customer_agent.db.repositories.products import (
    CustomerContextRepository,
    ProductRepository,
)
from ecommerce_customer_agent.db.seed import seed_all_m1
from ecommerce_customer_agent.db.session import create_async_db_engine
from ecommerce_customer_agent.graph.llm import OpenAICompatibleLLMClient
from ecommerce_customer_agent.graph.order_agent import (
    AS_OF_CONFIG_KEY,
    PRINCIPAL_CONFIG_KEY,
    build_order_lookup_graph,
)
from ecommerce_customer_agent.observability.logging import configure_logging
from ecommerce_customer_agent.rag.chunker import KnowledgeManifest, MarkdownKnowledgeChunker
from ecommerce_customer_agent.rag.collection import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    QdrantCollectionManager,
    VectorSpaceBinding,
    create_qdrant_client,
)
from ecommerce_customer_agent.rag.filters import build_knowledge_filter
from ecommerce_customer_agent.rag.indexer import KnowledgeIndexer
from ecommerce_customer_agent.rag.providers import (
    DenseEmbeddingProvider,
    create_embedding_provider,
    create_rerank_provider,
)
from ecommerce_customer_agent.rag.publisher import KnowledgePublisher
from ecommerce_customer_agent.rag.retriever import HybridKnowledgeRetriever
from ecommerce_customer_agent.rag.sparse import get_default_sparse_encoder
from ecommerce_customer_agent.services.catalog_service import CatalogService
from ecommerce_customer_agent.services.context_snapshot import ContextSnapshotService
from ecommerce_customer_agent.services.order_service import OrderService
from evals.runners.m2_cases import CASE_SCHEMA, Case, Evidence, Stock, evidence_error
from evals.runners.m2_metrics import assess_agent, assess_retrieval, summarize
from evals.runners.m2_preflight import DATA, KB, _sensitive, digest, run_preflight

HOLDOUT_THRESHOLDS = (0.35, 0.80)


def calibration_cases(*, holdout: bool = False) -> tuple[str, list[Evidence]]:
    """Validate both splits, keeping the independent split opt-in."""
    root = DATA.parent / "pr11"
    raw = (root / "retrieval.jsonl").read_bytes().replace(b"\r\n", b"\n")
    sha = digest(raw)
    if sha != json.loads((root / "manifest.json").read_bytes())["retrieval_sha256"]:
        raise ValueError("Calibration manifest mismatch")
    kb = KnowledgeManifest.model_validate_json((DATA / "knowledge_manifest.json").read_bytes())
    chunks = {c.chunk_id: c for c in kb.chunks}
    old = [
        Evidence.model_validate_json(line)
        for line in (DATA / "rag.jsonl").read_bytes().splitlines()
    ]
    families = {c.family_id for c in old}
    queries = {c.query for c in old}
    cases = [Evidence.model_validate_json(line) for line in raw.splitlines()]
    if len(cases) != 28:
        raise ValueError("Incomplete PR-11 calibration set")
    for i, c in enumerate(cases):
        if (
            c.case_id != f"M2-RAG-{101 + i}"
            or c.split != ("dev" if i < 16 else "holdout")
            or c.family_id in families
            or c.query in queries
            or _sensitive(c.query)
            or evidence_error(c, chunks)
        ):
            raise ValueError("Invalid PR-11 annotation or split overlap")
        families.add(c.family_id)
        queries.add(c.query)
    return sha, [c for c in cases if c.split == ("holdout" if holdout else "dev")]


def holdout_cases() -> tuple[str, list[Case]]:
    """Preserve the original 9 and 12 additional questions for both paired arms."""
    sha, extra = calibration_cases(holdout=True)
    original = [
        CASE_SCHEMA.validate_json(line)
        for name in ("rag", "catalog")
        for line in (DATA / f"{name}.jsonl").read_bytes().splitlines()
    ]
    cases: list[Case] = [c for c in original if c.split == "holdout"] + list(extra)
    if (
        len({c.case_id for c in cases}) != 21
        or len(cases) != 21
        or sum(isinstance(c, Evidence) for c in cases) != 17
    ):
        raise ValueError("Invalid holdout inventory")
    return sha, cases


def dev_cases() -> list[Case]:
    cases = [
        CASE_SCHEMA.validate_json(line)
        for name in ("rag", "catalog")
        for line in (DATA / f"{name}.jsonl").read_bytes().splitlines()
    ]
    # Change the synthetic catalog price only after all baseline observations.
    return sorted(
        (c for c in cases if c.split == "dev"),
        key=lambda c: isinstance(c, Stock) and c.scenario == "price_change",
    )


def audit_settings() -> Settings:
    raw = os.environ.get("TEST_DATABASE_URL", "")
    url = urlsplit(raw)
    if (
        url.hostname not in {"127.0.0.1", "localhost"}
        or not re.fullmatch(r"/m2audit_[a-z0-9_]+_test", url.path)
        or url.query
        or url.fragment
    ):
        raise ValueError("Use a dedicated empty local m2audit_*_test database")
    settings = Settings(database_url=SecretStr(raw))
    if settings.app_env == "prod" or urlsplit(settings.qdrant_url).hostname not in {
        "127.0.0.1",
        "localhost",
    }:
        raise ValueError("Local evaluation only")
    key = settings.llm_api_key.get_secret_value()
    if not key or key.startswith("replace_with"):
        raise ValueError("Missing DashScope credential")
    return settings


class Usage:
    """Aggregate usage only. Never export request text, headers or provider error bodies."""

    def __init__(self) -> None:
        self.phase = "index"
        self.totals: dict[str, Counter[str]] = {}

    async def capture(self, response: Any) -> None:
        path = response.request.url.path.rsplit("/", 1)[-1]
        counts = self.totals.setdefault(f"{self.phase}/{path}", Counter())
        counts["requests"] += 1
        counts[f"http_{response.status_code}"] += 1
        if not response.is_success:
            return
        await response.aread()
        try:
            usage = response.json().get("usage") or {}
            counts["total"] += usage.get("total_tokens", 0)
            counts["input"] += usage.get("prompt_tokens", usage.get("total_tokens", 0))
            counts["output"] += usage.get("completion_tokens", 0)
            counts["cached"] += (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            if "total_tokens" not in usage:
                counts["unknown_usage"] += 1
        except (ValueError, AttributeError, TypeError):
            counts["unknown_usage"] += 1


async def build_index(
    manager: QdrantCollectionManager, provider: DenseEmbeddingProvider
) -> dict[str, Any]:
    """Replay synthetic publication times in a brand new audit namespace only."""
    docs, chunks, manifest = MarkdownKnowledgeChunker().load_directory(KB)
    if not manager.collection_name.startswith("audit065__"):
        raise ValueError("Expected a fresh audit collection")
    await manager.create_collection()
    indexer = KnowledgeIndexer(collection_manager=manager, embedding_provider=provider)
    for doc in docs:
        await indexer.ingest_manifest_document(doc, manifest)
    publisher = KnowledgePublisher(
        collection_manager=manager, now_fn=lambda: 1700000000, min_verification_lead_seconds=0
    )
    published = 0
    for doc in sorted(docs, key=lambda d: d.metadata.effective_from):
        meta = doc.metadata
        if meta.status != "published":
            continue
        result = await publisher.schedule_publish(
            document_id=meta.document_id,
            new_version=meta.version,
            switch_at=meta.effective_from,
            new_effective_to=meta.effective_to,
            expected_chunks=[
                c
                for c in manifest.chunks
                if c.document_id == meta.document_id and c.version == meta.version
            ],
            min_lead_seconds=0,
        )
        if result.outcome != "published":
            raise RuntimeError("Publication verification failed")
        published += 1
    await manager.verify_before_read()
    return {
        "collection": manager.collection_name,
        "binding": manager.binding.canonical_dict,
        "documents": len(docs),
        "chunks": len(chunks),
        "published_versions": published,
    }


async def probe_channels(
    manager: QdrantCollectionManager,
    case: Evidence,
    at: int,
    dense: list[float],
) -> dict[str, list[str]]:
    """Replay both prefetches separately for diagnostics outside the timed product query."""
    await manager.verify_before_read()
    _, filters = build_knowledge_filter(as_of=at, target_model=case.product_model)
    sparse = get_default_sparse_encoder().encode_query(case.query)

    async def ids(name: str, vector: list[float] | models.SparseVector) -> list[str]:
        result = await manager.client.query_points(
            collection_name=manager.collection_name,
            query=vector,
            using=name,
            limit=15,
            query_filter=filters,
            with_payload=["chunk_id"],
            with_vectors=False,
        )
        return [str((p.payload or {})["chunk_id"]) for p in result.points]

    return {
        "dense": await ids(DENSE_VECTOR_NAME, dense),
        "sparse": await ids(
            SPARSE_VECTOR_NAME,
            models.SparseVector(indices=list(sparse.indices), values=list(sparse.values)),
        ),
    }


async def observe(
    settings: Settings,
    session: AsyncSession,
    llm: OpenAICompatibleLLMClient,
    retriever: HybridKnowledgeRetriever,
    embedding: DenseEmbeddingProvider,
    usage: Usage,
    report: dict[str, Any],
    extra: list[Evidence],
    agent_cases: list[Case],
) -> None:
    graph = build_order_lookup_graph(
        default_llm=llm,
        default_catalog_service=CatalogService(ProductRepository(session)),
        default_context_snapshot_service=ContextSnapshotService(CustomerContextRepository(session)),
        default_order_service=OrderService(
            OrderRepository(session), AddressCipher.from_settings(settings)
        ),
        default_knowledge_retriever=retriever,
    )
    principal = Principal(user_id="USER-A", role="customer", scope="chat presales")
    for case in [*extra, *agent_cases]:
        if isinstance(case, Stock) and case.scenario == "price_change":
            change = M2_PRICE_CHANGE_SCENARIO
            await apply_catalog_price_change(
                session, sku_id=change.sku_id, new_price=change.new_price
            )
        if isinstance(case, Evidence):
            usage.phase = "diagnostic"
            dense = (await embedding.embed_texts([case.query]))[0]
            usage.phase = "retrieval"
            for at, required, forbidden in case.checkpoints():
                start = time.monotonic()
                result = await retriever.retrieve(
                    case.query,
                    target_model=case.product_model,
                    as_of=at,
                )
                row = assess_retrieval(result, required, forbidden)
                row.update(
                    case_id=case.case_id, as_of=at, ms=round((time.monotonic() - start) * 1000)
                )
                row.update(await probe_channels(retriever.collection_manager, case, at, dense))
                report["retrieval"].append(row)
            if case in extra:
                continue

        # No label, tool name or target product enters the graph.
        usage.phase = "agent"
        config: dict[str, Any] = {PRINCIPAL_CONFIG_KEY: principal}
        if isinstance(case, Evidence):
            config[AS_OF_CONFIG_KEY] = case.as_of
        start = time.monotonic()
        state = await graph.ainvoke(
            {"messages": [HumanMessage(content=case.query)]}, config={"configurable": config}
        )
        agent = assess_agent(case, state)
        agent["ms"] = round((time.monotonic() - start) * 1000)
        report["agent"].append(agent)
        print(case.case_id, agent["outcome"], agent["passed"], flush=True)


async def run_live(*, calibration: bool = False, holdout: bool = False) -> dict[str, Any]:
    check = run_preflight()
    if check.issues:
        raise ValueError("Failed data preflight")
    if calibration and holdout:
        raise ValueError("Development and holdout must be run separately")
    sha, extra = calibration_cases() if calibration else ("", [])
    if holdout:
        sha, cases = holdout_cases()
    else:
        cases = dev_cases()
    settings = audit_settings()
    engine = create_async_db_engine(settings)
    qdrant = create_qdrant_client(settings)
    usage = Usage()
    report: dict[str, Any] = {
        "started_utc": datetime.now(UTC).isoformat(),
        "knowledge_digest": check.knowledge_digest,
        "split": "holdout" if holdout else "dev",
        "llm": settings.llm_main_model,
        "thinking": False,
        "rerank": settings.rerank_model,
        "usage": usage.totals,
        **({"calibration_sha256": sha} if sha else {}),
    }
    try:
        async with AsyncSession(engine, expire_on_commit=False) as seed:
            name = await seed.scalar(text("SELECT current_database()"))
            if (
                not isinstance(name, str)
                or not re.fullmatch("m2audit_[a-z0-9_]+_test", name)
                or await seed.scalar(
                    text("SELECT EXISTS(SELECT FROM users) OR EXISTS(SELECT FROM products)")
                )
            ):
                raise ValueError("Expected an empty, migrated audit database")
            await seed_all_m1(seed, AddressCipher.from_settings(settings))
            await seed_m2_catalog_samples(seed)
            await seed_m2_eval_samples(seed)
            await seed.commit()
        binding = VectorSpaceBinding.from_settings(settings)
        manager = QdrantCollectionManager(
            qdrant,
            binding,
            collection_name=binding.build_collection_name(
                "audit065", test_namespace=uuid.uuid4().hex[:12]
            ),
        )
        async with httpx.AsyncClient(event_hooks={"response": [usage.capture]}) as client:
            embedding = create_embedding_provider(settings, http_client=client)
            rerank = create_rerank_provider(settings, http_client=client)
            print("Building", manager.collection_name, flush=True)
            report["index"] = await build_index(manager, embedding)
            llm = OpenAICompatibleLLMClient(
                settings,
                http_client=DefaultAsyncHttpxClient(
                    follow_redirects=False,
                    event_hooks={"response": [usage.capture]},
                ),
            )
            try:
                # Each SQL statement commits before external model IO.
                async with AsyncSession(
                    engine.execution_options(isolation_level="AUTOCOMMIT"), expire_on_commit=False
                ) as session:
                    arms = []
                    thresholds = (
                        HOLDOUT_THRESHOLDS if holdout else (settings.rag_rerank_score_threshold,)
                    )
                    for threshold in thresholds:
                        retriever = HybridKnowledgeRetriever(
                            collection_manager=manager,
                            embedding_provider=embedding,
                            rerank_provider=rerank,
                            rerank_score_threshold=threshold,
                        )
                        arm: dict[str, Any] = {"threshold": threshold, "retrieval": [], "agent": []}
                        await observe(
                            settings, session, llm, retriever, embedding, usage, arm, extra, cases
                        )
                        arm["summary"] = summarize(arm["retrieval"], arm["agent"])
                        arms.append(arm)
            finally:
                await llm.aclose()
        if holdout:
            report["arms"] = arms
        else:
            report.update(arms[0])
        return report
    finally:
        await engine.dispose()
        await qdrant.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", required=True, help="Authorize paid model calls"
    )
    parser.add_argument("--output", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--holdout", action="store_true", help="PR-11E paired evaluation at frozen thresholds"
    )
    modes.add_argument(
        "--calibration", action="store_true", help="Include PR-11 development retrieval probes"
    )
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Choose a new output path in an existing directory")
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    configure_logging("ERROR")
    logging.disable(logging.WARNING)
    try:
        report = asyncio.run(run_live(calibration=args.calibration, holdout=args.holdout))
    except Exception as exc:
        # No SDK repr, HTTP headers, prompts or database URLs in failure logs.
        import traceback

        frame = traceback.extract_tb(exc.__traceback__)[-1]
        print(
            "Audit incomplete",
            type(exc).__name__,
            Path(frame.filename).name,
            frame.lineno,
            getattr(exc, "status_code", None),
        )
        return 2
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    summary = [arm["summary"] for arm in report["arms"]] if args.holdout else report["summary"]
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
