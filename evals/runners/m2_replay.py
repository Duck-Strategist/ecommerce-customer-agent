"""Recheck a PR-06.5 dev report and replay thresholds without network or model calls."""

import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean
from typing import Any

from ecommerce_customer_agent.config import CHAT_MODEL, EMBEDDING_MODEL, RERANK_MODEL
from ecommerce_customer_agent.rag.chunker import KnowledgeManifest
from evals.runners.m2_cases import Evidence
from evals.runners.m2_live import calibration_cases, dev_cases
from evals.runners.m2_metrics import summarize
from evals.runners.m2_preflight import DATA, run_preflight


def replay(report: dict[str, Any]) -> dict[str, Any]:
    check = run_preflight()
    binding = report["index"]["binding"]
    if (
        check.issues
        or report["knowledge_digest"] != check.knowledge_digest
        or report["split"] != "dev"
        or report["llm"] != CHAT_MODEL
        or report["rerank"] != RERANK_MODEL
        or binding["embedding_model"] != EMBEDDING_MODEL
        or binding["embedding_provider"] != "dashscope"
        or binding["vector_dim"] != 1024
    ):
        raise ValueError("Audit does not match the frozen development dataset")
    dev = dev_cases()
    extra: list[Evidence] = []
    if "calibration_sha256" in report:
        sha, extra = calibration_cases()
        if sha != report["calibration_sha256"]:
            raise ValueError("Calibration digest mismatch")
    expected = {
        (case.case_id, at): (case, required, excluded)
        for case in [*extra, *dev]
        if isinstance(case, Evidence)
        for at, required, excluded in case.checkpoints()
    }
    rows = report["retrieval"]
    if Counter((r["case_id"], r["as_of"]) for r in rows) != Counter(expected.keys()):
        raise ValueError("Missing or duplicated retrieval checkpoint")
    if Counter(r["case_id"] for r in report["agent"]) != Counter(c.case_id for c in dev):
        raise ValueError("Missing or duplicated Agent case")
    manifest = KnowledgeManifest.model_validate_json(
        (DATA / "knowledge_manifest.json").read_bytes()
    )
    chunks = {c.chunk_id: c for c in manifest.chunks}
    observed = 0
    thresholds = sorted({report["threshold"], 0.35, 0.5, 0.7, 0.8, 0.9, 0.95})
    table: dict[float, list[float]] = {t: [] for t in thresholds}
    ranks: dict[float, list[float]] = {t: [] for t in thresholds}
    kept: Counter[float] = Counter()
    abstentions: Counter[float] = Counter()
    for r in rows:
        at = r["as_of"]
        case, required, excluded = expected[r["case_id"], at]
        if r["required"] != required or any(
            type(c[2]) is not int or type(c[3]) not in (int, float) or not isfinite(c[3])
            for c in r["candidates"]
        ):
            raise ValueError("Incorrect labels or missing real scores")
        ranked = sorted(r["candidates"], key=lambda c: c[2])
        ids = [c[0] for c in ranked]
        if (
            len(ids) > 10
            or len(ids) != len(set(ids))
            or [c[2] for c in ranked] != list(range(1, len(ids) + 1))
            or any(a[3] < b[3] for a, b in zip(ranked, ranked[1:], strict=False))
        ):
            raise ValueError("Duplicate candidate or incomplete ranking")
        for cid in set(ids + r["dense"] + r["sparse"]):
            chunk = chunks[cid]
            if (
                cid in excluded
                or chunk.status != "published"
                or chunk.product_model not in ("ALL", case.product_model)
                or chunk.effective_from > at
                or (chunk.effective_to is not None and at >= chunk.effective_to)
            ):
                raise ValueError("Ineligible evidence at a retrieval checkpoint")
            observed += 1
        hits = [i for i, cid in enumerate(r["returned"], 1) if cid in required]
        if (
            r["rrf_hits"] != len(set(ids) & set(required))
            or r["recall"] != (len(hits) / len(required) if required else None)
            or r["rr"] != (1 / hits[0] if hits else (0 if required else None))
        ):
            raise ValueError("Stored retrieval metrics do not match observed evidence")
        for t in thresholds:
            selected = [c[0] for c in ranked if c[3] >= t][:4]
            if t == report["threshold"] and selected != r["returned"]:
                raise ValueError("Top-4 cannot be reproduced")
            kept[t] += len(selected)
            if required:
                table[t].append(len(set(required) & set(selected)) / len(required))
                ranks[t].append(
                    next((1 / i for i, cid in enumerate(selected, 1) if cid in required), 0.0)
                )
            elif not selected:
                abstentions[t] += 1
    return {
        "eligible_pairs": observed,
        "summary": summarize(rows, report["agent"]),
        "scan": [
            {
                "threshold": t,
                "recall": mean(table[t]),
                "mrr": mean(ranks[t]),
                "abstentions": abstentions[t],
                "kept": kept[t],
            }
            for t in thresholds
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(json.loads(args.report.read_text(encoding="utf8"))), indent=2))
