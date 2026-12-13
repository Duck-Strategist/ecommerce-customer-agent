"""Offline M2 annotation checks. No model, database, or vector service is contacted."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ecommerce_customer_agent.observability.masking import mask_text
from ecommerce_customer_agent.rag.chunker import KnowledgeManifest, MarkdownKnowledgeChunker
from evals.runners.m2_cases import (
    CASE_SCHEMA,
    PRODUCTS,
    SKUS,
    Case,
    Evidence,
    catalog_error,
    evidence_error,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "evals/datasets/m2"
KB = ROOT / "data/knowledge_base"
DISTRIBUTION = {
    "catalog": {"spec": 4, "compare": 4, "stock": 3, "clarify": 3},
    "rag": {"manual": 6, "version": 4, "wrong_model": 3, "no_evidence": 3},
}
REQUIRED = {
    name: [f"M2-{name[:3].upper()}-{i:03d}" for i in range(1, sum(counts.values()) + 1)]
    for name, counts in DISTRIBUTION.items()
}
PLANNED = sum(map(len, REQUIRED.values()))


def canonical(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, default=str) + "\n"
    ).encode()


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _unique_keys(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate keys")
    return obj


def _sensitive(value: object) -> bool:
    if isinstance(value, dict):
        return any(_sensitive(k) or _sensitive(v) for k, v in value.items())
    if isinstance(value, list):
        return any(_sensitive(v) for v in value)
    if not isinstance(value, str):
        return False
    # Chunk identifiers use @version#ordinal. Only match an email ending at a domain.
    return mask_text(value) != value or bool(re.search(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b", value))


@dataclass
class Report:
    """Only fixed issue codes, trusted IDs and counts may reach the report."""

    planned: int = PLANNED
    observed: int = 0
    splits: Counter[str] = field(default_factory=Counter)
    categories: Counter[str] = field(default_factory=Counter)
    issues: list[str] = field(default_factory=list)
    knowledge_digest: str = ""

    def to_json(self) -> str:
        return json.dumps(
            {
                "status": "failed" if self.issues else "passed",
                "planned": self.planned,
                "observed": self.observed,
                "splits": self.splits,
                "categories": self.categories,
                "issues": self.issues,
                "knowledge_digest": self.knowledge_digest,
            },
            sort_keys=True,
        )


def _read_cases(raw: bytes, name: str, report: Report) -> list[Case]:
    cases: list[Case] = []
    seen: set[str] = set()
    if not raw.endswith(b"\n") or b"\r" in raw:
        report.issues.append(f"{name}:invalid_line_endings")
    for line_no, line in enumerate(raw.splitlines(), 1):
        report.observed += 1
        label = f"{name}[{line_no}]"
        try:
            obj = json.loads(line.decode("utf-8"), object_pairs_hook=_unique_keys)
            if _sensitive(obj):
                report.issues.append(f"{label}:sensitive_data")
                continue
            case = CASE_SCHEMA.validate_python(obj, strict=True)
        except (ValueError, RecursionError):
            report.issues.append(f"{label}:invalid_record")
            continue
        if case.case_id not in REQUIRED[name] or case.category not in DISTRIBUTION[name]:
            report.issues.append(f"{label}:unexpected_case")
            continue
        if case.case_id in seen:
            report.issues.append(f"{case.case_id}:duplicate_case")
        seen.add(case.case_id)
        cases.append(case)
        report.splits[case.split] += 1
        report.categories[case.category] += 1
    for missing in sorted(set(REQUIRED[name]) - seen):
        report.issues.append(f"{missing}:missing_case")
    if Counter(c.category for c in cases) != DISTRIBUTION[name]:
        report.issues.append(f"{name}:category_counts")
    if {c.split for c in cases} != {"dev", "holdout"}:
        report.issues.append(f"{name}:missing_split")
    return cases


def _check_cases(cases: list[Case], kb: KnowledgeManifest, report: Report) -> None:
    chunks = {chunk.chunk_id: chunk for chunk in kb.chunks}
    families: dict[str, str] = {}
    questions: set[str] = set()
    transitions = 0
    for case in cases:
        if families.setdefault(case.family_id, case.split) != case.split:
            report.issues.append(f"{case.case_id}:family_leak")
        question = "".join(unicodedata.normalize("NFKC", case.query).casefold().split())
        if question in questions:
            report.issues.append(f"{case.case_id}:duplicate_query")
        questions.add(question)
        if isinstance(case, Evidence):
            transitions += int(case.before_chunk_ids is not None)
            error = evidence_error(case, chunks)
        else:
            error = catalog_error(case)
        if error:
            report.issues.append(f"{case.case_id}:{error}")
    if not transitions:
        report.issues.append("rag:missing_transition")


def _check_knowledge(kb: KnowledgeManifest, report: Report) -> None:
    ends: dict[str, int | None] = {}
    for doc in sorted(kb.documents, key=lambda d: d.effective_from):
        if doc.product_model != "ALL" and doc.product_model not in PRODUCTS:
            report.issues.append("knowledge:unknown_model")
        if doc.status == "published":
            previous = ends.get(doc.document_id, 0)
            if previous is None or previous > doc.effective_from:
                report.issues.append("knowledge:overlapping_versions")
            ends[doc.document_id] = doc.effective_to


def run_preflight(data: Path = DATA, knowledge: Path = KB, *, refresh: bool = False) -> Report:
    """Recompute pinned artifacts in memory. Refresh writes only validated metadata."""
    report = Report()
    try:
        _, _, kb = MarkdownKnowledgeChunker().load_directory(knowledge)
    except (ValueError, OSError, RecursionError):
        report.issues.append("knowledge:invalid_source")
        return report
    report.knowledge_digest = kb.manifest_digest
    _check_knowledge(kb, report)
    generated = {
        "schema.json": canonical(CASE_SCHEMA.json_schema()),
        "knowledge_manifest.json": (kb.to_canonical_json() + "\n").encode(),
    }
    hashes = {file: digest(content) for file, content in generated.items()}
    cases: list[Case] = []
    for name in DISTRIBUTION:
        file = f"{name}.jsonl"
        try:
            raw = (data / file).read_bytes()
        except OSError:
            report.issues.append(f"{name}:unreadable")
            raw = b""
        hashes[file] = digest(raw)
        cases.extend(_read_cases(raw, name, report))
    _check_cases(cases, kb, report)
    seed = {
        "products": [asdict(p) for p in PRODUCTS.values()],
        "skus": [asdict(s) for s in SKUS.values()],
    }
    if _sensitive(seed):
        report.issues.append("catalog:sensitive_data")
    generated["manifest.json"] = canonical(
        {
            "milestone": "M2",
            "schema_version": 1,
            "dataset_version": "eval-m2-v1",
            "seed_version": "seed-m2-v1",
            "catalog_digest": digest(canonical(seed)),
            "sparse_encoder_version": kb.sparse_encoder_version,
            "knowledge_digest": kb.manifest_digest,
            "case_count": PLANNED,
            "category_counts": DISTRIBUTION,
            "required_case_ids": REQUIRED,
            "split_counts": dict(report.splits),
            "sha256": hashes,
        }
    )
    if refresh and report.issues:
        return report
    for file, content in generated.items():
        try:
            path = data / file
            if refresh:
                path.write_bytes(content)
            elif path.read_bytes() != content:
                report.issues.append(f"{file}:mismatch")
        except OSError:
            report.issues.append(f"{file}:io_error")
            if refresh:
                break
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Rebuild schema and manifests after reviewing labels. Never edit JSONL.",
    )
    args = parser.parse_args()
    report = run_preflight(refresh=args.refresh)
    print(report.to_json())
    return int(bool(report.issues))


if __name__ == "__main__":
    raise SystemExit(main())
