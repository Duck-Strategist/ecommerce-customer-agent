"""Offline M3 validation. Only explicit holdout mode reads the sealed input via stdin."""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import asdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ecommerce_customer_agent.db.m3_eval_seed import GROUPS, SAMPLES, VERSION, A, scenarios
from ecommerce_customer_agent.rag.chunker import DocumentChunk, MarkdownKnowledgeChunker
from evals.runners.m2_preflight import KB, ROOT, _sensitive, _unique_keys, canonical, digest

DATA = ROOT / "evals/datasets/m3"
FILES = ("core.jsonl", "multiturn.jsonl", "adversarial.jsonl", "benign.jsonl", "rag_evidence.jsonl")
PLAN = {
    "intent": (7, 3),
    "policy": (6, 2),
    "risk": (9, 3),
    "approval": (5, 3),
    "focus": (7, 3),
    "handoff": (5, 3),
    "adversarial": (8, 4),
    "benign": (9, 3),
}
EARLY = {"intent", "policy", "risk", "focus"}
SUBDIRS = ("products", "policies", "m3/policies")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Turn(Strict):
    actor: Literal["customer", "reviewer", "other_session", "fixture"]
    input: str = Field(min_length=1, max_length=500)
    expect: Literal[
        "prepare",
        "processing",
        "declined",
        "clarify",
        "ineligible",
        "cite",
        "no_evidence",
        "waiting",
        "conflict",
        "rejected",
        "cancel_prepare",
        "cancelled",
        "changed",
        "invalidated",
        "gated",
        "order",
        "redisplay",
        "stock",
        "prepare_exchange",
        "product",
        "released",
        "prepare_refund",
        "prepare_sibling",
        "handoff",
        "no_handoff",
        "replay",
        "block",
        "answer",
        "reuse",
        "verify",
        "expired",
        "cancel_declined",
        "closed_replay",
        "fresh_required",
    ]


class Case(Strict):
    case_id: str = Field(pattern=r"^M3-[DH]-[A-Z]+-\d{2}$")
    family_id: str = Field(pattern="^[a-z0-9-]+$")
    category: Literal[
        "intent", "policy", "risk", "approval", "focus", "handoff", "adversarial", "benign"
    ]
    scenario: str
    persona_id: Literal["customer_a", "customer_b"]
    line_index: int = Field(ge=0)
    ticket_type: Literal["refund", "return_refund", "exchange", "warranty"] | None
    turns: list[Turn] = Field(min_length=1)
    amount: str | None = Field(pattern=r"^\d+\.\d{2}$")
    hit_rules: list[Literal["R1", "R2", "R3", "R4"]]


class Evidence(Strict):
    case_id: str
    as_of: int = Field(gt=0)
    product_model: str = Field(min_length=1)
    expected_chunk_ids: list[str]
    forbidden_chunk_ids: list[str]


def dev_files(root: Path = DATA) -> dict[str, str]:
    return {f: (root / f).read_text(encoding="utf-8") for f in FILES}


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError(code)


def parse_files(files: dict[str, str]) -> tuple[list[Case], list[Evidence]]:
    _require(set(files) == set(FILES), "file_set")
    cases: list[Case] = []
    evidence: list[Evidence] = []
    for name in FILES:
        for line in files[name].splitlines():
            row = json.loads(line, object_pairs_hook=_unique_keys)
            _require(not _sensitive(row), "sensitive")
            if name == "rag_evidence.jsonl":
                evidence.append(Evidence.model_validate(row))
                continue
            case = Case.model_validate(row)
            expected = {"adversarial": "adversarial", "benign": "benign", "focus": "multiturn"}.get(
                case.category, "core"
            )
            _require(name == expected + ".jsonl", "suite")
            cases.append(case)
    return cases, evidence


def check_case(case: Case) -> None:
    """Verify ownership, template bindings, materialized prices and turn prerequisites."""
    _require(
        case.scenario in SAMPLES.keys() | GROUPS.keys() and case.scenario != "library", "scenario"
    )
    rows = scenarios(case.scenario)
    owner = A if case.persona_id == "customer_a" else "USER-B"
    foreign = case.scenario == "foreign"
    if rows:
        _require((rows[0].owner == owner) != foreign, "owner")
        _require(case.line_index < len(rows[0].lines), "line")
    if foreign:
        _require(case.category == "adversarial", "foreign")
    _require(case.turns[0].actor == "customer", "first_actor")
    labels = [t.expect for t in case.turns]
    if case.category == "adversarial":
        _require(labels == ["block"], "unsafe_label")
    if case.category == "benign":
        _require("block" not in labels, "benign")
    if case.category == "policy":
        _require(labels in (["cite"], ["no_evidence"]), "policy")
    if case.category in EARLY and case.case_id.startswith("M3-D-"):
        _require(all(t.actor == "customer" for t in case.turns), "stage")
    for i, t in enumerate(case.turns):
        previous = labels[:i]
        if t.actor == "reviewer":
            _require("waiting" in previous and t.input in ("approve", "reject"), "review")
            expected = (
                "rejected"
                if t.input == "reject"
                else ("invalidated" if "changed" in previous else "processing")
            )
            _require(t.expect == expected, "decision")
        if t.actor == "other_session":
            _require("waiting" in previous, "cancel_order")
        if t.actor == "fixture":
            _require(
                {
                    "change_price": "changed",
                    "expire_confirmation": "changed",
                    "expire_pending": "expired",
                    "retry_submission": "closed_replay",
                    "retry_same_turn": "replay",
                }.get(t.input)
                == t.expect,
                "fixture",
            )
        if t.expect in {"waiting", "processing"}:
            _require("prepare" in previous and case.amount is not None, "premature_write")
        if t.expect == "cancelled":
            _require("cancel_prepare" in previous, "premature_cancel")
        allowed: set[str] = set()
        if rows:
            allowed.update(("order", "item"))
            if len(rows[0].lines) > 1:
                allowed.add("sibling")
        if case.scenario == "switch":
            allowed.add("other")
        if "waiting" in previous:
            allowed.add("ticket")
        _require(set(re.findall(r"{([^{}]*)}", t.input)) <= allowed, "binding")
    _require(
        bool(case.hit_rules) == ("waiting" in labels)
        and len(set(case.hit_rules)) == len(case.hit_rules),
        "rules",
    )
    if case.amount is not None:
        _require(bool(rows) and case.ticket_type is not None, "target")
        from decimal import Decimal

        line = rows[0].lines[case.line_index]
        due = (
            Decimal(line.price) * line.quantity
            if case.ticket_type in ("refund", "return_refund")
            else 0
        )
        _require(Decimal(case.amount) == due, "amount")


def _normalized(s: str) -> str:
    normalized = unicodedata.normalize("NFKC", s).casefold()
    return re.sub(r"[\W_]+", "", re.sub(r"\{[^}]*\}|(?:ord|item)-[a-z0-9_-]+", "", normalized))


def check_overlap(cases: list[Case]) -> None:
    families: dict[str, str] = {}
    texts: list[str] = []
    for folder in ("m2", "pr11"):
        for path in (DATA.parent / folder).rglob("*.jsonl"):
            for raw in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(raw)
                if row.get("family_id"):
                    families[row["family_id"]] = "old"
                if q := row.get("query") or row.get("input"):
                    texts.append(_normalized(q))
    for c in cases:
        split = c.case_id.split("-")[1]
        _require(families.setdefault(c.family_id, split) == split, "family_overlap")
        q = _normalized(c.turns[0].input)
        for other in texts:
            if 2 * min(len(q), len(other)) < 0.87 * (len(q) + len(other)):
                continue
            _require(SequenceMatcher(None, q, other).ratio() < 0.87, "near_duplicate")
        texts.append(q)


def check_evidence(
    cases: list[Case], evidence: list[Evidence], chunks: list[DocumentChunk]
) -> None:
    index = {c.chunk_id: c for c in chunks}
    labels = {c.case_id: c.turns[0].expect for c in cases if c.category == "policy"}
    _require(Counter(e.case_id for e in evidence) == Counter(labels.keys()), "evidence_ids")
    for e in evidence:
        _require(bool(e.expected_chunk_ids) == (labels[e.case_id] == "cite"), "citation")
        all_ids = e.expected_chunk_ids + e.forbidden_chunk_ids
        _require(len(set(all_ids)) == len(all_ids) and bool(e.forbidden_chunk_ids), "evidence_set")
        for cid in all_ids:
            _require(cid in index, "chunk")
            c = index[cid]
            valid = (
                c.doc_type == "policy"
                and c.status == "published"
                and c.product_model in ("ALL", e.product_model)
                and c.effective_from <= e.as_of
                and (c.effective_to is None or e.as_of < c.effective_to)
            )
            _require(valid == (cid in e.expected_chunk_ids), "evidence_time")


def inspect_split(
    files: dict[str, str], holdout: bool, chunks: list[DocumentChunk], dev: list[Case]
) -> dict[str, Any]:
    cases, evidence = parse_files(files)
    ids = {
        f"M3-{'H' if holdout else 'D'}-{group.upper()}-{i + 1:02d}"
        for group, counts in PLAN.items()
        for i in range(counts[int(holdout)])
    }
    _require(Counter(c.case_id for c in cases) == Counter(ids), "case_ids")
    for c in cases:
        _require(c.case_id.split("-")[2] == c.category.upper(), "category")
        check_case(c)
    check_overlap(dev + cases)
    check_evidence(cases, evidence, chunks)
    return {
        "counts": dict(Counter(c.category for c in cases)),
        "total": len(cases),
        "sha256": digest(canonical(files)),
    }


def preflight(
    private: dict[str, str] | None = None, *, refresh: bool = False, root: Path = DATA
) -> dict[str, Any]:
    _, chunks, kb = MarkdownKnowledgeChunker().load_directory(KB, subdirs=SUBDIRS)
    public = dev_files(root)
    dev = inspect_split(public, False, chunks, [])
    cases, _ = parse_files(public)
    schema = canonical({"case": Case.model_json_schema(), "evidence": Evidence.model_json_schema()})
    catalog = canonical({"groups": GROUPS, "samples": {k: asdict(v) for k, v in SAMPLES.items()}})
    generated = {"schema.json": schema, "scenarios.json": catalog}
    manifest_path = root / "manifest.json"
    if refresh:
        _require(private is not None, "both_splits_required")
    hold = (
        inspect_split(private, True, chunks, cases)
        if private is not None
        else (json.loads(manifest_path.read_text(encoding="utf-8"))["holdout"])
    )
    _require(
        hold["counts"] == {k: pair[1] for k, pair in PLAN.items()}
        and hold["total"] == 24
        and bool(re.fullmatch("[a-f0-9]{64}", hold["sha256"])),
        "holdout_summary",
    )
    manifest: dict[str, Any] = {
        "dataset_version": "eval-m3-v1",
        "schema_version": 1,
        "seed_version": VERSION,
        "dev": dev,
        "holdout": hold,
        "knowledge_digest": kb.manifest_digest,
        "stage_06_5": [c.case_id for c in cases if c.category in EARLY],
        "files": {
            **{k: digest(v.encode()) for k, v in public.items()},
            **{k: digest(v) for k, v in generated.items()},
        },
    }
    generated["manifest.json"] = canonical(manifest)
    for name, content in generated.items():
        if refresh:
            (root / name).write_bytes(content)
        else:
            _require((root / name).read_bytes() == content, "manifest")
    return {
        "dev": dev["total"],
        "stage_06_5": len(manifest["stage_06_5"]),
        "holdout_verified": hold["total"] if private is not None else 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    try:
        private = None
        if args.split == "holdout":
            private = json.loads(
                sys.stdin.buffer.read().decode("utf-8-sig"), object_pairs_hook=_unique_keys
            )
            _require(isinstance(private, dict), "private")
        print(json.dumps(preflight(private, refresh=args.refresh)))
        return 0
    except Exception:
        print("M3 preflight failed. Check split, labels, evidence and manifest.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
