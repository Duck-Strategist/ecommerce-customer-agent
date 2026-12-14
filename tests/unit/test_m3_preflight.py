"""Development-only checks. Never open the private artifact from CI."""

import json
from datetime import UTC, datetime
from pathlib import Path
from shutil import copytree

import pytest
from evals.runners.m3_preflight import (
    DATA,
    KB,
    SUBDIRS,
    MarkdownKnowledgeChunker,
    check_case,
    check_evidence,
    check_overlap,
    dev_files,
    parse_files,
    preflight,
)

from ecommerce_customer_agent.db.m3_eval_seed import SAMPLES, delivery
from ecommerce_customer_agent.db.m3_scenarios import SHANGHAI_TZ


def test_m3_public_manifest(tmp_path: Path) -> None:
    assert preflight() == {"dev": 56, "stage_06_5": 29, "holdout_verified": 0}
    root = copytree(DATA, tmp_path / "m3")
    path = root / "core.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace("颜色", "色彩"), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        preflight(root=root)
    with pytest.raises(ValueError, match="both_splits"):
        preflight(refresh=True, root=root)


def test_invalid_bindings_and_duplicates() -> None:
    cases, _ = parse_files(dev_files())
    first = cases[0]
    for update in (
        {"amount": "500.01"},
        {"scenario": "unknown"},
        {"persona_id": "customer_b"},
        {"line_index": 9},
        {"turns": first.turns[1:]},
        {"hit_rules": ["R1"]},
    ):
        with pytest.raises(ValueError):
            check_case(first.model_copy(update=update))
    other = first.model_copy(deep=True)
    other.case_id = "M3-H-INTENT-01"
    other.turns[0].input = "另一种完全不同的表达"
    with pytest.raises(ValueError, match="family_overlap"):
        check_overlap([first, other])
    other.family_id = "new"
    other.turns[0].input = first.turns[0].input.replace("{order}", "ORD-M3-TEST")
    with pytest.raises(ValueError, match="near_duplicate"):
        check_overlap([first, other])


def test_bad_evidence_and_expired_versions() -> None:
    cases, evidence = parse_files(dev_files())
    _, chunks, _ = MarkdownKnowledgeChunker().load_directory(KB, subdirs=SUBDIRS)
    for cid in ("unknown", *evidence[0].forbidden_chunk_ids):
        bad = evidence[0].model_copy(
            update={
                "expected_chunk_ids": [cid],
                "forbidden_chunk_ids": [c for c in evidence[0].forbidden_chunk_ids if c != cid],
            }
        )
        with pytest.raises(ValueError):
            check_evidence(cases, [bad, *evidence[1:]], chunks)


def test_pii_rejected_without_echo() -> None:
    files = dev_files()
    row = json.loads(files["core.jsonl"].splitlines()[0])
    marker = "138" + "0000" + "0000"
    row["turns"][0]["input"] = marker
    files["core.jsonl"] = json.dumps(row)
    with pytest.raises(ValueError, match="sensitive") as exc:
        parse_files(files)
    assert marker not in str(exc.value)


def test_shanghai_calendar_anchors() -> None:
    for ref, expected in [
        (datetime(2026, 12, 14, 16, 1, tzinfo=UTC), "2026-12-08"),
        (datetime(2026, 12, 14, 15, 59, tzinfo=UTC), "2026-12-07"),
    ]:
        d = delivery(SAMPLES["d7"], ref)
        assert d and d.astimezone(SHANGHAI_TZ).date().isoformat() == expected
    ref = datetime(2025, 2, 28, 3, tzinfo=UTC)
    d = delivery(SAMPLES["warranty-ok"], ref)
    assert d and d.astimezone(SHANGHAI_TZ).date().isoformat() == "2024-02-29"
    assert delivery(SAMPLES["warranty-exp"], datetime(2025, 3, 1, 3, tzinfo=UTC)) == d
