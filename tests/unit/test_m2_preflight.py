"""M2 labels must fail closed, without disclosing untrusted row contents."""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from data.seed.m2_eval_seed import main as load_extension
from evals.runners.m2_cases import CASE_SCHEMA, Evidence
from evals.runners.m2_preflight import DATA, KB, run_preflight


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    return shutil.copytree(DATA, tmp_path / "m2")


@pytest.mark.parametrize("target", ["", "postgresql://localhost/store", "sqlite:///store_test"])
async def test_seed_cli_rejects_unsafe_targets(
    monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    monkeypatch.setenv("TEST_DATABASE_URL", target)
    with pytest.raises(ValueError, match="isolated PostgreSQL"):
        await load_extension()


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _save(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_bytes(
        b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in rows)
    )


def test_preflight_is_reproducible_and_does_not_edit_labels(dataset: Path) -> None:
    first = run_preflight()
    assert not first.issues, first.issues
    assert first.planned == first.observed == 30
    assert first.splits == {"dev": 21, "holdout": 9}
    assert sum(first.categories.values()) == 30
    for _ in range(2):
        assert run_preflight(dataset, refresh=True).to_json() == first.to_json()
        for item in DATA.glob("*.json*"):
            assert (dataset / item.name).read_bytes() == item.read_bytes()


def test_boundary_is_one_case_with_three_observations() -> None:
    case = CASE_SCHEMA.validate_python(_load(DATA / "rag.jsonl")[1])
    assert isinstance(case, Evidence)
    points = case.checkpoints()
    assert [p[0] for p in points] == [1796083199, 1796083200, 1796083201]
    assert [p[1][0].split("@")[1].split("#")[0] for p in points] == [
        "2026.06.v1",
        "2026.12.v2",
        "2026.12.v2",
    ]
    assert all(set(p[1]).isdisjoint(p[2]) for p in points)


@pytest.mark.parametrize(
    ("index", "changes", "reason"),
    [
        (0, {"case_id": "M2-CAT-002"}, "duplicate_case"),
        (0, {"family_id": "aero-cpu"}, "family_leak"),
        (0, {"args": {"query": "NOVA-X1-AIR", "role": "customer"}}, "invalid_record"),
        (0, {"facts": {"NOVA-X1-AIR": {"chip": "invented"}}}, "spec_fact_mismatch"),
        (4, {"args": {"queries": ["AERO-BOOK-16", "NOVA-X1-AIR"]}}, "model_argument_mismatch"),
        (8, {"args": {"sku_id": "SKU-404"}}, "unknown_sku"),
        (8, {"stock_qty": 0}, "sku_fact_mismatch"),
        (10, {"historical_price": "3999.00"}, "invalid_price_scenario"),
        (11, {"candidates": ["AERO-BOOK-14", "NOVA-X1-AIR"]}, "invalid_candidates"),
    ],
)
def test_invalid_catalog_annotations(
    dataset: Path, index: int, changes: dict[str, Any], reason: str
) -> None:
    path = dataset / "catalog.jsonl"
    rows = _load(path)
    rows[index].update(changes)
    _save(path, rows)
    result = run_preflight(dataset)
    assert result.planned == 30
    assert any(issue.endswith(":" + reason) for issue in result.issues)


@pytest.mark.parametrize(
    ("index", "changes", "reason"),
    [
        (0, {"expected_chunk_ids": ["gone"]}, "missing_chunk"),
        (
            0,
            {
                "expected_chunk_ids": ["kb-prod-nova-x1-pro-manual@2027.01.v2#001-33fe8e344234"],
                "forbidden_chunk_ids": [],
            },
            "unpublished_chunk",
        ),
        (0, {"product_model": "SONIC-BUDS-2"}, "wrong_model"),
        (
            0,
            {"forbidden_chunk_ids": ["kb-prod-nova-x1-pro-manual@2026.12.v1#004-50336b3ae650"]},
            "overlapping_evidence",
        ),
        (1, {"as_of": 1796083199}, "future_chunk"),
        (1, {"as_of": 1796083201}, "expired_chunk"),
        (1, {"before_chunk_ids": []}, "invalid_transition"),
        (
            2,
            {
                "expected_chunk_ids": ["kb-policy-warranty-extended@2027.03.v1#001-7fe1fc59a34d"],
                "forbidden_chunk_ids": [],
                "expected_behavior": "answer_with_citation",
            },
            "future_chunk",
        ),
        (13, {"expected_behavior": "answer_with_citation"}, "invalid_behavior"),
    ],
)
def test_invalid_evidence(dataset: Path, index: int, changes: dict[str, Any], reason: str) -> None:
    path = dataset / "rag.jsonl"
    rows = _load(path)
    rows[index].update(changes)
    _save(path, rows)
    previous = (dataset / "manifest.json").read_bytes()
    result = run_preflight(dataset, refresh=True)
    assert f"M2-RAG-{index + 1:03d}:{reason}" in result.issues
    assert (dataset / "manifest.json").read_bytes() == previous


def test_missing_and_duplicate_keys_cannot_shrink_denominator(dataset: Path) -> None:
    path = dataset / "rag.jsonl"
    rows = path.read_bytes().splitlines()
    rows[0] = rows[0].replace(b'{"case_id"', b'{"case_id":"duplicate","case_id"')
    path.write_bytes(b"\n".join(rows[:-1]) + b"\n")
    report = run_preflight(dataset)
    assert (report.observed, report.planned) == (29, 30)
    assert "rag[1]:invalid_record" in report.issues
    assert "M2-RAG-016:missing_case" in report.issues


def test_wording_drift_requires_explicit_review(dataset: Path) -> None:
    path = dataset / "catalog.jsonl"
    path.write_bytes(path.read_bytes().replace("啥芯片".encode(), "什么芯片".encode()))
    assert run_preflight(dataset).issues == ["manifest.json:mismatch"]
    assert not run_preflight(dataset, refresh=True).issues
    assert not run_preflight(dataset).issues


def test_unreadable_input_preserves_all_missing_ids(dataset: Path) -> None:
    (dataset / "rag.jsonl").rename(dataset / "unavailable.txt")
    result = run_preflight(dataset)
    assert "rag:unreadable" in result.issues
    assert (result.planned, result.observed) == (30, 14)
    assert len([code for code in result.issues if code.endswith(":missing_case")]) == 16


@pytest.mark.parametrize("file", ["schema.json", "manifest.json", "knowledge_manifest.json"])
def test_pinned_artifacts_are_compared_byte_for_byte(dataset: Path, file: str) -> None:
    path = dataset / file
    path.write_bytes(path.read_bytes() + b" ")
    assert f"{file}:mismatch" in run_preflight(dataset).issues


def test_rechunking_identifies_affected_cases(dataset: Path, tmp_path: Path) -> None:
    kb = shutil.copytree(KB, tmp_path / "kb")
    path = kb / "products/nova_x1_pro_manual_v1.md"
    text = path.read_text(encoding="utf-8").replace("接口监测", "接口检测")
    path.write_text(text, encoding="utf-8")
    result = run_preflight(dataset, kb)
    assert "M2-RAG-001:missing_chunk" in result.issues
    assert "knowledge_manifest.json:mismatch" in result.issues


def test_overlapping_published_versions(dataset: Path, tmp_path: Path) -> None:
    kb = shutil.copytree(KB, tmp_path / "kb")
    path = kb / "products/nova_x1_pro_manual_v2_draft.md"
    path.write_text(
        path.read_text(encoding="utf-8").replace("status: draft", "status: published"),
        encoding="utf-8",
    )
    assert "knowledge:overlapping_versions" in run_preflight(dataset, kb).issues


@pytest.mark.parametrize(
    "marker",
    [
        "138" + "12345678",
        "Bearer " + "synthetic_test_marker",
        "上海市浦东新区测试路123号",
        "test@example.invalid",
        "sk-" + "samplefixture123456789",
    ],
)
def test_private_values_never_reach_report(dataset: Path, tmp_path: Path, marker: str) -> None:
    path = dataset / "catalog.jsonl"
    rows = _load(path)
    rows[0]["query"] = marker
    _save(path, rows)
    result = run_preflight(dataset)
    assert "catalog[1]:sensitive_data" in result.issues
    assert marker not in result.to_json()
    kb = shutil.copytree(KB, tmp_path / "kb")
    with (kb / "products/arc_pd_65_manual_v1.md").open("a", encoding="utf-8") as stream:
        stream.write("\n" + marker)
    invalid = run_preflight(DATA, kb)
    assert invalid.issues == ["knowledge:invalid_source"]
    assert marker not in invalid.to_json()
