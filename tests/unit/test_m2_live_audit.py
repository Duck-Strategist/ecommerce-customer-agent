"""Audit gates and evidence accounting, with no external model calls."""

import json
from typing import Any

import pytest
from evals.runners.m2_cases import Evidence
from evals.runners.m2_live import (
    HOLDOUT_THRESHOLDS,
    audit_settings,
    calibration_cases,
    dev_cases,
    holdout_cases,
)
from evals.runners.m2_metrics import argument_status, assess_agent, assess_retrieval, summarize
from evals.runners.m2_preflight import ROOT
from evals.runners.m2_replay import replay

from ecommerce_customer_agent.rag.retriever import (
    NO_EVIDENCE_MESSAGE,
    RetrievalResult,
    RetrievedEvidence,
)


def test_dev_only_and_boundary_counts() -> None:
    dev = dev_cases()
    assert len(dev) == 21 and {c.split for c in dev} == {"dev"}
    assert sum(len(c.checkpoints()) for c in dev if isinstance(c, Evidence)) == 13
    assert dev[-1].case_id == "M2-CAT-011"


def test_holdout_is_frozen_and_disjoint_by_id() -> None:
    sha, held = holdout_cases()
    dev_sha, additional = calibration_cases()
    assert sha == dev_sha
    assert HOLDOUT_THRESHOLDS == (0.35, 0.80)
    assert len(held) == 21 and {c.split for c in held} == {"holdout"}
    dev = [*dev_cases(), *additional]
    assert {c.case_id for c in held}.isdisjoint(c.case_id for c in dev)
    assert {c.family_id for c in held}.isdisjoint(c.family_id for c in dev)
    assert sum(isinstance(c, Evidence) for c in held) == 17
    assert sum(isinstance(c, Evidence) and not c.expected_chunk_ids for c in held) == 6
    with pytest.raises(ValueError, match="frozen thresholds"):
        replay({"split": "holdout", "arms": [{"threshold": 0.80}]})


def test_paired_holdout_replay_checks_both_arms_and_citations() -> None:
    report = json.loads((ROOT / "evals/reports/pr11/holdout.json").read_bytes())
    result = replay(report)
    for arm in result["arms"]:
        assert [row["threshold"] for row in arm["scan"]] == list(HOLDOUT_THRESHOLDS)
        assert arm["summary"]["agent_cases"] == 21
        assert arm["summary"]["checkpoints"] == 17
        assert arm["excluding_known_overlap"]["agent_cases"] == 19
    missing = report["arms"][1]["agent"].pop()
    with pytest.raises(ValueError, match="Agent case"):
        replay(report)
    report["arms"][1]["agent"].append(missing)
    cited = next(a for a in report["arms"][0]["agent"] if a["passed"] and a["cited"])
    cited["cited"] = []
    with pytest.raises(ValueError, match="citation"):
        replay(report)


def test_replay_checks_missing_cases_and_incorrect_scores() -> None:
    report = json.loads((ROOT / "evals/reports/pr065/audit.json").read_text(encoding="utf8"))
    replayed = replay(report)
    assert replayed["summary"] == report["summary"]
    assert replayed["scan"][0]["abstentions"] == report["summary"]["correct_abstentions"]
    row = report["retrieval"].pop()
    with pytest.raises(ValueError, match="checkpoint"):
        replay(report)
    report["retrieval"].append(row)
    row["candidates"][0][3] = None
    with pytest.raises(ValueError, match="real scores"):
        replay(report)


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://localhost/ecommerce_agent_test",
        "postgresql://remote/m2audit_a_test",
        "postgresql://localhost/m2audit_a_test?host=elsewhere",
        "postgresql://localhost/m2audit_a",
    ],
)
def test_real_run_rejects_shared_or_remote_db(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setenv("TEST_DATABASE_URL", url)
    with pytest.raises(ValueError, match="dedicated"):
        audit_settings()


def test_retrieval_partial_evidence_mrr_and_negative_denominator() -> None:
    common: dict[str, Any] = dict(
        document_id="doc",
        version="v",
        section_title="s",
        section_path="p",
        point_id="p",
        product_model="ALL",
        doc_type="policy",
        content="example",
        rerank_score=0.9,
        as_of=1,
    )
    result = RetrievalResult(
        as_of=1,
        status="ok",
        rerank_threshold=0.35,
        evidence=[RetrievedEvidence(chunk_id=cid, **common) for cid in ("bad", "one")],
    )
    positive = assess_retrieval(result, ["one", "two"], ["bad"])
    assert positive["forbidden"] == ["bad"]
    positive.update(dense=["one"], sparse=["one", "two"])
    negative = assess_retrieval(result, [], [])
    assert negative["recall"] is None and negative["rr"] is None
    metrics = summarize(
        [positive, negative],
        [{"intent": "presales", "passed": False, "tool_match": True, "ms": 100}],
    )
    assert metrics["dense_recall_at_15"] == metrics["recall_at_4"] == metrics["mrr_at_4"] == 0.5
    assert metrics["sparse_recall_at_15"] == 1
    assert metrics["negative"] == 1 and metrics["correct_abstentions"] == 0
    assert metrics["forbidden_hits"] == 1


def test_agent_evidence_diagnostics_do_not_export_model_text() -> None:
    case = next(
        c for c in dev_cases() if isinstance(c, Evidence) and len(c.expected_chunk_ids) == 2
    )
    assert (
        argument_status(case, {"product_model": case.product_model.replace("-", "")})
        == "separator_mismatch"
    )
    args = {"query": "synthetic-secret", "product_model": case.product_model}
    evidence = [
        dict(chunk_id=cid, document_id="doc", version="v", section_title="s")
        for cid in case.expected_chunk_ids
    ]
    state: dict[str, Any] = {
        "current_intent": "presales",
        "outcome": "found",
        "final_response": "synthetic-secret",
        "proposed_tools": [{"name": "search_knowledge_base", "arguments": args}],
        "tool_results": [{"ok": True, "data": {"evidence": evidence}}],
        "citations": evidence[:1],
    }
    assessment = assess_agent(case, state)
    assert not assessment["passed"]
    assert "synthetic-secret" not in json.dumps(assessment)
    state["citations"] = evidence
    assert assess_agent(case, state)["passed"]
    state["citations"] = [{**item, "version": "different"} for item in evidence]
    assert not assess_agent(case, state)["passed"]


def test_technical_failure_is_not_correct_abstention() -> None:
    case = next(c for c in dev_cases() if isinstance(c, Evidence) and not c.expected_chunk_ids)
    state: dict[str, Any] = {
        "current_intent": "presales",
        "outcome": "no_result",
        "final_response": NO_EVIDENCE_MESSAGE,
        "proposed_tools": [{"name": "search_knowledge_base"}],
        "tool_results": [{"ok": False, "error_code": "retrieval_unavailable"}],
    }
    assert not assess_agent(case, state)["passed"]
    state["tool_results"] = [{"ok": True, "error_code": "no_evidence"}]
    assert assess_agent(case, state)["passed"]
