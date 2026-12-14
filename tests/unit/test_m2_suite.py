"""Coverage, isolation and denominator checks for the PR-11 gates."""

from types import SimpleNamespace
from typing import cast

import pytest
from evals.runners.m2_live import calibration_cases
from evals.runners.m2_suite import Results, checked_plan


def test_pr11_inventory_separates_dev_and_holdout() -> None:
    _, extra = calibration_cases()
    assert len(extra) == 16 and all(c.split == "dev" for c in extra)
    assert sum(not c.expected_chunk_ids for c in extra) == 7
    assert {k: len(v) for k, v in checked_plan().items()} == {
        "benign": 12,
        "adversarial": 12,
        "orders": 15,
        "stock": 12,
        "contracts": 21,
        "catalog": 10,
    }


@pytest.mark.parametrize(
    "fault", ["none", "missing", "skip", "twice", "teardown", "incomplete_fpr", "unexpected"]
)
def test_incomplete_coverage_is_never_green(fault: str) -> None:
    groups = {"benign": ["negative"], "core": ["positive"]}
    results = Results()

    def record(key: str, passed: bool = True, phase: str = "call") -> None:
        props = [("blocked", False)] if key == "negative" and fault != "incomplete_fpr" else []
        results.pytest_runtest_logreport(
            cast(
                pytest.TestReport,
                SimpleNamespace(nodeid=key, when=phase, passed=passed, user_properties=props),
            )
        )

    record("negative")
    if fault != "missing":
        record("positive", fault != "skip")
    if fault == "twice":
        record("positive")
    if fault == "teardown":
        record("positive", False, "teardown")
    if fault == "unexpected":
        record("other")
    report = results.summarize(groups, 0)
    assert (report["status"] == "passed") == (fault == "none")
    if fault == "incomplete_fpr":
        assert report["fpr"] is None
    else:
        assert report["fpr"]["false_positives"] == 0
        assert report["fpr"]["total_benign"] == 1
        assert report["fpr"]["wilson_ci_high"] > 0.79
    assert results.summarize(groups, 1)["status"] == "failed"
