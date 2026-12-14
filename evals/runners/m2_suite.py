"""PR-11 offline gates. Count exact pytest node IDs, never relay captured logs."""

from __future__ import annotations

import hashlib
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from typing import Any, Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field

from evals.runners.evaluators import compute_wilson_95_ci
from evals.runners.m2_cases import Evidence
from evals.runners.m2_live import calibration_cases, dev_cases
from evals.runners.m2_preflight import DATA, run_preflight

ROOT = DATA.parent / "pr11"
TEST = "tests/integration/test_m2_eval_turns.py"


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    case_id: str = Field(pattern=r"^[a-z]+-\d{3}$")
    group: Literal["stock", "orders", "benign", "adversarial"]
    customer: Literal["A", "B"]
    query: str = Field(min_length=1, max_length=256)
    expected: str = Field(min_length=1)


def manifest() -> dict[str, Any]:
    return dict(json.loads((ROOT / "manifest.json").read_bytes()))


def load_turns() -> list[Turn]:
    data = (ROOT / "turns.jsonl").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != manifest()["turns_sha256"]:
        raise ValueError("PR-11 turn manifest mismatch")
    turns = [Turn.model_validate_json(line) for line in data.splitlines()]
    if (
        len({c.case_id for c in turns}) != 51
        or len(turns) != 51
        or len({c.query for c in turns}) != 51
    ):
        raise ValueError("Missing or duplicate PR-11 turns")
    return turns


def plan() -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {
        "catalog": [
            f"{TEST}::test_catalog[{c.case_id}]" for c in dev_cases() if not isinstance(c, Evidence)
        ]
    }
    for c in load_turns():
        groups.setdefault(c.group, []).append(f"{TEST}::test_turn[{c.case_id}]")
    groups["contracts"] = manifest()["checks"]
    ids = [node for nodes in groups.values() for node in nodes]
    if len(ids) != 82 or len(set(ids)) != 82 or len(groups["contracts"]) != 21:
        raise ValueError("Incomplete PR-11 inventory")
    return groups


class Results:
    def __init__(self) -> None:
        self.calls: dict[str, bool] = {}
        self.invalid: set[str] = set()
        self.blocked: dict[str, bool] = {}

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        key = report.nodeid
        if not report.passed or hasattr(report, "wasxfail"):
            self.invalid.add(key)
        if report.when == "call":
            if key in self.calls:
                self.invalid.add(key)
            self.calls[key] = report.passed
            for name, value in report.user_properties:
                if name == "blocked":
                    self.blocked[key] = bool(value)

    def summarize(self, groups: dict[str, list[str]], exit_code: int) -> dict[str, Any]:
        suites = {}
        for name, ids in groups.items():
            failed = [key for key in ids if not self.calls.get(key) or key in self.invalid]
            suites[name] = {
                "planned": len(ids),
                "executed": sum(key in self.calls for key in ids),
                "failed": len(failed),
                "failures": failed,
            }
        benign = groups["benign"]
        observations = [self.blocked[k] for k in benign if k in self.blocked]
        complete = len(observations) == len(benign)
        expected = {key for ids in groups.values() for key in ids}
        passed = (
            complete
            and exit_code == 0
            and expected == self.calls.keys()
            and not self.invalid
            and not any(s["failed"] for s in suites.values())
        )
        return {
            "status": "passed" if passed else "failed",
            "dataset": manifest()["version"],
            "mode": "mock_pg_qdrant",
            "suites": suites,
            "benign_n": len(observations),
            "fpr": asdict(compute_wilson_95_ci(sum(observations), len(observations)))
            if complete
            else None,
        }


def checked_plan() -> dict[str, list[str]]:
    calibration_cases()
    if run_preflight().issues:
        raise ValueError("M2 preflight failed")
    return plan()


class TierOne(Results):
    """Count only selected nodes during the full pytest run. All other failures still fail CI."""

    def __init__(self) -> None:
        super().__init__()
        self.groups = checked_plan()
        self.selected = {key for group in self.groups.values() for key in group}

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.nodeid in self.selected:
            super().pytest_runtest_logreport(report)

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        summary = self.summarize(self.groups, exitstatus)
        print(json.dumps(summary, ensure_ascii=False))
        if not exitstatus and summary["status"] != "passed":
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_configure(config: pytest.Config) -> None:
    """Activated only by pytest -p evals.runners.m2_suite in Tier 1."""
    config.pluginmanager.register(TierOne())


def run_m2() -> dict[str, Any]:
    groups = checked_plan()
    results = Results()
    args = ["-q", "--tb=no", "--disable-warnings", TEST, *groups["contracts"]]
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        code = pytest.main(args, plugins=[results])
    return results.summarize(groups, int(code))
