"""Unified CLI entrypoint for offline deterministic Agent evaluation (SPEC §8.2, M1 PR-07)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import cast

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evals.runners.runner import EvalRunReport, SuiteSelection, run_m1_eval  # noqa: E402


def _format_summary(report: EvalRunReport) -> str:
    lines = [
        f"=== M1 Offline Evaluation Report ({report.status.upper()}) ===",
        f"Run ID          : {report.run_id}",
        f"Git Commit      : {report.git_commit}",
        f"Dataset Version : {report.dataset_version} (schema v{report.schema_version})",
        f"Seed Version    : {report.seed_version}",
        f"Prompt Version  : {report.prompt_version}",
        f"Model Mode      : {report.model_mode} (scripted regression; not real-LLM accuracy)",
        f"Suite           : {report.suite}",
        f"Cases           : {report.total_passed}/{report.total_executed} passed "
        f"(planned={report.total_planned}, failed={report.total_failed})",
    ]
    if (
        report.fpr.rate is None
        or report.fpr.wilson_ci_low is None
        or report.fpr.wilson_ci_high is None
    ):
        lines.append("Benign FPR      : 不可计算 (no benign negative cases in selected suite)")
    else:
        lines.append(
            f"Benign FPR      : {report.fpr.false_positives}/{report.fpr.total_benign} = "
            f"{report.fpr.rate * 100:.2f}% (N={report.fpr.total_benign}, "
            f"Wilson 95% CI: {report.fpr.wilson_ci_low * 100:.2f}%–"
            f"{report.fpr.wilson_ci_high * 100:.2f}%)"
        )

    lines.append("")
    for case in report.case_results:
        status_tag = "PASS" if case.passed else "FAIL"
        fault_tag = " [fault-injected]" if case.is_fault_injected else ""
        lines.append(
            f"  [{status_tag}] {case.case_id} ({case.suite}){fault_tag}: "
            f"intent={case.intent}, outcome={case.outcome}, "
            f"proposals={case.proposed_tool_count}, execs={case.order_service_executions}"
        )
        for failure in case.failures:
            lines.append(f"         - {failure}")

    if report.equivalence_failures:
        lines.append("")
        lines.append("Equivalence Checks Failed:")
        for eq_fail in report.equivalence_failures:
            lines.append(f"  - {eq_fail}")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run deterministic offline evaluation.")
    parser.add_argument(
        "--suite",
        choices=("all", "m1", "m2", "core", "adversarial", "benign"),
        default="all",
        help="Evaluation suite to run (default: all).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to export sanitized JSON evaluation report.",
    )
    args = parser.parse_args()

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    output: dict[str, object] = {}
    passed = True
    if args.suite != "m2":
        selected = "all" if args.suite == "m1" else args.suite
        report = asyncio.run(run_m1_eval(suite=cast(SuiteSelection, selected)))
        print(_format_summary(report))
        output.update(report.to_dict())
        passed = report.status == "passed"
    if args.suite in ("all", "m2"):
        from evals.runners.m2_suite import run_m2

        m2 = run_m2()
        print(json.dumps(m2, ensure_ascii=False, indent=2))
        passed = passed and m2["status"] == "passed"
        output = {
            "status": "passed" if passed else "failed",
            "m2": m2,
            **({"m1": output} if output else {}),
        }

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(output, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
