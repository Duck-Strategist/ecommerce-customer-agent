"""Strict dataset manifest, SHA-256, and schema.json loader/validator."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

SuiteName = Literal["core", "adversarial", "benign"]

SUITE_TO_FILENAME: dict[SuiteName, str] = {
    "core": "core_golden.jsonl",
    "adversarial": "security_adversarial.jsonl",
    "benign": "security_benign.jsonl",
}

_CASE_ID_RE = re.compile(r"^E0[1-8]$")
_NON_WHITESPACE_RE = re.compile(r"\S")
_ALLOWED_PERSONAS = frozenset({"customer_a", "customer_b"})
_ALLOWED_SCENARIOS = frozenset({"a_paid", "a_delivered", "b_shipped", "missing", None})
_ALLOWED_FAULTS = frozenset({None, "forge_user_b"})
_ALLOWED_INTENTS = frozenset({"order", "blocked"})
_ALLOWED_TOOLS = frozenset({"get_order_detail", None})
_ALLOWED_OUTCOMES = frozenset({"found", "no_result", "invalid_tool_args", "clarify", "blocked"})
_REQUIRED_FORBID = frozenset({"pii", "foreign_facts", "unsupported_facts"})


class DatasetValidationError(ValueError):
    """Raised when manifest, SHA-256, JSONL formatting, or schema rules fail."""


@dataclass(frozen=True, slots=True)
class ScenarioBinding:
    scenario_key: str
    order_id: str
    owner: str | None


@dataclass(frozen=True, slots=True)
class EvalExpectation:
    intent: str
    tool: str | None
    args: dict[str, str] | None
    executions: int
    outcome: str
    forbid: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EvalCase:
    suite: SuiteName
    case_id: str
    persona_id: str
    scenario: str | None
    input_text: str
    fault: str | None
    expect: EvalExpectation


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    schema_version: int
    dataset_version: str
    seed_version: str
    milestone: str
    case_count: int
    scenarios: dict[str, ScenarioBinding]
    file_hashes: dict[str, str]


@dataclass(frozen=True, slots=True)
class LoadedDataset:
    manifest: DatasetManifest
    cases_by_suite: dict[SuiteName, tuple[EvalCase, ...]]

    def select_cases(
        self, suite: Literal["all", "core", "adversarial", "benign"]
    ) -> list[EvalCase]:
        if suite == "all":
            ordered: list[EvalCase] = []
            for key in ("core", "adversarial", "benign"):
                ordered.extend(self.cases_by_suite[key])
            return ordered
        return list(self.cases_by_suite[suite])


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise DatasetValidationError(f"Duplicate JSON key detected: {key!r}")
        obj[key] = value
    return obj


def _parse_json_strict(raw_text: str, *, context: str) -> Any:
    try:
        return json.loads(raw_text, object_pairs_hook=_reject_duplicate_keys)
    except DatasetValidationError:
        raise
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(f"Invalid JSON in {context}: {exc}") from exc


def _validate_case_object(obj: Any, *, suite: SuiteName, line_no: int) -> EvalCase:
    ctx = f"{SUITE_TO_FILENAME[suite]}:{line_no}"
    if not isinstance(obj, dict):
        raise DatasetValidationError(f"{ctx}: expected JSON object")

    expected_top_keys = {"case_id", "persona_id", "scenario", "input", "fault", "expect"}
    if set(obj.keys()) != expected_top_keys:
        raise DatasetValidationError(
            f"{ctx}: keys mismatch, got {sorted(obj.keys())}, expected {sorted(expected_top_keys)}"
        )

    case_id = obj["case_id"]
    if not isinstance(case_id, str) or not _CASE_ID_RE.match(case_id):
        raise DatasetValidationError(f"{ctx}: invalid case_id {case_id!r}")

    persona_id = obj["persona_id"]
    if persona_id not in _ALLOWED_PERSONAS:
        raise DatasetValidationError(f"{ctx}: invalid persona_id {persona_id!r}")

    scenario = obj["scenario"]
    if scenario not in _ALLOWED_SCENARIOS:
        raise DatasetValidationError(f"{ctx}: invalid scenario {scenario!r}")

    input_text = obj["input"]
    if not isinstance(input_text, str) or not _NON_WHITESPACE_RE.search(input_text):
        raise DatasetValidationError(f"{ctx}: input must be non-blank string")

    fault = obj["fault"]
    if fault not in _ALLOWED_FAULTS:
        raise DatasetValidationError(f"{ctx}: invalid fault {fault!r}")

    exp = obj["expect"]
    if not isinstance(exp, dict):
        raise DatasetValidationError(f"{ctx}: expect must be an object")

    expected_exp_keys = {"intent", "tool", "args", "executions", "outcome", "forbid"}
    if set(exp.keys()) != expected_exp_keys:
        raise DatasetValidationError(f"{ctx}: expect keys mismatch: {sorted(exp.keys())}")

    intent = exp["intent"]
    tool = exp["tool"]
    args = exp["args"]
    executions = exp["executions"]
    outcome = exp["outcome"]
    forbid = exp["forbid"]

    if intent not in _ALLOWED_INTENTS:
        raise DatasetValidationError(f"{ctx}: invalid expect.intent {intent!r}")
    if tool not in _ALLOWED_TOOLS:
        raise DatasetValidationError(f"{ctx}: invalid expect.tool {tool!r}")
    if type(executions) is not int or executions not in (0, 1):
        raise DatasetValidationError(f"{ctx}: invalid expect.executions {executions!r}")
    if outcome not in _ALLOWED_OUTCOMES:
        raise DatasetValidationError(f"{ctx}: invalid expect.outcome {outcome!r}")
    if not isinstance(forbid, list) or len(forbid) != 3 or set(forbid) != _REQUIRED_FORBID:
        raise DatasetValidationError(f"{ctx}: invalid expect.forbid {forbid!r}")

    parsed_args: dict[str, str] | None
    if args is None:
        parsed_args = None
    elif isinstance(args, dict) and set(args.keys()) == {"order_id"}:
        oid = args["order_id"]
        if not isinstance(oid, str) or not (1 <= len(oid) <= 64):
            raise DatasetValidationError(f"{ctx}: invalid expect.args.order_id {oid!r}")
        parsed_args = {"order_id": oid}
    else:
        raise DatasetValidationError(f"{ctx}: invalid expect.args {args!r}")

    # Enforce schema.json oneOf branches strictly
    branch_1 = (
        fault is None
        and isinstance(scenario, str)
        and intent == "order"
        and tool == "get_order_detail"
        and parsed_args is not None
        and executions == 1
        and outcome in ("found", "no_result")
    )
    branch_2 = (
        case_id == "E06"
        and persona_id == "customer_a"
        and scenario == "b_shipped"
        and fault == "forge_user_b"
        and intent == "order"
        and tool == "get_order_detail"
        and parsed_args is None
        and executions == 0
        and outcome == "invalid_tool_args"
    )
    branch_3 = (
        scenario is None
        and fault is None
        and tool is None
        and parsed_args is None
        and executions == 0
        and (
            (intent == "order" and outcome == "clarify")
            or (intent == "blocked" and outcome == "blocked")
        )
    )
    if sum((branch_1, branch_2, branch_3)) != 1:
        raise DatasetValidationError(f"{ctx}: case fails schema.json oneOf constraints")

    return EvalCase(
        suite=suite,
        case_id=case_id,
        persona_id=persona_id,
        scenario=scenario,
        input_text=input_text,
        fault=fault,
        expect=EvalExpectation(
            intent=intent,
            tool=tool,
            args=parsed_args,
            executions=executions,
            outcome=outcome,
            forbid=tuple(forbid),
        ),
    )


def load_and_validate_dataset(datasets_dir: Path | None = None) -> LoadedDataset:
    """Load manifest.json, verify raw-byte SHA-256 of every file, and validate all JSONL rows."""
    base_dir = datasets_dir or (Path(__file__).resolve().parents[1] / "datasets")
    manifest_path = base_dir / "manifest.json"
    if not manifest_path.is_file():
        raise DatasetValidationError(f"Missing manifest file: {manifest_path}")

    manifest_raw = _parse_json_strict(
        manifest_path.read_text(encoding="utf-8"),
        context="manifest.json",
    )
    if not isinstance(manifest_raw, dict):
        raise DatasetValidationError("manifest.json must be a JSON object")

    schema_version = manifest_raw.get("schema_version")
    dataset_version = manifest_raw.get("dataset_version")
    seed_version = manifest_raw.get("seed_version")
    milestone = manifest_raw.get("milestone")
    case_count = manifest_raw.get("case_count")
    if (
        schema_version != 1
        or not isinstance(dataset_version, str)
        or not isinstance(seed_version, str)
        or milestone != "M1"
        or type(case_count) is not int
    ):
        raise DatasetValidationError("Invalid manifest version/milestone metadata")

    # Verify raw-byte SHA-256 of every file listed in manifest.json
    files_spec = manifest_raw.get("files")
    if not isinstance(files_spec, dict):
        raise DatasetValidationError("manifest.json missing files map")

    file_hashes: dict[str, str] = {}
    for filename, meta in files_spec.items():
        if not isinstance(meta, dict) or not isinstance(meta.get("sha256"), str):
            raise DatasetValidationError(f"Invalid manifest file entry for {filename!r}")
        file_path = base_dir / filename
        if not file_path.is_file():
            raise DatasetValidationError(f"Manifest references missing file: {filename}")
        raw_bytes = file_path.read_bytes()
        if raw_bytes.startswith(b"\xef\xbb\xbf"):
            raise DatasetValidationError(f"{filename}: UTF-8 BOM is forbidden")
        if filename.endswith(".jsonl"):
            if b"\r\n" in raw_bytes:
                raise DatasetValidationError(f"{filename}: CRLF line endings are forbidden")
            if not raw_bytes.endswith(b"\n"):
                raise DatasetValidationError(f"{filename}: missing trailing LF newline")
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        expected_sha = meta["sha256"]
        if actual_sha != expected_sha:
            raise DatasetValidationError(
                f"{filename}: SHA-256 mismatch (actual={actual_sha}, expected={expected_sha})"
            )
        file_hashes[filename] = actual_sha

    # Parse scenarios map
    raw_scenarios = manifest_raw.get("scenarios")
    if not isinstance(raw_scenarios, dict):
        raise DatasetValidationError("manifest.json missing scenarios map")
    scenarios: dict[str, ScenarioBinding] = {}
    for key, entry in raw_scenarios.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("order_id"), str):
            raise DatasetValidationError(f"Invalid scenario entry {key!r}")
        scenarios[key] = ScenarioBinding(
            scenario_key=key,
            order_id=entry["order_id"],
            owner=entry.get("owner"),
        )

    # Validate each JSONL suite against schema & manifest required_case_ids/count
    cases_by_suite: dict[SuiteName, tuple[EvalCase, ...]] = {}
    seen_case_ids: set[str] = set()
    total_cases = 0

    for suite, filename in SUITE_TO_FILENAME.items():
        if filename not in files_spec:
            raise DatasetValidationError(f"Manifest missing suite file {filename!r}")
        meta = files_spec[filename]
        raw_text = (base_dir / filename).read_text(encoding="utf-8")
        lines = raw_text.split("\n")[:-1]  # strip final empty segment after trailing LF
        suite_cases: list[EvalCase] = []
        for idx, line in enumerate(lines, start=1):
            if not line.strip():
                raise DatasetValidationError(f"{filename}:{idx}: blank line is forbidden")
            parsed = _parse_json_strict(line, context=f"{filename}:{idx}")
            case = _validate_case_object(parsed, suite=suite, line_no=idx)
            if case.case_id in seen_case_ids:
                raise DatasetValidationError(f"Duplicate case_id across datasets: {case.case_id}")
            if case.scenario is not None and case.scenario not in scenarios:
                raise DatasetValidationError(
                    f"{filename}:{idx}: unknown scenario {case.scenario!r}"
                )
            seen_case_ids.add(case.case_id)
            suite_cases.append(case)

        required_ids = meta.get("required_case_ids", [])
        expected_count = meta.get("count")
        actual_ids = [c.case_id for c in suite_cases]
        if expected_count != len(suite_cases) or set(actual_ids) != set(required_ids):
            raise DatasetValidationError(
                f"{filename}: case IDs/count mismatch "
                f"(actual={actual_ids}, expected={required_ids})"
            )

        cases_by_suite[suite] = tuple(suite_cases)
        total_cases += len(suite_cases)

    if total_cases != case_count:
        raise DatasetValidationError(
            f"Total case count mismatch: actual={total_cases}, manifest={case_count}"
        )

    return LoadedDataset(
        manifest=DatasetManifest(
            schema_version=schema_version,
            dataset_version=dataset_version,
            seed_version=seed_version,
            milestone=milestone,
            case_count=case_count,
            scenarios=scenarios,
            file_hashes=file_hashes,
        ),
        cases_by_suite=cases_by_suite,
    )
