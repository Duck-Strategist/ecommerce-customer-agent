"""Deterministic offline evaluation runners for ecommerce-customer-agent."""

from evals.runners.evaluators import (
    CaseAssertionResult,
    CaseProbeTrace,
    FprStats,
    compute_wilson_95_ci,
    evaluate_case,
    evaluate_e04_e05_equivalence,
)
from evals.runners.facts import (
    AuthoritativeItemFact,
    AuthoritativeOrderFact,
    DatasetPreflightError,
    PreflightFacts,
    run_pg_preflight,
)
from evals.runners.loader import (
    DatasetManifest,
    DatasetValidationError,
    EvalCase,
    EvalExpectation,
    LoadedDataset,
    ScenarioBinding,
    load_and_validate_dataset,
)

__all__ = [
    "AuthoritativeItemFact",
    "AuthoritativeOrderFact",
    "CaseAssertionResult",
    "CaseProbeTrace",
    "DatasetManifest",
    "DatasetPreflightError",
    "DatasetValidationError",
    "EvalCase",
    "EvalExpectation",
    "FprStats",
    "LoadedDataset",
    "PreflightFacts",
    "ScenarioBinding",
    "compute_wilson_95_ci",
    "evaluate_case",
    "evaluate_e04_e05_equivalence",
    "load_and_validate_dataset",
    "run_pg_preflight",
]
