"""Standalone external service configurator and replay evaluator."""

from .admission import verify_candidate_legality
from .contracts import (
    ArrivalEvent,
    CalibrationReport,
    CandidateEvaluation,
    HardConstraints,
    ObservationDefinition,
    RecommendationReport,
    ReplayReport,
    RuntimeCapabilitiesSpec,
    ScenarioCost,
    SearchDomain,
    ServiceObjectives,
    ServiceRequirements,
    StageSpec,
    _digest,
    candidate_from_dict,
    candidate_from_evaluation,
    capabilities_from_dict,
    requirements_from_dict,
    validate_trace,
)
from .planner import configure, evaluate_held_out, recommend, validate
from .replay import simulate_service

__all__ = [
    "ArrivalEvent",
    "CalibrationReport",
    "CandidateEvaluation",
    "HardConstraints",
    "ObservationDefinition",
    "RecommendationReport",
    "ReplayReport",
    "RuntimeCapabilitiesSpec",
    "ScenarioCost",
    "SearchDomain",
    "ServiceObjectives",
    "ServiceRequirements",
    "StageSpec",
    "_digest",
    "candidate_from_dict",
    "candidate_from_evaluation",
    "capabilities_from_dict",
    "configure",
    "evaluate_held_out",
    "recommend",
    "requirements_from_dict",
    "simulate_service",
    "validate",
    "validate_trace",
    "verify_candidate_legality",
]
