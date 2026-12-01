"""RetinaGate selective prediction and abstention."""

from retinagate.selective.abstention import (
    binary_entropy_uncertainty,
    compute_risk_coverage_curve,
    compute_risk_coverage_for_score,
    evaluate_abstention_at_threshold,
    evaluate_uncertainty_at_threshold,
    max_prob_uncertainty,
    predictive_entropy_uncertainty,
    referable_uncertainty,
    select_operating_threshold_from_curve,
)

__all__ = [
    "binary_entropy_uncertainty",
    "compute_risk_coverage_curve",
    "compute_risk_coverage_for_score",
    "evaluate_abstention_at_threshold",
    "evaluate_uncertainty_at_threshold",
    "max_prob_uncertainty",
    "predictive_entropy_uncertainty",
    "referable_uncertainty",
    "select_operating_threshold_from_curve",
]
