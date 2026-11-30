"""RetinaGate selective prediction and abstention."""

from retinagate.selective.abstention import (
    compute_risk_coverage_curve,
    evaluate_abstention_at_threshold,
    referable_uncertainty,
)

__all__ = [
    "compute_risk_coverage_curve",
    "evaluate_abstention_at_threshold",
    "referable_uncertainty",
]
