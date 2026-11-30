"""Selective prediction, uncertainty scoring, and abstention curves for referable DR."""

from __future__ import annotations

from typing import Any

import numpy as np


def referable_uncertainty(p_referable: np.ndarray) -> np.ndarray:
    """Compute uncertainty in [0, 1]: 1 - |2 * p_referable - 1|."""
    p = np.clip(np.asarray(p_referable, dtype=np.float64), 0.0, 1.0)
    return 1.0 - np.abs(2.0 * p - 1.0)


def evaluate_abstention_at_threshold(
    y_true_grade: np.ndarray,
    p_referable: np.ndarray,
    uncertainty_threshold: float,
    decision_threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate selective referable-DR prediction when abstaining if u > threshold."""
    y_ref = (np.asarray(y_true_grade, dtype=int) >= 2).astype(int)
    p = np.asarray(p_referable, dtype=np.float64)
    u = referable_uncertainty(p)

    answered_mask = u <= uncertainty_threshold
    n_total = int(len(y_ref))
    n_answered = int(np.sum(answered_mask))
    n_abstained = n_total - n_answered
    coverage = float(n_answered / n_total) if n_total > 0 else 0.0

    if n_answered == 0:
        return {
            "uncertainty_threshold": float(uncertainty_threshold),
            "n_total": n_total,
            "n_answered": 0,
            "n_abstained": n_abstained,
            "abstained_fraction": 1.0,
            "coverage": 0.0,
            "selective_risk": None,
            "error_rate_answered": None,
            "accuracy_answered": None,
            "sensitivity_answered": None,
            "specificity_answered": None,
        }

    y_ans = y_ref[answered_mask]
    pred_ans = (p[answered_mask] >= decision_threshold).astype(int)
    errors = (pred_ans != y_ans).astype(np.float64)
    risk = float(np.mean(errors))

    pos_mask = y_ans == 1
    neg_mask = y_ans == 0
    sens = float(np.mean(pred_ans[pos_mask] == 1)) if np.any(pos_mask) else None
    spec = float(np.mean(pred_ans[neg_mask] == 0)) if np.any(neg_mask) else None

    return {
        "uncertainty_threshold": float(uncertainty_threshold),
        "n_total": n_total,
        "n_answered": n_answered,
        "n_abstained": n_abstained,
        "abstained_fraction": float(n_abstained / n_total),
        "coverage": coverage,
        "selective_risk": risk,
        "error_rate_answered": risk,
        "accuracy_answered": float(1.0 - risk),
        "sensitivity_answered": sens,
        "specificity_answered": spec,
    }


def compute_risk_coverage_curve(
    y_true_grade: np.ndarray,
    p_referable: np.ndarray,
    decision_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute risk-coverage curve, AURC, and fixed-coverage summaries."""
    p = np.asarray(p_referable, dtype=np.float64)
    u = referable_uncertainty(p)
    unique_u = np.unique(np.sort(u))

    points: list[dict[str, Any]] = []
    for thr in unique_u:
        pt = evaluate_abstention_at_threshold(
            y_true_grade, p, float(thr), decision_threshold=decision_threshold
        )
        points.append(pt)

    # Sort ascending by coverage for trapezoidal AURC over [min_cov, 1.0]
    covs = np.array([pt["coverage"] for pt in points], dtype=np.float64)
    risks = np.array([pt["selective_risk"] for pt in points], dtype=np.float64)
    order = np.argsort(covs)
    covs_s = covs[order]
    risks_s = risks[order]

    # Prepend (0.0, risks_s[0]) so AURC integrates over [0, 1] cleanly
    covs_full = np.concatenate([[0.0], covs_s])
    risks_full = np.concatenate([[risks_s[0]], risks_s])
    aurc = float(np.trapezoid(risks_full, covs_full))

    fixed_coverages: dict[str, Any] = {}
    for target_cov in (1.0, 0.9, 0.8, 0.7):
        eligible = [pt for pt in points if pt["coverage"] >= target_cov - 1e-9]
        # Pick smallest coverage >= target_cov (tightest confidence filtering)
        best = min(eligible, key=lambda x: x["coverage"]) if eligible else points[-1]
        fixed_coverages[f"cov_{int(round(target_cov * 100))}"] = best

    return {
        "uncertainty_score": "1 - abs(2 * p_referable - 1)",
        "aurc": aurc,
        "fixed_coverage_points": fixed_coverages,
        "curve": points,
    }
