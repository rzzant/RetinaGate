"""Selective prediction, uncertainty scoring, and abstention curves for referable DR."""

from __future__ import annotations

from typing import Any

import numpy as np


def referable_uncertainty(p_referable: np.ndarray) -> np.ndarray:
    """Compute uncertainty in [0, 1]: 1 - |2 * p_referable - 1|."""
    p = np.clip(np.asarray(p_referable, dtype=np.float64), 0.0, 1.0)
    return 1.0 - np.abs(2.0 * p - 1.0)


def max_prob_uncertainty(probs: np.ndarray) -> np.ndarray:
    """Compute maximum-probability complement uncertainty: 1 - max_k P(y = k)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    return 1.0 - np.max(p, axis=1)


def predictive_entropy_uncertainty(probs: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Compute Shannon predictive entropy over K classes (optionally normalized to [0, 1])."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    entropy = -np.sum(p * np.log(p), axis=1)
    if normalize:
        n_classes = p.shape[1]
        if n_classes > 1:
            entropy = entropy / float(np.log(float(n_classes)))
        entropy = np.clip(entropy, 0.0, 1.0)
    return entropy


def binary_entropy_uncertainty(p_referable: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Compute binary Shannon entropy of P(referable) (optionally normalized by log(2))."""
    p = np.clip(np.asarray(p_referable, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    entropy = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    if normalize:
        entropy = np.clip(entropy / float(np.log(2.0)), 0.0, 1.0)
    return entropy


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


def evaluate_uncertainty_at_threshold(
    y_true_grade: np.ndarray,
    pred_grade: np.ndarray,
    p_referable: np.ndarray,
    uncertainty_scores: np.ndarray,
    uncertainty_threshold: float,
    decision_threshold: float = 0.5,
    task: str = "referable",
) -> dict[str, Any]:
    """Evaluate selective prediction at uncertainty <= threshold for referable or 5-class task."""
    y_g = np.asarray(y_true_grade, dtype=int)
    y_ref = (y_g >= 2).astype(int)
    pred_g = np.asarray(pred_grade, dtype=int)
    p = np.asarray(p_referable, dtype=np.float64)
    u = np.asarray(uncertainty_scores, dtype=np.float64)

    answered_mask = u <= float(uncertainty_threshold)
    n_total = int(len(y_g))
    n_answered = int(np.sum(answered_mask))
    n_abstained = n_total - n_answered
    coverage = float(n_answered / n_total) if n_total > 0 else 0.0

    if n_answered == 0:
        return {
            "uncertainty_threshold": float(uncertainty_threshold),
            "task": task,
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

    if task == "referable":
        pred_ans = (p[answered_mask] >= decision_threshold).astype(int)
        y_ans = y_ref[answered_mask]
        errors = (pred_ans != y_ans).astype(np.float64)
        pos_mask = y_ans == 1
        neg_mask = y_ans == 0
        sens = float(np.mean(pred_ans[pos_mask] == 1)) if np.any(pos_mask) else None
        spec = float(np.mean(pred_ans[neg_mask] == 0)) if np.any(neg_mask) else None
    elif task == "multiclass":
        errors = (pred_g[answered_mask] != y_g[answered_mask]).astype(np.float64)
        sens = None
        spec = None
    else:
        raise ValueError(f"Unsupported task={task!r}; expected 'referable' or 'multiclass'")

    risk = float(np.mean(errors))
    return {
        "uncertainty_threshold": float(uncertainty_threshold),
        "task": task,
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


def compute_risk_coverage_for_score(
    y_true_grade: np.ndarray,
    pred_grade: np.ndarray,
    p_referable: np.ndarray,
    uncertainty_scores: np.ndarray,
    score_name: str,
    decision_threshold: float = 0.5,
    task: str = "referable",
) -> dict[str, Any]:
    """Compute risk-coverage curve, AURC, E-AURC, and fixed-coverage points for any score."""
    u = np.asarray(uncertainty_scores, dtype=np.float64)
    y_g = np.asarray(y_true_grade, dtype=int)
    pred_g = np.asarray(pred_grade, dtype=int)
    p = np.asarray(p_referable, dtype=np.float64)

    unique_u = np.unique(np.sort(u))
    points = [
        evaluate_uncertainty_at_threshold(
            y_true_grade=y_g,
            pred_grade=pred_g,
            p_referable=p,
            uncertainty_scores=u,
            uncertainty_threshold=float(thr),
            decision_threshold=decision_threshold,
            task=task,
        )
        for thr in unique_u
    ]

    covs = np.array([pt["coverage"] for pt in points], dtype=np.float64)
    risks = np.array([pt["selective_risk"] for pt in points], dtype=np.float64)
    order = np.argsort(covs)
    covs_s = covs[order]
    risks_s = risks[order]

    covs_full = np.concatenate([[0.0], covs_s])
    risks_full = np.concatenate([[risks_s[0]], risks_s])
    aurc = float(np.trapezoid(risks_full, covs_full))

    # Discrete finite-N oracle AURC (perfect score: u=0 for correct, u=1 for errors)
    n_total = len(y_g)
    if task == "referable":
        err_vec = ((p >= decision_threshold).astype(int) != (y_g >= 2).astype(int)).astype(
            np.float64
        )
    else:
        err_vec = (pred_g != y_g).astype(np.float64)
    n_err = int(np.sum(err_vec))
    if n_err == 0:
        oracle_aurc = 0.0
    elif n_err == n_total:
        oracle_aurc = 1.0
    else:
        n_ok = n_total - n_err
        oracle_aurc = float(
            np.trapezoid(
                np.array([0.0, 0.0, float(n_err / n_total)], dtype=np.float64),
                np.array([0.0, float(n_ok / n_total), 1.0], dtype=np.float64),
            )
        )
    e_aurc = float(aurc - oracle_aurc)

    fixed_coverages: dict[str, Any] = {}
    for target_cov in (1.0, 0.9, 0.8, 0.7):
        eligible = [pt for pt in points if pt["coverage"] >= target_cov - 1e-9]
        best = min(eligible, key=lambda x: x["coverage"]) if eligible else points[-1]
        fixed_coverages[f"cov_{int(round(target_cov * 100))}"] = best

    return {
        "score_name": score_name,
        "task": task,
        "aurc": aurc,
        "oracle_aurc": oracle_aurc,
        "e_aurc": e_aurc,
        "fixed_coverage_points": fixed_coverages,
        "curve": points,
    }


def select_operating_threshold_from_curve(
    rc: dict[str, Any],
    min_coverage: float = 0.60,
    max_selective_risk: float = 0.03,
    fallback_coverage: float = 0.80,
) -> dict[str, Any]:
    """Select threshold maximizing coverage >= min_coverage at selective_risk <= target."""
    curve = [pt for pt in rc["curve"] if pt["selective_risk"] is not None]
    candidates = [
        pt
        for pt in curve
        if pt["coverage"] >= min_coverage and pt["selective_risk"] <= max_selective_risk
    ]
    if candidates:
        chosen = max(candidates, key=lambda pt: (pt["coverage"], -pt["selective_risk"]))
        reason = (
            f"Highest coverage >= {min_coverage:.2f} achieving "
            f"selective_risk <= {max_selective_risk:.3f}"
        )
    else:
        chosen = min(curve, key=lambda pt: abs(pt["coverage"] - fallback_coverage))
        reason = f"Fallback closest coverage to {fallback_coverage:.2f}"
    return {"selection_reason": reason, "operating_point": chosen}
