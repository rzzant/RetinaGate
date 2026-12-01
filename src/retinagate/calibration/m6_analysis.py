"""M6 calibration, multi-score nested selective prediction, and quality-uncertainty analysis."""

from __future__ import annotations

from typing import Any

import numpy as np

from retinagate.calibration.temperature import evaluate_calibration, fit_temperature_scaling
from retinagate.metrics import referable_probs_from_5class, softmax_np
from retinagate.selective import (
    binary_entropy_uncertainty,
    compute_risk_coverage_for_score,
    evaluate_uncertainty_at_threshold,
    max_prob_uncertainty,
    predictive_entropy_uncertainty,
    referable_uncertainty,
    select_operating_threshold_from_curve,
)

UNCERTAINTY_SCORE_NAMES: tuple[str, ...] = (
    "referable_boundary",
    "max_prob_complement",
    "predictive_entropy_norm",
    "binary_referable_entropy_norm",
)


def compute_all_uncertainty_scores(probs: np.ndarray) -> dict[str, np.ndarray]:
    """Compute all M6 uncertainty scores for calibrated or raw 5-class probability arrays."""
    p = np.asarray(probs, dtype=np.float64)
    p_ref = referable_probs_from_5class(p)
    return {
        "referable_boundary": referable_uncertainty(p_ref),
        "max_prob_complement": max_prob_uncertainty(p),
        "predictive_entropy_norm": predictive_entropy_uncertainty(p, normalize=True),
        "binary_referable_entropy_norm": binary_entropy_uncertainty(p_ref, normalize=True),
    }


def run_nested_calibration_and_abstention(
    logits: np.ndarray,
    y_true_grade: np.ndarray,
    folds: np.ndarray,
    score_name: str = "referable_boundary",
    t_bounds: tuple[float, float] = (0.05, 10.0),
    n_bins: int = 10,
    min_coverage: float = 0.60,
    max_selective_risk: float = 0.03,
    fallback_coverage: float = 0.80,
    decision_threshold: float = 0.5,
    task: str = "referable",
) -> dict[str, Any]:
    """Run leak-free nested leave-one-fold-out temperature fit and threshold selection."""
    if score_name not in UNCERTAINTY_SCORE_NAMES:
        raise ValueError(f"Unknown score_name={score_name!r}")

    logits_arr = np.asarray(logits, dtype=np.float64)
    y_arr = np.asarray(y_true_grade, dtype=int)
    folds_arr = np.asarray(folds, dtype=int)
    unique_folds = sorted(int(f) for f in np.unique(folds_arr))

    nested_cal_logits = np.zeros_like(logits_arr)
    nested_abstain = np.zeros(len(y_arr), dtype=bool)
    nested_uncertainty = np.zeros(len(y_arr), dtype=np.float64)
    fold_details: list[dict[str, Any]] = []

    for f in unique_folds:
        fit_mask = folds_arr != f
        eval_mask = folds_arr == f

        t_f = fit_temperature_scaling(logits_arr[fit_mask], y_arr[fit_mask], t_bounds=t_bounds)
        train_probs = softmax_np(logits_arr[fit_mask] / t_f)
        train_scores = compute_all_uncertainty_scores(train_probs)[score_name]
        train_rc = compute_risk_coverage_for_score(
            y_true_grade=y_arr[fit_mask],
            pred_grade=np.argmax(train_probs, axis=1),
            p_referable=referable_probs_from_5class(train_probs),
            uncertainty_scores=train_scores,
            score_name=score_name,
            decision_threshold=decision_threshold,
            task=task,
        )
        selected_f = select_operating_threshold_from_curve(
            train_rc,
            min_coverage=min_coverage,
            max_selective_risk=max_selective_risk,
            fallback_coverage=fallback_coverage,
        )
        tau_f = float(selected_f["operating_point"]["uncertainty_threshold"])

        eval_scaled = logits_arr[eval_mask] / t_f
        eval_probs = softmax_np(eval_scaled)
        eval_scores = compute_all_uncertainty_scores(eval_probs)[score_name]
        eval_res = evaluate_uncertainty_at_threshold(
            y_true_grade=y_arr[eval_mask],
            pred_grade=np.argmax(eval_probs, axis=1),
            p_referable=referable_probs_from_5class(eval_probs),
            uncertainty_scores=eval_scores,
            uncertainty_threshold=tau_f,
            decision_threshold=decision_threshold,
            task=task,
        )

        nested_cal_logits[eval_mask] = eval_scaled
        nested_uncertainty[eval_mask] = eval_scores
        nested_abstain[eval_mask] = eval_scores > tau_f

        fold_details.append(
            {
                "fold": f,
                "n_train": int(np.sum(fit_mask)),
                "n_eval": int(np.sum(eval_mask)),
                "temperature_T_f": t_f,
                "selected_threshold_tau_f": tau_f,
                "train_selection_reason": selected_f["selection_reason"],
                "train_operating_coverage": float(selected_f["operating_point"]["coverage"]),
                "train_operating_selective_risk": float(
                    selected_f["operating_point"]["selective_risk"]
                ),
                "eval_out_of_fold": eval_res,
            }
        )

    nested_probs = softmax_np(nested_cal_logits)
    nested_p_ref = referable_probs_from_5class(nested_probs)
    nested_pred_grade = np.argmax(nested_probs, axis=1)
    cal_eval = evaluate_calibration(nested_cal_logits, y_arr, temperature=1.0, n_bins=n_bins)[
        "calibrated"
    ]

    # Aggregate strictly out-of-fold abstention metrics
    answered_mask = ~nested_abstain
    n_total = int(len(y_arr))
    n_ans = int(np.sum(answered_mask))
    cov = float(n_ans / n_total) if n_total > 0 else 0.0
    if n_ans == 0:
        agg_risk = None
        agg_acc = None
        agg_sens = None
        agg_spec = None
    else:
        if task == "referable":
            y_ref = (y_arr >= 2).astype(int)
            pred_ans = (nested_p_ref[answered_mask] >= decision_threshold).astype(int)
            y_ans = y_ref[answered_mask]
            agg_risk = float(np.mean(pred_ans != y_ans))
            agg_acc = float(1.0 - agg_risk)
            pos = y_ans == 1
            neg = y_ans == 0
            agg_sens = float(np.mean(pred_ans[pos] == 1)) if np.any(pos) else None
            agg_spec = float(np.mean(pred_ans[neg] == 0)) if np.any(neg) else None
        else:
            agg_risk = float(np.mean(nested_pred_grade[answered_mask] != y_arr[answered_mask]))
            agg_acc = float(1.0 - agg_risk)
            agg_sens = None
            agg_spec = None

    nested_rc = compute_risk_coverage_for_score(
        y_true_grade=y_arr,
        pred_grade=nested_pred_grade,
        p_referable=nested_p_ref,
        uncertainty_scores=nested_uncertainty,
        score_name=score_name,
        decision_threshold=decision_threshold,
        task=task,
    )

    temps = [fd["temperature_T_f"] for fd in fold_details]
    taus = [fd["selected_threshold_tau_f"] for fd in fold_details]
    return {
        "score_name": score_name,
        "task": task,
        "temperature_mean": float(np.mean(temps)),
        "temperature_std": float(np.std(temps)),
        "threshold_median": float(np.median(taus)),
        "threshold_mean": float(np.mean(taus)),
        "threshold_std": float(np.std(taus)),
        "calibration": cal_eval,
        "nested_oof_abstention": {
            "n_total": n_total,
            "n_answered": n_ans,
            "n_abstained": int(n_total - n_ans),
            "coverage": cov,
            "selective_risk": agg_risk,
            "accuracy_answered": agg_acc,
            "sensitivity_answered": agg_sens,
            "specificity_answered": agg_spec,
        },
        "nested_risk_coverage": {
            "aurc": nested_rc["aurc"],
            "oracle_aurc": nested_rc["oracle_aurc"],
            "e_aurc": nested_rc["e_aurc"],
            "fixed_coverage_points": nested_rc["fixed_coverage_points"],
            "curve": nested_rc["curve"],
        },
        "fold_details": fold_details,
        "nested_scaled_logits": nested_cal_logits,
        "nested_abstain_mask": nested_abstain,
        "nested_uncertainty": nested_uncertainty,
    }


def bootstrap_binary_selective_ci(
    y_true_grade: np.ndarray,
    p_referable: np.ndarray,
    abstain_mask: np.ndarray,
    decision_threshold: float = 0.5,
    n_resamples: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Stratified 2,000-resample bootstrap CI for nested OOF coverage & selective risk."""
    y_g = np.asarray(y_true_grade, dtype=int)
    y_ref = (y_g >= 2).astype(int)
    p_ref = np.asarray(p_referable, dtype=np.float64)
    ans = ~np.asarray(abstain_mask, dtype=bool)
    pred = (p_ref >= decision_threshold).astype(int)

    rng = np.random.default_rng(seed)
    strata = [np.where(y_g == g)[0] for g in range(5)]

    covs: list[float] = []
    risks: list[float] = []
    for _ in range(n_resamples):
        idx = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata if len(s)])
        a_b = ans[idx]
        n_a = int(np.sum(a_b))
        covs.append(float(n_a / len(idx)))
        if n_a > 0:
            risks.append(float(np.mean(pred[idx][a_b] != y_ref[idx][a_b])))

    def _ci(vals: list[float]) -> dict[str, Any]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "ci_low": float(np.percentile(arr, 2.5)),
            "ci_high": float(np.percentile(arr, 97.5)),
            "n_valid_resamples": int(len(arr)),
        }

    return {
        "n_resamples": n_resamples,
        "seed": seed,
        "coverage": _ci(covs),
        "selective_risk": _ci(risks),
    }
