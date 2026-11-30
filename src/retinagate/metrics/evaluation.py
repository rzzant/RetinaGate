"""Evaluation metrics and stratified image-level bootstrap confidence intervals."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def referable_probs_from_5class(probs: np.ndarray) -> np.ndarray:
    """Compute P(grade >= 2) by summing grades 2, 3, and 4 probabilities."""
    if probs.ndim != 2 or probs.shape[1] != 5:
        raise ValueError(f"Expected Nx5 probabilities, got {probs.shape}")
    return np.clip(np.sum(probs[:, 2:], axis=1), 0.0, 1.0)


def compute_referable_metrics(
    y_true_grade: np.ndarray,
    p_ref: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute headline binary referable-DR (grade >= 2) metrics."""
    y_bin = (np.asarray(y_true_grade, dtype=int) >= 2).astype(int)
    p = np.asarray(p_ref, dtype=np.float64)
    y_pred = (p >= threshold).astype(int)

    auroc = float(roc_auc_score(y_bin, p))
    auprc = float(average_precision_score(y_bin, p))
    cm = confusion_matrix(y_bin, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    fpr, tpr, thresholds = roc_curve(y_bin, p)
    spec_curve = 1.0 - fpr
    valid = spec_curve >= 0.90
    if np.any(valid):
        idx = int(np.where(valid)[0][-1])
        sens_at_spec90 = float(tpr[idx])
        thresh_at_spec90 = float(thresholds[idx])
    else:
        sens_at_spec90 = 0.0
        thresh_at_spec90 = 1.0

    return {
        "n": int(len(y_bin)),
        "n_referable": int(np.sum(y_bin)),
        "n_non_referable": int(len(y_bin) - np.sum(y_bin)),
        "threshold": float(threshold),
        "auroc": auroc,
        "auprc": auprc,
        "sensitivity": sens,
        "specificity": spec,
        "sensitivity_at_specificity_90": sens_at_spec90,
        "threshold_at_specificity_90": thresh_at_spec90,
        "confusion_matrix": cm.tolist(),
    }


def compute_multiclass_metrics(
    y_true_grade: np.ndarray,
    y_pred_grade: np.ndarray,
) -> dict[str, Any]:
    """Compute secondary 5-class DR grading metrics."""
    y_t = np.asarray(y_true_grade, dtype=int)
    y_p = np.asarray(y_pred_grade, dtype=int)
    labels = [0, 1, 2, 3, 4]
    qwk = float(cohen_kappa_score(y_t, y_p, labels=labels, weights="quadratic"))
    macro_f1 = float(f1_score(y_t, y_p, labels=labels, average="macro", zero_division=0))
    acc = float(np.mean(y_t == y_p))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_t, y_p, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_t, y_p, labels=labels)
    per_class = {
        str(g): {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(sup[i]),
        }
        for i, g in enumerate(labels)
    }
    return {
        "n": int(len(y_t)),
        "quadratic_weighted_kappa": qwk,
        "macro_f1": macro_f1,
        "accuracy": acc,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def stratified_bootstrap_ci(
    y_true_grade: np.ndarray,
    probs: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Image-level stratified bootstrap 95% CIs across pooled OOF predictions."""
    y_t = np.asarray(y_true_grade, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    p_ref = referable_probs_from_5class(p)
    y_pred = np.argmax(p, axis=1)

    rng = np.random.default_rng(seed)
    strata = [np.where(y_t == g)[0] for g in range(5)]

    samples: dict[str, list[float]] = {
        "referable_auroc": [],
        "referable_auprc": [],
        "referable_sensitivity": [],
        "referable_specificity": [],
        "referable_sensitivity_at_spec90": [],
        "qwk": [],
        "macro_f1": [],
        "accuracy": [],
    }

    for _ in range(n_resamples):
        idx = np.concatenate(
            [rng.choice(s, size=len(s), replace=True) for s in strata if len(s) > 0]
        )
        yt_b = y_t[idx]
        pr_b = p_ref[idx]
        yp_b = y_pred[idx]
        ref_m = compute_referable_metrics(yt_b, pr_b)
        mc_m = compute_multiclass_metrics(yt_b, yp_b)
        samples["referable_auroc"].append(ref_m["auroc"])
        samples["referable_auprc"].append(ref_m["auprc"])
        samples["referable_sensitivity"].append(ref_m["sensitivity"])
        samples["referable_specificity"].append(ref_m["specificity"])
        samples["referable_sensitivity_at_spec90"].append(ref_m["sensitivity_at_specificity_90"])
        samples["qwk"].append(mc_m["quadratic_weighted_kappa"])
        samples["macro_f1"].append(mc_m["macro_f1"])
        samples["accuracy"].append(mc_m["accuracy"])

    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)

    intervals: dict[str, dict[str, float]] = {}
    for k, vals in samples.items():
        arr = np.asarray(vals, dtype=np.float64)
        intervals[k] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "ci_low": float(np.percentile(arr, low_q)),
            "ci_high": float(np.percentile(arr, high_q)),
        }

    return {
        "method": "stratified_percentile_bootstrap",
        "resampling_unit": "image",
        "stratified_by": "dr_grade_0_4",
        "n_resamples": n_resamples,
        "seed": seed,
        "confidence_level": 1.0 - alpha,
        "caveat": (
            "Image-level bootstrap only; fellow-eye correlation is unknown in IDRiD and "
            "small sample size (N=403, Grade 1 n=18) produces wide intervals."
        ),
        "intervals": intervals,
    }
