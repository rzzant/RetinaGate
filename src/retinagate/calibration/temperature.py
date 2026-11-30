"""Temperature scaling calibration and reliability diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from retinagate.metrics import referable_probs_from_5class, softmax_np


def multiclass_nll(logits: np.ndarray, y_true: np.ndarray, temperature: float = 1.0) -> float:
    """Compute average multiclass negative log-likelihood for logits / temperature."""
    if temperature <= 0:
        raise ValueError(f"Temperature must be > 0, got {temperature}")
    scaled = logits / float(temperature)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    n = len(y_true)
    return float(-np.mean(log_probs[np.arange(n), np.asarray(y_true, dtype=int)]))


def multiclass_brier(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Compute mean multiclass Brier score across 5 classes."""
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(len(y_true)), np.asarray(y_true, dtype=int)] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def binary_brier(probs_pos: np.ndarray, y_true_bin: np.ndarray) -> float:
    """Compute binary Brier score."""
    return float(np.mean((np.asarray(probs_pos, dtype=np.float64) - y_true_bin) ** 2))


def compute_ece_equal_mass(
    confidences: np.ndarray,
    outcomes: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Expected Calibration Error using equal-mass (quantile) bins."""
    conf = np.asarray(confidences, dtype=np.float64)
    out = np.asarray(outcomes, dtype=np.float64)
    n = len(conf)
    order = np.argsort(conf, kind="mergesort")
    splits = np.array_split(order, n_bins)

    bins: list[dict[str, Any]] = []
    ece = 0.0
    for b_idx, idxs in enumerate(splits):
        if len(idxs) == 0:
            continue
        c_bin = conf[idxs]
        o_bin = out[idxs]
        mean_c = float(np.mean(c_bin))
        mean_o = float(np.mean(o_bin))
        gap = abs(mean_o - mean_c)
        ece += (len(idxs) / n) * gap
        bins.append(
            {
                "bin": b_idx,
                "count": int(len(idxs)),
                "conf_min": float(np.min(c_bin)),
                "conf_max": float(np.max(c_bin)),
                "mean_confidence": mean_c,
                "empirical_rate": mean_o,
                "abs_gap": float(gap),
            }
        )
    return {
        "binning": "equal_mass_quantile",
        "n_bins_requested": n_bins,
        "n_bins_nonempty": len(bins),
        "ece": float(ece),
        "bins": bins,
    }


def fit_temperature_scaling(
    logits: np.ndarray,
    y_true: np.ndarray,
    t_bounds: tuple[float, float] = (0.05, 10.0),
) -> float:
    """Fit positive scalar temperature T minimizing multiclass NLL."""
    lo, hi = np.log(t_bounds[0]), np.log(t_bounds[1])

    def obj(log_t: float) -> float:
        return multiclass_nll(logits, y_true, temperature=float(np.exp(log_t)))

    res = minimize_scalar(obj, bounds=(lo, hi), method="bounded")
    return float(np.exp(res.x))


def evaluate_calibration(
    logits: np.ndarray,
    y_true_grade: np.ndarray,
    temperature: float,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Evaluate raw (T=1) vs scaled (T) calibration metrics and reliability tables."""
    y_t = np.asarray(y_true_grade, dtype=int)
    y_ref = (y_t >= 2).astype(int)

    probs_raw = softmax_np(logits)
    probs_cal = softmax_np(logits / float(temperature))

    p_ref_raw = referable_probs_from_5class(probs_raw)
    p_ref_cal = referable_probs_from_5class(probs_cal)

    top_conf_raw = np.max(probs_raw, axis=1)
    top_acc_raw = (np.argmax(probs_raw, axis=1) == y_t).astype(int)
    top_conf_cal = np.max(probs_cal, axis=1)
    top_acc_cal = (np.argmax(probs_cal, axis=1) == y_t).astype(int)

    return {
        "temperature": float(temperature),
        "raw": {
            "nll_multiclass": multiclass_nll(logits, y_t, temperature=1.0),
            "brier_multiclass": multiclass_brier(probs_raw, y_t),
            "brier_referable": binary_brier(p_ref_raw, y_ref),
            "ece_top_class": compute_ece_equal_mass(top_conf_raw, top_acc_raw, n_bins=n_bins),
            "ece_referable": compute_ece_equal_mass(p_ref_raw, y_ref, n_bins=n_bins),
            "mean_top_confidence": float(np.mean(top_conf_raw)),
            "mean_referable_prob": float(np.mean(p_ref_raw)),
        },
        "calibrated": {
            "nll_multiclass": multiclass_nll(logits, y_t, temperature=float(temperature)),
            "brier_multiclass": multiclass_brier(probs_cal, y_t),
            "brier_referable": binary_brier(p_ref_cal, y_ref),
            "ece_top_class": compute_ece_equal_mass(top_conf_cal, top_acc_cal, n_bins=n_bins),
            "ece_referable": compute_ece_equal_mass(p_ref_cal, y_ref, n_bins=n_bins),
            "mean_top_confidence": float(np.mean(top_conf_cal)),
            "mean_referable_prob": float(np.mean(p_ref_cal)),
        },
    }
