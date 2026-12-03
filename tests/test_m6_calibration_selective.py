"""Unit and regression tests for M6 calibration, multi-score nested abstention, and policy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from retinagate.calibration import (
    UNCERTAINTY_SCORE_NAMES,
    bootstrap_binary_selective_ci,
    compute_all_uncertainty_scores,
    run_nested_calibration_and_abstention,
)
from retinagate.conformal import CONFORMAL_FAST_PATH_STATUS
from retinagate.results import sha256_file
from retinagate.selective import (
    binary_entropy_uncertainty,
    compute_risk_coverage_for_score,
    max_prob_uncertainty,
    predictive_entropy_uncertainty,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_uncertainty_scores_bounds_and_ranking() -> None:
    # Confident class-4 vs uniform 5-class probabilities
    probs = np.array(
        [
            [0.01, 0.01, 0.03, 0.05, 0.90],
            [0.20, 0.20, 0.20, 0.20, 0.20],
            [0.00, 0.00, 0.50, 0.50, 0.00],  # 100% referable, uncertain between grade 2 & 3
        ],
        dtype=np.float64,
    )
    scores = compute_all_uncertainty_scores(probs)
    assert set(scores.keys()) == set(UNCERTAINTY_SCORE_NAMES)

    max_u = max_prob_uncertainty(probs)
    ent_u = predictive_entropy_uncertainty(probs, normalize=True)
    bin_ent_u = binary_entropy_uncertainty(np.array([0.98, 0.60, 1.0]), normalize=True)

    assert np.allclose(max_u, [0.10, 0.80, 0.50])
    assert 0.0 <= float(ent_u[0]) < float(ent_u[2]) < float(ent_u[1]) <= 1.0
    assert float(bin_ent_u[0]) < float(bin_ent_u[1])
    # Grade 2/3 split has ~0 referable uncertainty despite 0.50 max_prob_complement
    assert float(scores["referable_boundary"][2]) < 1e-6
    assert float(scores["max_prob_complement"][2]) == pytest.approx(0.50)


def test_nested_calibration_and_abstention_is_leak_free() -> None:
    rng = np.random.default_rng(123)
    n = 150
    y_true = np.array([i % 5 for i in range(n)], dtype=int)
    folds = np.array([i % 5 for i in range(n)], dtype=int)
    logits = rng.normal(0.0, 0.8, size=(n, 5))
    for i, g in enumerate(y_true):
        logits[i, g] += 2.2

    res_a = run_nested_calibration_and_abstention(
        logits=logits, y_true_grade=y_true, folds=folds, score_name="referable_boundary"
    )
    assert len(res_a["fold_details"]) == 5

    # Perturb ONLY fold 0 held-out logits: training fold 0 parameters (T_0, tau_0) MUST NOT change
    logits_perturbed = logits.copy()
    logits_perturbed[folds == 0] += 3.0
    res_b = run_nested_calibration_and_abstention(
        logits=logits_perturbed, y_true_grade=y_true, folds=folds, score_name="referable_boundary"
    )
    assert res_b["fold_details"][0]["temperature_T_f"] == pytest.approx(
        res_a["fold_details"][0]["temperature_T_f"], abs=1e-12
    )
    assert res_b["fold_details"][0]["selected_threshold_tau_f"] == pytest.approx(
        res_a["fold_details"][0]["selected_threshold_tau_f"], abs=1e-12
    )


def test_risk_coverage_for_score_and_bootstrap_ci() -> None:
    y_g = np.array([0, 0, 0, 1, 2, 2, 3, 4], dtype=int)
    p_ref = np.array([0.05, 0.10, 0.55, 0.20, 0.90, 0.45, 0.95, 0.98], dtype=np.float64)
    pred_g = np.array([0, 0, 2, 1, 2, 1, 3, 4], dtype=int)
    u = np.array([0.10, 0.20, 0.90, 0.40, 0.20, 0.90, 0.10, 0.04], dtype=np.float64)

    rc = compute_risk_coverage_for_score(
        y_g, pred_g, p_ref, u, score_name="test_u", task="referable"
    )
    assert 0.0 <= rc["aurc"] <= 1.0
    assert rc["e_aurc"] >= -1e-12
    assert rc["fixed_coverage_points"]["cov_100"]["coverage"] == pytest.approx(1.0)

    ci = bootstrap_binary_selective_ci(y_g, p_ref, abstain_mask=(u > 0.45), n_resamples=100, seed=7)
    assert ci["coverage"]["ci_low"] <= ci["coverage"]["ci_high"]
    assert ci["selective_risk"]["ci_low"] <= ci["selective_risk"]["ci_high"]


def test_conformal_marked_not_run() -> None:
    assert CONFORMAL_FAST_PATH_STATUS == "NOT_RUN_DEFERRED_IN_M6"


def test_m6_frozen_policy_and_report_integrity_when_present() -> None:
    policy_path = REPO_ROOT / "configs" / "m6_frozen_policy.json"
    report_path = REPO_ROOT / "results" / "m6_calibration_selective_report.json"
    if not policy_path.exists() or not report_path.exists():
        pytest.skip("M6 outputs not generated yet.")

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert policy["conformal_prediction"]["status"] == "NOT_RUN"
    assert policy["conformal_prediction"]["coverage_guarantee_claimed"] is False
    assert report["conformal_prediction"]["status"] == "NOT_RUN"
    assert report["provenance"]["test_partition_accessed"] is False
    assert policy["provenance"]["test_partition_accessed"] is False
    assert policy["provenance"]["m6_report_sha256"] == sha256_file(report_path)
    assert policy["model"]["coral_evaluated"] is False
    assert policy["model"]["retrained_on_all_403"] is False
    assert policy["quality_diagnostics"]["is_learned_gradability_model"] is False

    ckpt_path = REPO_ROOT / policy["model"]["selected_checkpoint_path"]
    if not ckpt_path.exists():
        pytest.skip(
            f"Local binary checkpoint not present: {policy['model']['selected_checkpoint_path']}"
        )
    assert ckpt_path.exists()
