"""M3 and M4 unit, leakage, calibration, selective prediction, and quality tests."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score

from retinagate.calibration import (
    compute_ece_equal_mass,
    evaluate_calibration,
    fit_temperature_scaling,
    multiclass_nll,
)
from retinagate.data import DatasetRecord
from retinagate.metrics import (
    compute_multiclass_metrics,
    compute_referable_metrics,
    referable_probs_from_5class,
    softmax_np,
)
from retinagate.preprocessing import (
    load_preprocess_spec,
    normalize_rgb_uint8,
    preprocess_rgb_uint8,
    preprocess_to_resized_rgb_uint8,
)
from retinagate.quality import compute_quality_diagnostics
from retinagate.selective import (
    compute_risk_coverage_curve,
    evaluate_abstention_at_threshold,
    referable_uncertainty,
)
from retinagate.training import build_stratified_cv_folds, verify_cv_folds

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cached_png_roundtrip_matches_preprocess_rgb_uint8(tmp_path: Path) -> None:
    spec = load_preprocess_spec(REPO_ROOT / "configs" / "preprocess_spec.json")
    rng = np.random.default_rng(7)
    raw = rng.integers(0, 255, size=(120, 180, 3), dtype=np.uint8)
    raw[:10, :, :] = 0
    raw[-10:, :, :] = 0

    direct = preprocess_rgb_uint8(raw, spec)
    resized_uint8 = preprocess_to_resized_rgb_uint8(raw, spec)
    png_path = tmp_path / "cached.png"
    cv2.imwrite(str(png_path), cv2.cvtColor(resized_uint8, cv2.COLOR_RGB2BGR))

    loaded_rgb = cv2.cvtColor(cv2.imread(str(png_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    from_cache = normalize_rgb_uint8(loaded_rgb, spec)
    assert torch.equal(direct, from_cache)


def test_cv_folds_disjoint_and_detects_leakage(tmp_path: Path) -> None:
    records = [
        DatasetRecord(
            canonical_id=f"train/SYN_{i:03d}",
            split="train",
            image_path=tmp_path / f"{i}.jpg",
            sha256=f"sha_{i:03d}",
            dr_grade=i % 5,
            referable_dr=(i % 5) >= 2,
        )
        for i in range(50)
    ]
    manifest = build_stratified_cv_folds(records, n_splits=5, seed=2026)
    assert manifest["patient_level_separation"] is False
    verify_cv_folds(
        manifest,
        records,
        blocked_test_identifiers=[("test/SYN_999", "sha_test_999")],
    )

    # Inject a test hash leak and verify verify_cv_folds catches it
    with pytest.raises(AssertionError, match="Test record leaked"):
        verify_cv_folds(
            manifest,
            records,
            blocked_test_identifiers=[("test/LEAK", "sha_000")],
        )


def test_metrics_match_sklearn() -> None:
    y_true = np.array([0, 0, 1, 2, 3, 4, 2, 1], dtype=int)
    logits = np.array(
        [
            [2.0, 0.1, -1.0, -1.5, -2.0],
            [1.5, 0.3, -0.5, -1.0, -1.5],
            [0.2, 1.4, -0.3, -1.0, -1.5],
            [-1.0, 0.0, 2.0, 0.5, -1.0],
            [-1.5, -0.5, 0.5, 2.2, 0.2],
            [-2.0, -1.0, 0.0, 0.5, 2.5],
            [-0.5, 0.2, 1.6, 0.4, -0.5],
            [0.4, 1.1, 0.8, -0.5, -1.0],
        ],
        dtype=np.float64,
    )
    probs = softmax_np(logits)
    p_ref = referable_probs_from_5class(probs)
    y_pred = np.argmax(probs, axis=1)

    ref_m = compute_referable_metrics(y_true, p_ref)
    mc_m = compute_multiclass_metrics(y_true, y_pred)

    assert np.isclose(ref_m["auroc"], roc_auc_score((y_true >= 2).astype(int), p_ref))
    assert np.isclose(
        mc_m["quadratic_weighted_kappa"],
        cohen_kappa_score(y_true, y_pred, labels=[0, 1, 2, 3, 4], weights="quadratic"),
    )
    assert np.isclose(
        mc_m["macro_f1"],
        f1_score(y_true, y_pred, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0),
    )


def test_temperature_scaling_and_ece_equal_mass() -> None:
    rng = np.random.default_rng(42)
    # Overconfident logits (temperature > 1 should reduce NLL)
    y = rng.integers(0, 5, size=200)
    logits = np.zeros((200, 5), dtype=np.float64)
    for i, lbl in enumerate(y):
        logits[i] = rng.normal(0.0, 1.0, size=5)
        logits[i, lbl] += 4.5  # artificially sharp

    nll_before = multiclass_nll(logits, y, temperature=1.0)
    t_opt = fit_temperature_scaling(logits, y)
    assert t_opt > 0.0
    nll_after = multiclass_nll(logits, y, temperature=t_opt)
    assert nll_after <= nll_before

    cal = evaluate_calibration(logits, y, temperature=t_opt, n_bins=10)
    bins = cal["calibrated"]["ece_referable"]["bins"]
    assert sum(b["count"] for b in bins) == 200
    assert 0.0 <= cal["calibrated"]["ece_referable"]["ece"] <= 1.0

    # Synthetic calibrated check
    ece_res = compute_ece_equal_mass(np.full(50, 0.5), np.array([0, 1] * 25), n_bins=5)
    assert np.isclose(ece_res["ece"], 0.0)


def test_selective_prediction_and_risk_coverage_monotonicity() -> None:
    u = referable_uncertainty(np.array([0.0, 0.25, 0.5, 0.75, 1.0]))
    assert np.allclose(u, [0.0, 0.5, 1.0, 0.5, 0.0])

    # Higher confidence corresponds to lower error rate -> abstention lowers selective risk
    # DR grades: <2 non-referable, >=2 referable
    y_true = np.array([0, 0, 1, 3, 4, 2, 1, 3], dtype=int)
    p_ref = np.array([0.02, 0.05, 0.45, 0.98, 0.95, 0.48, 0.55, 0.85], dtype=np.float64)
    rc = compute_risk_coverage_curve(y_true, p_ref)
    full = evaluate_abstention_at_threshold(y_true, p_ref, 1.0)
    strict = evaluate_abstention_at_threshold(y_true, p_ref, 0.4)
    assert strict["coverage"] < full["coverage"]
    assert strict["selective_risk"] == 0.0
    assert strict["selective_risk"] < full["selective_risk"]
    assert rc["aurc"] >= 0.0


def test_quality_heuristics_monotonicity_under_degradation() -> None:
    # Synthetic fundus disc with crisp vessel lines
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:512, :512]
    mask = ((xx - 256) ** 2 + (yy - 256) ** 2) <= 210**2
    img[mask] = (180, 110, 60)
    # Crisp dark vessels
    for y in range(150, 360, 24):
        cv2.line(img, (150, y), (360, y + 12), (90, 40, 25), thickness=2)

    q_clean = compute_quality_diagnostics(img)
    assert q_clean["is_learned_gradability_model"] is False

    # 1. Gaussian blur decreases Laplacian var and Tenengrad
    blurred = cv2.GaussianBlur(img, (15, 15), sigmaX=4.0)
    q_blur = compute_quality_diagnostics(blurred)
    assert q_blur["blur_laplacian_var"] < q_clean["blur_laplacian_var"]
    assert q_blur["blur_tenengrad"] < q_clean["blur_tenengrad"]

    # 2. Darkening decreases exposure mean luma
    dark = (img.astype(np.float32) * 0.35).astype(np.uint8)
    q_dark = compute_quality_diagnostics(dark)
    assert q_dark["exposure_mean_luma"] < q_clean["exposure_mean_luma"]

    # 3. Glare patch increases glare saturated fraction
    glare = img.copy()
    cv2.circle(glare, (256, 256), 45, (255, 255, 255), thickness=-1)
    q_glare = compute_quality_diagnostics(glare)
    assert q_glare["glare_saturated_fraction"] > q_clean["glare_saturated_fraction"]

    # 4. Partial occlusion shrinks FOV area ratio
    occluded = img.copy()
    occluded[:, :260] = 0
    q_occ = compute_quality_diagnostics(occluded)
    assert q_occ["framing_fov_area_ratio"] < q_clean["framing_fov_area_ratio"]


@pytest.mark.skipif(
    not (REPO_ROOT / "cache" / "idrid_512" / "cache_manifest.json").exists(),
    reason="Local 512px cache not present",
)
def test_real_cache_and_cv_folds_no_leakage() -> None:
    cache_m = json.loads(
        (REPO_ROOT / "cache" / "idrid_512" / "cache_manifest.json").read_text(encoding="utf-8")
    )
    folds_m = json.loads(
        (REPO_ROOT / "configs" / "cv_folds_403_seed2026.json").read_text(encoding="utf-8")
    )
    assert cache_m["count"] == 403
    assert folds_m["total_n"] == 403
    assert folds_m["patient_level_separation"] is False

    cached_ids = {e["canonical_id"] for e in cache_m["entries"]}
    assert all(cid.startswith("train/") for cid in cached_ids)
    assert len(cached_ids) == 403

    ex = json.loads(
        (REPO_ROOT / "configs" / "idrid_exclusion_manifest.json").read_text(encoding="utf-8")
    )
    excluded_ids = {
        str(e["canonical_id"])
        for e in ex["entries"]
        if str(e["decision"]).startswith("exclude")
    }
    assert cached_ids.isdisjoint(excluded_ids)


@pytest.mark.skipif(
    not (REPO_ROOT / "results" / "m3_exp_a_oof.csv").exists()
    or not (REPO_ROOT / "results" / "m3_exp_b_oof.csv").exists()
    or not (REPO_ROOT / "cache" / "idrid_512" / "cache_manifest.json").exists(),
    reason="Local M3/M4 OOF CSVs or 512px cache manifest not present",
)
def test_m3_m4_oof_artifacts_zero_test_leakage() -> None:
    import pandas as pd

    cache_m = json.loads(
        (REPO_ROOT / "cache" / "idrid_512" / "cache_manifest.json").read_text(encoding="utf-8")
    )
    expected_ids = {e["canonical_id"] for e in cache_m["entries"]}
    for csv_name in ("m3_exp_a_oof.csv", "m3_exp_b_oof.csv"):
        df = pd.read_csv(REPO_ROOT / "results" / csv_name)
        assert len(df) == 403
        assert df["canonical_id"].nunique() == 403
        assert set(df["canonical_id"]) == expected_ids
        assert all(cid.startswith("train/") for cid in df["canonical_id"])

    m4_rep = json.loads(
        (REPO_ROOT / "results" / "m4_calibration_selective_report.json").read_text(encoding="utf-8")
    )
    assert m4_rep["exp_a"]["temperature_scaling"]["pooled_oof_temperature"] > 0.0
    assert m4_rep["exp_b"]["temperature_scaling"]["pooled_oof_temperature"] > 0.0
    q_sum = json.loads(
        (REPO_ROOT / "results" / "m4_quality_diagnostics_summary.json").read_text(encoding="utf-8")
    )
    assert q_sum["is_learned_gradability_model"] is False
    assert q_sum["n"] == 403
