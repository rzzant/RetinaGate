"""Comprehensive unit and fail-closed contract tests for M5 evaluation module."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from retinagate.calibration import compute_ece_equal_mass
from retinagate.corruptions import CORRUPTION_FAMILIES, SEVERITY_LEVELS, corruption_spec_sha256
from retinagate.data import DatasetRecord, IDRiDAdapter
from retinagate.evaluation import (
    M5EvalConfig,
    M5EvaluationError,
    build_condition_schedule,
    compute_condition_metrics,
    derive_clean_parity_tolerance,
    evaluate_single_image_conditions,
    load_verified_fold_checkpoint,
    measure_clean_oof_parity,
    paired_stratified_bootstrap_ci,
    run_m5_evaluation,
    sanitize_json_value,
    validate_predictions_df,
)
from retinagate.evaluation.m5_corruptions import (
    _expected_fold_provenance_token,
    _fast_exact_aurc,
    _fast_exact_ece,
    _fast_exact_multiclass_metrics,
    _fast_exact_referable_metrics,
    _fold_artifact_paths,
    _try_load_verified_fold_artifact,
    _write_csv_gz_atomic,
    _write_json_atomic,
)
from retinagate.metrics import compute_multiclass_metrics, compute_referable_metrics
from retinagate.models import build_efficientnet_b0
from retinagate.preprocessing import load_preprocess_spec
from retinagate.results import sha256_file
from retinagate.selective import compute_risk_coverage_curve

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_tiny_logits_rows(
    rng: np.random.Generator,
    ordered_ids: list[str],
    grades_by_id: dict[str, int],
    fold_by_id: dict[str, int],
    nested_temps: list[float],
    pooled_temp: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    conds = [("clean", "clean", 0, None)] + [
        ("corrupted", fam, sev, 100) for fam in CORRUPTION_FAMILIES for sev in SEVERITY_LEVELS
    ]
    for cid in ordered_ids:
        g = grades_by_id[cid]
        f = fold_by_id[cid]
        t_nest = nested_temps[f]
        for cond, fam, sev, seed in conds:
            base = np.array([-1.0, -0.5, 0.2, 0.4, -0.2], dtype=np.float64)
            base[g] += 2.0
            logits = base + rng.normal(0.0, 0.3, size=5) - 0.1 * sev
            shifted = logits - np.max(logits)
            raw_p = np.exp(shifted) / np.sum(np.exp(shifted))
            cal_s = (logits / t_nest) - np.max(logits / t_nest)
            cal_p = np.exp(cal_s) / np.sum(np.exp(cal_s))
            raw_pref = float(np.sum(raw_p[2:]))
            cal_pref = float(np.sum(cal_p[2:]))
            rows.append(
                {
                    "canonical_id": cid,
                    "source_sha256": f"sha_{cid}",
                    "true_dr_grade": g,
                    "true_referable": bool(g >= 2),
                    "fold": f,
                    "checkpoint_id": f"fold_{f}_best.pt",
                    "checkpoint_sha256": f"ckpt_sha_{f}",
                    "condition": cond,
                    "corruption_family": fam,
                    "severity": sev,
                    "paired_seed": seed,
                    **{f"logit_{i}": float(logits[i]) for i in range(5)},
                    **{f"raw_prob_{i}": float(raw_p[i]) for i in range(5)},
                    "raw_pred_dr_grade": int(np.argmax(raw_p)),
                    "raw_p_referable": raw_pref,
                    "raw_top_class_confidence": float(np.max(raw_p)),
                    "raw_uncertainty_referable": 1.0 - abs(2.0 * raw_pref - 1.0),
                    "nested_temperature": t_nest,
                    **{f"cal_nested_prob_{i}": float(cal_p[i]) for i in range(5)},
                    "cal_nested_pred_dr_grade": int(np.argmax(cal_p)),
                    "cal_nested_p_referable": cal_pref,
                    "cal_nested_top_class_confidence": float(np.max(cal_p)),
                    "cal_nested_uncertainty_referable": 1.0 - abs(2.0 * cal_pref - 1.0),
                    "pooled_temperature_secondary": pooled_temp,
                }
            )
    return rows


def test_build_condition_schedule_clean_and_paired_seeds() -> None:
    schedule = build_condition_schedule("train/IDRiD_001", base_seed=2026)
    assert len(schedule) == 51
    assert schedule[0] == {
        "condition": "clean",
        "corruption_family": "clean",
        "severity": 0,
        "paired_seed": None,
    }
    for fam in CORRUPTION_FAMILIES:
        fam_rows = [r for r in schedule[1:] if r["corruption_family"] == fam]
        assert [r["severity"] for r in fam_rows] == list(SEVERITY_LEVELS)
        seeds = {r["paired_seed"] for r in fam_rows}
        assert len(seeds) == 1
        assert next(iter(seeds)) >= 0


def test_load_verified_fold_checkpoint_hash_and_fold_guards(tmp_path: Path) -> None:
    model = build_efficientnet_b0(num_classes=5, pretrained=False)
    ckpt_path = tmp_path / "fold_2_best.pt"
    torch.save(
        {
            "fold": 2,
            "best_epoch": 4,
            "best_val_ce_loss": 0.77,
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    digest = sha256_file(ckpt_path)
    loaded, actual_sha, meta = load_verified_fold_checkpoint(
        ckpt_path=ckpt_path,
        expected_fold=2,
        expected_sha256=digest,
        device=torch.device("cpu"),
    )
    assert actual_sha == digest
    assert meta["fold"] == 2
    assert not loaded.training

    with pytest.raises(AssertionError, match="SHA-256 mismatch"):
        load_verified_fold_checkpoint(ckpt_path, 2, "0" * 64, torch.device("cpu"))
    with pytest.raises(AssertionError, match="fold mismatch"):
        load_verified_fold_checkpoint(ckpt_path, 1, digest, torch.device("cpu"))


def test_evaluate_single_image_conditions_contracts_and_calibration(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    rgb = rng.integers(25, 220, size=(512, 512, 3), dtype=np.uint8)
    rgb[:60, :, :] = 0
    rgb[-60:, :, :] = 0

    img_rel = Path("cache_img.png")
    img_path = tmp_path / img_rel
    cv2.imwrite(str(img_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cached_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()

    entry = {
        "canonical_id": "train/SYNTH_001",
        "split": "train",
        "source_sha256": "abc123",
        "cached_path": str(img_rel),
        "cached_sha256": cached_sha,
        "dr_grade": 2,
    }
    model = build_efficientnet_b0(num_classes=5, pretrained=False).eval()
    spec = load_preprocess_spec(REPO_ROOT / "configs" / "preprocess_spec.json")
    rows, diag = evaluate_single_image_conditions(
        canonical_id="train/SYNTH_001",
        entry=entry,
        repo_root=tmp_path,
        fold_id=0,
        checkpoint_id="fold_0_best.pt",
        checkpoint_sha256="sha_ckpt",
        model=model,
        preprocess_spec=spec,
        device=torch.device("cpu"),
        nested_temperature=1.15,
        pooled_temperature=1.134606338126036,
        cfg=M5EvalConfig(batch_size=4),
        proposed_uncertainty_threshold=0.2583426937421007,
    )
    assert len(rows) == 51
    assert diag["tensor_dtypes"] == ["torch.float32"]
    assert diag["single_tensor_shapes"] == [[3, 512, 512]]
    assert diag["batch_logit_shapes"] == [[3, 5], [4, 5]]
    assert hashlib.sha256(img_path.read_bytes()).hexdigest() == cached_sha


def test_fast_exact_bootstrap_helpers_match_reference_modules() -> None:
    y_t = np.array([0, 0, 1, 2, 3, 4, 2, 1, 0, 3, 2, 4], dtype=int)
    p_ref = np.array(
        [0.1, 0.2, 0.2, 0.7, 0.8, 0.9, 0.6, 0.4, 0.8, 0.5, 0.6, 0.9], dtype=np.float64
    )
    y_pred = np.array([0, 0, 1, 2, 2, 4, 3, 1, 2, 3, 2, 4], dtype=int)

    ref_aurc = compute_risk_coverage_curve(y_t, p_ref, decision_threshold=0.5)["aurc"]
    fast_aurc = _fast_exact_aurc(y_t, p_ref, decision_threshold=0.5)
    assert np.isclose(fast_aurc, ref_aurc, rtol=1e-12, atol=1e-12)

    ref_m = compute_referable_metrics(y_t, p_ref, threshold=0.5)
    auroc, auprc, sens, spec, sens90 = _fast_exact_referable_metrics(
        (y_t >= 2).astype(int), p_ref, 0.5
    )
    assert np.isclose(auroc, ref_m["auroc"], rtol=1e-12, atol=1e-12)
    assert np.isclose(auprc, ref_m["auprc"], rtol=1e-12, atol=1e-12)
    assert np.isclose(sens, ref_m["sensitivity"], rtol=1e-12, atol=1e-12)
    assert np.isclose(spec, ref_m["specificity"], rtol=1e-12, atol=1e-12)
    assert np.isclose(sens90, ref_m["sensitivity_at_specificity_90"], rtol=1e-12, atol=1e-12)

    mc_m = compute_multiclass_metrics(y_t, y_pred)
    acc, macro_f1, qwk = _fast_exact_multiclass_metrics(y_t, y_pred)
    assert np.isclose(acc, mc_m["accuracy"], rtol=1e-12, atol=1e-12)
    assert np.isclose(macro_f1, mc_m["macro_f1"], rtol=1e-12, atol=1e-12)
    assert np.isclose(qwk, mc_m["quadratic_weighted_kappa"], rtol=1e-12, atol=1e-12)

    ece_ref = compute_ece_equal_mass(p_ref, (y_t >= 2).astype(int), n_bins=5)["ece"]
    ece_fast = _fast_exact_ece(p_ref, (y_t >= 2).astype(float), n_bins=5)
    assert np.isclose(ece_fast, ece_ref, rtol=1e-12, atol=1e-12)


def test_validate_predictions_df_rejects_duplicates_missing_and_nonfinite() -> None:
    rng = np.random.default_rng(1)
    rows = _make_tiny_logits_rows(
        rng, ["train/A", "train/B"], {"train/A": 0, "train/B": 3}, {"train/A": 0, "train/B": 1},
        [1.1, 1.2], 1.13
    )
    df = pd.DataFrame(rows)
    validate_predictions_df(
        df,
        expected_ids={"train/A", "train/B"},
        expected_fold_by_id={"train/A": 0, "train/B": 1},
        expected_ckpt_sha_by_fold={0: "ckpt_sha_0", 1: "ckpt_sha_1"},
    )

    # Duplicate row
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(AssertionError, match="Expected 102 prediction rows"):
        validate_predictions_df(dup, expected_ids={"train/A", "train/B"})

    # Same row count (102) but one missing condition and one duplicate condition
    swapped = df.copy()
    swapped.iloc[-1, swapped.columns.get_loc("severity")] = 1
    with pytest.raises(AssertionError, match="Duplicate"):
        validate_predictions_df(swapped, expected_ids={"train/A", "train/B"})

    # Non-finite logits
    bad_logits = df.copy()
    bad_logits.iloc[0, bad_logits.columns.get_loc("logit_0")] = np.nan
    with pytest.raises(AssertionError, match="Non-finite logits"):
        validate_predictions_df(bad_logits, expected_ids={"train/A", "train/B"})


def test_empty_parity_and_tolerance_enforcement(tmp_path: Path) -> None:
    m3_csv = tmp_path / "m3_oof.csv"
    ref_rows = [
        {
            "canonical_id": f"train/I_{i}",
            "fold": i % 5,
            "logit_0": 1.0,
            "logit_1": -0.5,
            "logit_2": -1.0,
            "logit_3": -1.5,
            "logit_4": -2.0,
            "pred_dr_grade": 0,
            "raw_p_referable": 0.1,
        }
        for i in range(5)
    ]
    pd.DataFrame(ref_rows).to_csv(m3_csv, index=False)

    empty_res = measure_clean_oof_parity([], m3_csv, backend="mps", expected_n=5)
    assert empty_res["passed"] is False
    assert empty_res["failure_reason"] == "empty_clean_rows"
    assert empty_res["all_pred_grades_match"] is False

    tol, rationale = derive_clean_parity_tolerance("mps")
    assert tol == 1e-4
    assert "float32" in rationale

    good_clean = [
        {**r, "logit_0": 1.0 + 1e-6, "raw_pred_dr_grade": r["pred_dr_grade"]}
        for r in ref_rows
    ]
    ok_res = measure_clean_oof_parity(good_clean, m3_csv, backend="mps", expected_n=5)
    assert ok_res["passed"] is True
    assert ok_res["n_compared"] == 5
    assert len(ok_res["outliers"]) == 0

    # Inject outlier exceeding MPS tolerance across folds
    bad_clean = [dict(r) for r in good_clean]
    bad_clean[3]["logit_0"] = 1.0 + 5e-3
    bad_res = measure_clean_oof_parity(bad_clean, m3_csv, backend="mps", expected_n=5)
    assert bad_res["passed"] is False
    assert len(bad_res["outliers"]) == 1
    assert bad_res["outliers"][0]["canonical_id"] == "train/I_3"


def test_json_safe_nan_and_undefined_metric_handling(tmp_path: Path) -> None:
    sanitized = sanitize_json_value({"a": float("nan"), "b": [float("inf"), 1.5]})
    assert sanitized == {"a": None, "b": [None, 1.5]}

    out_json = tmp_path / "safe.json"
    _write_json_atomic(out_json, {"qwk": float("nan"), "nested": {"x": 2.0}})
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded == {"qwk": None, "nested": {"x": 2.0}}

    # Single-class slice yields null QWK/AUROC cleanly without NaN
    rng = np.random.default_rng(5)
    rows = _make_tiny_logits_rows(rng, ["train/S1"], {"train/S1": 0}, {"train/S1": 0}, [1.1], 1.13)
    df = pd.DataFrame(rows)
    res = compute_condition_metrics(df[df["condition"] == "clean"])
    assert res["raw_primary"]["referable"]["auroc"] is None
    assert res["raw_primary"]["multiclass"]["quadratic_weighted_kappa"] is None
    _write_json_atomic(tmp_path / "metrics.json", res)


def test_paired_stratified_bootstrap_all_metrics_and_paired_identity() -> None:
    rng = np.random.default_rng(77)
    ids = [f"train/B_{i:03d}" for i in range(25)]
    grades = {cid: i % 5 for i, cid in enumerate(ids)}
    folds = {cid: i % 5 for i, cid in enumerate(ids)}
    rows = _make_tiny_logits_rows(rng, ids, grades, folds, [1.1, 1.12, 1.15, 1.13, 1.11], 1.13)
    df = pd.DataFrame(rows)

    res_1 = paired_stratified_bootstrap_ci(df, n_resamples=15, seed=2026)
    res_2 = paired_stratified_bootstrap_ci(df, n_resamples=15, seed=2026)
    assert res_1 == res_2
    assert len(res_1["conditions"]) == 51
    assert len(res_1["paired_delta_vs_clean"]) == 50

    expected_metrics = {
        "referable_auroc",
        "referable_auprc",
        "referable_sensitivity",
        "referable_specificity",
        "referable_sensitivity_at_spec90",
        "accuracy",
        "macro_f1",
        "qwk",
        "nll_multiclass",
        "brier_multiclass",
        "brier_referable",
        "ece_top_class",
        "ece_referable",
        "exploratory_coverage",
        "exploratory_selective_risk",
        "aurc",
    }
    clean_raw = res_1["conditions"]["clean"]["raw_primary"]
    clean_cal = res_1["conditions"]["clean"]["calibrated_nested_primary"]
    assert set(clean_raw.keys()) == expected_metrics
    assert set(clean_cal.keys()) == expected_metrics
    delta_raw = res_1["paired_delta_vs_clean"]["gaussian_blur_s3"]["raw_primary"]
    assert set(delta_raw) == expected_metrics


def _build_micro_repo(tmp_path: Path, n_per_fold: int = 2) -> tuple[Path, list[str]]:
    """Create a complete synthetic mini-repo exercising run_m5_evaluation end-to-end."""
    (tmp_path / "configs").mkdir(parents=True)
    (tmp_path / "results").mkdir(parents=True)
    (tmp_path / "cache" / "idrid_512" / "train").mkdir(parents=True)
    (tmp_path / "artifacts" / "m3_exp_b").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "idrid").mkdir(parents=True)

    spec_src = json.loads((REPO_ROOT / "configs" / "preprocess_spec.json").read_text())
    (tmp_path / "configs" / "preprocess_spec.json").write_text(json.dumps(spec_src))
    (tmp_path / "configs" / "idrid_exclusion_manifest.json").write_text(
        json.dumps({"schema_version": 1, "entries": []})
    )
    (tmp_path / "configs" / "m3_exp_b_finetune.json").write_text(
        json.dumps({"seed": 2026, "batch_size": 4})
    )

    nested_temps = [1.10, 1.12, 1.14, 1.13, 1.11]
    pooled_t = 1.134606338126036
    (tmp_path / "results" / "m4_calibration_selective_report.json").write_text(
        json.dumps(
            {"exp_b": {"temperature_scaling": {"nested_oof_temperatures_per_fold": nested_temps}}}
        )
    )
    (tmp_path / "configs" / "m4_frozen_dev_policy.json").write_text(
        json.dumps(
            {
                "status": "development_oof_proposed_policy_not_test_tuned",
                "exp_b": {"temperature": pooled_t, "proposed_uncertainty_threshold": 0.2583426937},
            }
        )
    )

    model = build_efficientnet_b0(num_classes=5, pretrained=False).eval()
    base_state = model.state_dict()
    fold_metrics = []
    for fid in range(5):
        ckpt_p = tmp_path / "artifacts" / "m3_exp_b" / f"fold_{fid}_best.pt"
        torch.save(
            {
                "fold": fid,
                "best_epoch": 1,
                "best_val_ce_loss": 0.5,
                "model_state_dict": base_state,
            },
            ckpt_p,
        )
        fold_metrics.append(
            {
                "fold": fid,
                "checkpoint_path": f"artifacts/m3_exp_b/fold_{fid}_best.pt",
                "checkpoint_sha256": sha256_file(ckpt_p),
            }
        )
    (tmp_path / "results" / "m3_exp_b_report.json").write_text(
        json.dumps({"fold_metrics": fold_metrics})
    )

    all_ids: list[str] = []
    cache_entries: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    folds_list: list[dict[str, Any]] = []
    rng = np.random.default_rng(42)

    idx = 0
    for fid in range(5):
        val_ids: list[str] = []
        for _ in range(n_per_fold):
            cid = f"train/M_{idx:03d}"
            grade = idx % 5
            idx += 1
            all_ids.append(cid)
            val_ids.append(cid)
            img = rng.integers(30, 210, size=(512, 512, 3), dtype=np.uint8)
            img[:40, :, :] = 0
            img_rel = f"cache/idrid_512/train/M_{idx-1:03d}.png"
            img_path = tmp_path / img_rel
            cv2.imwrite(str(img_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            cache_entries.append(
                {
                    "canonical_id": cid,
                    "split": "train",
                    "source_sha256": f"src_{cid}",
                    "cached_path": img_rel,
                    "cached_sha256": sha256_file(img_path),
                    "dr_grade": grade,
                }
            )
            oof_rows.append(
                {
                    "canonical_id": cid,
                    "fold": fid,
                    "logit_0": 0.4,
                    "logit_1": 0.1,
                    "logit_2": 0.2,
                    "logit_3": -0.1,
                    "logit_4": -0.2,
                    "pred_dr_grade": 0,
                    "raw_p_referable": 0.4,
                }
            )
        folds_list.append(
            {
                "fold": fid,
                "train_ids": [],
                "val_ids": val_ids,
                "train_sha256s": [],
                "val_sha256s": [f"src_{c}" for c in val_ids],
            }
        )

    for f in folds_list:
        va = set(f["val_ids"])
        f["train_ids"] = [c for c in all_ids if c not in va]
        f["train_sha256s"] = [f"src_{c}" for c in f["train_ids"]]

    (tmp_path / "cache" / "idrid_512" / "cache_manifest.json").write_text(
        json.dumps({"partition": "effective_train", "entries": cache_entries})
    )
    (tmp_path / "configs" / "cv_folds_403_seed2026.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "seed": 2026,
                "n_splits": 5,
                "total_n": len(all_ids),
                "fellow_eye_caveat": "No patient IDs.",
                "all_ids": all_ids,
                "all_sha256s": [f"src_{c}" for c in all_ids],
                "folds": folds_list,
            }
        )
    )
    pd.DataFrame(oof_rows).to_csv(tmp_path / "results" / "m3_exp_b_oof.csv", index=False)
    (tmp_path / "results" / "results_manifest.json").write_text(
        json.dumps(
            {"schema_version": 1, "runs": [{"run_id": "m3_prior", "artifacts": []}]},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(tmp_path), "init"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.name", "Test"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.email", "test@example.com"],
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "commit", "-m", "init micro repo"],
        check=True,
        capture_output=True,
    )
    return tmp_path, all_ids


def _patch_micro_env(monkeypatch: pytest.MonkeyPatch, micro_root: Path, all_ids: list[str]) -> None:
    records = [
        DatasetRecord(
            canonical_id=cid,
            split="train",
            image_path=micro_root / "dummy.jpg",
            sha256=f"src_{cid}",
            dr_grade=i % 5,
            referable_dr=(i % 5) >= 2,
        )
        for i, cid in enumerate(all_ids)
    ]

    class _ConstantModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = torch.tensor([0.4, 0.1, 0.2, -0.1, -0.2], dtype=torch.float32, device=x.device)
            return out.unsqueeze(0).expand(x.shape[0], -1).clone()

    monkeypatch.setattr(IDRiDAdapter, "load_partition", lambda self, p: records)
    monkeypatch.setattr(
        "retinagate.evaluation.m5_corruptions.load_verified_fold_checkpoint",
        lambda ckpt_path, expected_fold, expected_sha256, device: (
            _ConstantModel(),
            expected_sha256,
            {"fold": expected_fold, "best_epoch": 1, "best_val_ce_loss": 0.5},
        ),
    )
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)


def test_atomic_fold_persistence_stale_rejection_and_full_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    micro_root, all_ids = _build_micro_repo(tmp_path, n_per_fold=2)
    _patch_micro_env(monkeypatch, micro_root, all_ids)

    # Full mode runs paired bootstrap by default and saves atomic per-fold artifacts
    report = run_m5_evaluation(micro_root, mode="full", batch_size=4)
    assert report["status"] == "passed"
    assert report["mode"] == "full_oof_403_x_51"
    assert report["total_condition_rows"] == len(all_ids) * 51
    assert report["clean_m3_oof_parity"]["passed"] is True
    assert report["paired_bootstrap_ci"]["n_resamples"] == 2000
    assert (micro_root / "results" / "results_manifest.json").exists()
    assert "fellow_eye_caveat" in report["provenance"]
    assert "synthetic_512px_limitation" in report["provenance"]

    # Validate stale fold rejection (mutating corruption_spec_sha256 in fold_0_meta.json)
    # Remove full outputs and restore manifest so only fold artifacts remain for resume check.
    (micro_root / "results" / "m5" / "m5_robustness_report.json").unlink()
    (micro_root / "results" / "m5" / "m5_predictions_oof.csv.gz").unlink()
    subprocess.run(
        ["git", "-C", str(micro_root), "checkout", "--", "results/results_manifest.json"],
        check=True,
        capture_output=True,
    )

    pred0, meta0 = _fold_artifact_paths(micro_root, 0)
    assert pred0.exists() and meta0.exists()
    meta_data = json.loads(meta0.read_text())
    meta_data["corruption_spec_sha256"] = "stale_hash"
    _write_json_atomic(meta0, meta_data)

    with pytest.raises(AssertionError, match="Stale or mismatched fold_0"):
        run_m5_evaluation(micro_root, mode="full", batch_size=4, skip_bootstrap=True, resume=True)

    # Corrupt SHA detection
    meta_data["corruption_spec_sha256"] = corruption_spec_sha256()
    meta_data["predictions_sha256"] = "bad_sha"
    _write_json_atomic(meta0, meta_data)
    with pytest.raises(AssertionError, match="predictions SHA mismatch"):
        _try_load_verified_fold_artifact(
            pred0,
            meta0,
            _expected_fold_provenance_token(
                fold_id=0,
                expected_val_ids=meta_data["val_ids"],
                expected_ckpt_sha=meta_data["checkpoint_sha256"],
                nested_temperature=meta_data["nested_temperature"],
                pooled_temperature=meta_data["pooled_temperature"],
                cfg=M5EvalConfig(batch_size=4),
                spec_hashes={
                    k: meta_data[k]
                    for k in (
                        "data_manifest_hash",
                        "fold_config_hash",
                        "exclusion_manifest_hash",
                        "preprocess_spec_sha256",
                        "m3_config_sha256",
                        "m4_calibration_report_sha256",
                        "m4_policy_sha256",
                        "corruption_spec_sha256",
                    )
                },
            ),
        )

    # Interrupted fold recovery: remove fold 0 artifacts cleanly, resume folds 1..4
    pred0.unlink()
    meta0.unlink()
    resumed_rep = run_m5_evaluation(
        micro_root, mode="full", batch_size=4, skip_bootstrap=True, resume=True
    )
    assert resumed_rep["resumed_folds"] == [1, 2, 3, 4]
    assert resumed_rep["paired_bootstrap_ci"]["status"] == "intentionally_skipped_via_cli_flag"

    # Atomic csv write leaves no .tmp behind
    tmp_files = list((micro_root / "results" / "m5" / "folds").glob("*.tmp"))
    assert tmp_files == []
    _write_csv_gz_atomic(micro_root / "results" / "m5" / "atomic_check.csv.gz", pd.DataFrame())


def test_fail_closed_smoke_and_partial_full_never_register_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    micro_root, all_ids = _build_micro_repo(tmp_path, n_per_fold=2)
    _patch_micro_env(monkeypatch, micro_root, all_ids)

    # All-fail smoke: force image decode error
    manifest_path = micro_root / "results" / "results_manifest.json"
    before_sha = sha256_file(manifest_path)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("boom_image")

    monkeypatch.setattr(
        "retinagate.evaluation.m5_corruptions.evaluate_single_image_conditions", _boom
    )
    with pytest.raises(M5EvaluationError, match="failed_images_count=1"):
        run_m5_evaluation(micro_root, mode="smoke", batch_size=4)
    err = json.loads((micro_root / "results" / "m5" / "m5_error_report.json").read_text())
    assert err["status"] == "failed"
    assert err["registered_in_results_manifest"] is False
    assert sha256_file(manifest_path) == before_sha

    # Partial failure in full mode: 1 image fails -> refuses partial cohort & preserves manifest SHA
    import shutil

    shutil.rmtree(micro_root / "results" / "m5")
    monkeypatch.undo()
    _patch_micro_env(monkeypatch, micro_root, all_ids)
    orig_eval = evaluate_single_image_conditions

    def _fail_one(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("canonical_id") == "train/M_005":
            raise RuntimeError("partial_boom")
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(
        "retinagate.evaluation.m5_corruptions.evaluate_single_image_conditions", _fail_one
    )
    with pytest.raises(M5EvaluationError, match="failed_images_count=1"):
        run_m5_evaluation(micro_root, mode="full", batch_size=4, skip_bootstrap=True)
    assert not (micro_root / "results" / "m5" / "m5_robustness_report.json").exists()
    assert sha256_file(manifest_path) == before_sha


def test_wrong_fold_checkpoint_fails_clean_parity_and_preserves_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    micro_root, all_ids = _build_micro_repo(tmp_path, n_per_fold=2)
    _patch_micro_env(monkeypatch, micro_root, all_ids)
    manifest_path = micro_root / "results" / "results_manifest.json"
    before_sha = sha256_file(manifest_path)

    # First verify measure_clean_oof_parity rejects wrong-fold assignment directly
    m3_df = pd.read_csv(micro_root / "results" / "m3_exp_b_oof.csv")
    row0 = m3_df.iloc[0].to_dict()
    row0["fold"] = 1  # M_000 belongs to fold 0
    row0["raw_pred_dr_grade"] = int(row0["pred_dr_grade"])
    with pytest.raises(AssertionError, match="Fold mismatch"):
        measure_clean_oof_parity([row0], micro_root / "results" / "m3_exp_b_oof.csv", "cpu", 1)

    # Simulate loading wrong checkpoint weights for fold 0 (producing shifted logits)
    class _CorrectModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = torch.tensor([0.4, 0.1, 0.2, -0.1, -0.2], dtype=torch.float32, device=x.device)
            return out.unsqueeze(0).expand(x.shape[0], -1).clone()

    class _WrongFoldModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = torch.tensor([-1.5, 0.1, 1.8, -0.1, -0.2], dtype=torch.float32, device=x.device)
            return out.unsqueeze(0).expand(x.shape[0], -1).clone()

    monkeypatch.setattr(
        "retinagate.evaluation.m5_corruptions.load_verified_fold_checkpoint",
        lambda ckpt_path, expected_fold, expected_sha256, device: (
            _WrongFoldModel() if expected_fold == 0 else _CorrectModel(),
            expected_sha256,
            {"fold": expected_fold, "best_epoch": 1, "best_val_ce_loss": 0.5},
        ),
    )

    with pytest.raises(M5EvaluationError, match="clean_parity_failed"):
        run_m5_evaluation(micro_root, mode="full", batch_size=4, skip_bootstrap=True)

    err = json.loads((micro_root / "results" / "m5" / "m5_error_report.json").read_text())
    parity = err["partial_counts"]["clean_parity"]
    assert parity["passed"] is False
    outlier_ids = {o["canonical_id"] for o in parity["outliers"]}
    assert {"train/M_000", "train/M_001"} <= outlier_ids
    assert sha256_file(manifest_path) == before_sha


def test_full_mode_refuses_dirty_git_tree_while_smoke_allows_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    micro_root, all_ids = _build_micro_repo(tmp_path, n_per_fold=2)
    _patch_micro_env(monkeypatch, micro_root, all_ids)
    manifest_path = micro_root / "results" / "results_manifest.json"
    before_sha = sha256_file(manifest_path)

    # Make Git working tree dirty via untracked code/text file
    (micro_root / "dirty_uncommitted.txt").write_text("dirty\n", encoding="utf-8")

    with pytest.raises(M5EvaluationError, match="dirty Git working tree"):
        run_m5_evaluation(micro_root, mode="full", batch_size=4, skip_bootstrap=True)
    with pytest.raises(M5EvaluationError, match="dirty Git working tree"):
        run_m5_evaluation(micro_root, mode="full", batch_size=4, skip_bootstrap=True, resume=True)
    assert sha256_file(manifest_path) == before_sha

    # Smoke mode continues to run on dirty working tree
    smoke_rep = run_m5_evaluation(micro_root, mode="smoke", batch_size=4)
    assert smoke_rep["status"] == "passed"
    assert smoke_rep["provenance"]["git_working_tree_dirty"] is True


def test_cli_exits_nonzero_on_failure() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_m5_corruption_eval.py"),
            "--mode",
            "smoke",
            "--smoke-id",
            "train/NONEXISTENT_ID",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0


def test_m5_evaluation_never_touches_test_partitions_and_rejects_bad_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_test_ids(self: IDRiDAdapter) -> list[tuple[str, str]]:
        raise AssertionError("load_test_identifiers_only must never be called by M5 runner")

    monkeypatch.setattr(IDRiDAdapter, "load_test_identifiers_only", _forbid_test_ids)
    with pytest.raises(ValueError, match="mode must be"):
        run_m5_evaluation(REPO_ROOT, mode="invalid")


def test_full_mode_all_images_fail_fails_closed_and_preserves_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    micro_root, all_ids = _build_micro_repo(tmp_path, n_per_fold=2)
    _patch_micro_env(monkeypatch, micro_root, all_ids)
    manifest_path = micro_root / "results" / "results_manifest.json"
    before_sha = sha256_file(manifest_path)
    before_bytes = manifest_path.read_bytes()

    def _always_fail(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("forced_full_all_images_fail")

    monkeypatch.setattr(
        "retinagate.evaluation.m5_corruptions.evaluate_single_image_conditions",
        _always_fail,
    )
    with pytest.raises(M5EvaluationError, match="failed_images_count=10"):
        run_m5_evaluation(micro_root, mode="full", batch_size=4, skip_bootstrap=True)

    err = json.loads((micro_root / "results" / "m5" / "m5_error_report.json").read_text())
    assert err["status"] == "failed"
    assert err["mode"] == "full_failed"
    assert err["registered_in_results_manifest"] is False
    assert len(err["failed_or_skipped"]) == len(all_ids)
    assert err["partial_counts"]["completed_folds_count"] == 0
    assert err["partial_counts"]["clean_parity"] is None
    assert not (micro_root / "results" / "m5" / "m5_robustness_report.json").exists()
    assert not (micro_root / "results" / "m5" / "m5_predictions_oof.csv.gz").exists()
    assert sha256_file(manifest_path) == before_sha
    assert manifest_path.read_bytes() == before_bytes


def test_atomic_persistence_crash_injection_and_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Crash mid-replace preserves existing JSON target and cleans .tmp
    target_json = tmp_path / "existing.json"
    _write_json_atomic(target_json, {"ok": True, "step": 1})
    before_json_sha = sha256_file(target_json)
    orig_replace = os.replace

    def _crash_json_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if Path(dst) == target_json:
            raise OSError("simulated_crash_json_replace")
        orig_replace(src, dst)

    monkeypatch.setattr("retinagate.evaluation.m5_corruptions.os.replace", _crash_json_replace)
    with pytest.raises(OSError, match="simulated_crash_json_replace"):
        _write_json_atomic(target_json, {"ok": False, "step": 2})
    assert sha256_file(target_json) == before_json_sha
    assert list(tmp_path.glob("*.tmp")) == []
    assert list(tmp_path.glob(".*.tmp")) == []

    # 2. Crash during fold_1 atomic persistence leaves fold_0 intact, zero .tmp, and recovers
    micro_root, all_ids = _build_micro_repo(tmp_path / "repo", n_per_fold=2)
    monkeypatch.undo()
    _patch_micro_env(monkeypatch, micro_root, all_ids)
    manifest_path = micro_root / "results" / "results_manifest.json"
    before_sha = sha256_file(manifest_path)

    def _crash_fold1_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if Path(dst).name == "fold_1_predictions.csv.gz":
            raise OSError("simulated_crash_fold1_replace")
        orig_replace(src, dst)

    monkeypatch.setattr("retinagate.evaluation.m5_corruptions.os.replace", _crash_fold1_replace)
    with pytest.raises(OSError, match="simulated_crash_fold1_replace"):
        run_m5_evaluation(micro_root, mode="full", batch_size=4, skip_bootstrap=True)

    folds_dir = micro_root / "results" / "m5" / "folds"
    fold0_pred, fold0_meta = _fold_artifact_paths(micro_root, 0)
    fold1_pred, fold1_meta = _fold_artifact_paths(micro_root, 1)
    assert fold0_pred.exists() and fold0_meta.exists()
    assert not fold1_pred.exists() and not fold1_meta.exists()
    assert list(folds_dir.glob("*.tmp")) == []
    assert list(folds_dir.glob(".*.tmp")) == []
    assert not (micro_root / "results" / "m5" / "m5_robustness_report.json").exists()
    assert sha256_file(manifest_path) == before_sha

    monkeypatch.setattr("retinagate.evaluation.m5_corruptions.os.replace", orig_replace)
    rep = run_m5_evaluation(
        micro_root, mode="full", batch_size=4, skip_bootstrap=True, resume=True
    )
    assert rep["status"] == "passed"
    assert rep["resumed_folds"] == [0]
    assert rep["total_condition_rows"] == len(all_ids) * 51
    assert rep["experiment"] == "m5_exp_b_5class_weighted_ce_robustness"
    assert rep["coral_evaluated"] is False
    assert list(folds_dir.glob("*.tmp")) == []
    assert list(folds_dir.glob(".*.tmp")) == []


def test_cli_subprocess_bootstrap_default_and_skip_flag(tmp_path: Path) -> None:
    patch_dir = tmp_path / "site_patch"
    patch_dir.mkdir(parents=True, exist_ok=True)
    (patch_dir / "sitecustomize.py").write_text(
        "\n".join(
            [
                "import os",
                "from pathlib import Path",
                "import torch",
                "import torch.nn as nn",
                "import retinagate.evaluation.m5_corruptions as m5c",
                "from retinagate.data import DatasetRecord, IDRiDAdapter",
                "",
                "micro_root = Path(os.environ['M5_TEST_MICRO_ROOT'])",
                "all_ids = os.environ['M5_TEST_ALL_IDS'].split(',')",
                "records = [",
                "    DatasetRecord(",
                "        canonical_id=cid,",
                "        split='train',",
                "        image_path=micro_root / 'dummy.jpg',",
                "        sha256=f'src_{cid}',",
                "        dr_grade=i % 5,",
                "        referable_dr=(i % 5) >= 2,",
                "    )",
                "    for i, cid in enumerate(all_ids)",
                "]",
                "",
                "class _ConstantModel(nn.Module):",
                "    def forward(self, x: torch.Tensor) -> torch.Tensor:",
                "        out = torch.tensor(",
                "            [0.4, 0.1, 0.2, -0.1, -0.2], dtype=torch.float32, device=x.device",
                "        )",
                "        return out.unsqueeze(0).expand(x.shape[0], -1).clone()",
                "",
                "IDRiDAdapter.load_partition = lambda self, p: records",
                "m5c.load_verified_fold_checkpoint = (",
                "    lambda ckpt_path, expected_fold, expected_sha256, device: (",
                "        _ConstantModel(),",
                "        expected_sha256,",
                "        {'fold': expected_fold, 'best_epoch': 1, 'best_val_ce_loss': 0.5},",
                "    )",
                ")",
                "torch.backends.mps.is_available = lambda: False",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    def _prepare_cli_repo(repo_dir: Path) -> tuple[Path, list[str]]:
        repo_dir.mkdir(parents=True, exist_ok=True)
        root, ids = _build_micro_repo(repo_dir, n_per_fold=2)
        scripts_dir = root / "scripts"
        scripts_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "scripts" / "run_m5_corruption_eval.py", scripts_dir)
        shutil.copy2(REPO_ROOT / "scripts" / "check_disk.py", scripts_dir)
        subprocess.run(["git", "-C", str(root), "add", "-A"], check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(root), "commit", "-m", "add cli scripts"],
            check=True,
            capture_output=True,
        )
        return root, ids

    def _run_cli(
        root: Path, ids: list[str], extra_args: list[str]
    ) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{patch_dir}{os.pathsep}{REPO_ROOT / 'src'}"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["M5_TEST_MICRO_ROOT"] = str(root)
        env["M5_TEST_ALL_IDS"] = ",".join(ids)
        return subprocess.run(
            [
                sys.executable,
                str(root / "scripts" / "run_m5_corruption_eval.py"),
                "--mode",
                "full",
                "--batch-size",
                "4",
                *extra_args,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    repo_default, ids_default = _prepare_cli_repo(tmp_path / "cli_default")
    proc_default = _run_cli(repo_default, ids_default, [])
    assert proc_default.returncode == 0, proc_default.stderr
    rep_default = json.loads(
        (repo_default / "results" / "m5" / "m5_robustness_report.json").read_text()
    )
    assert rep_default["experiment"] == "m5_exp_b_5class_weighted_ce_robustness"
    assert rep_default["coral_evaluated"] is False
    assert rep_default["paired_bootstrap_ci"]["method"] == "paired_stratified_percentile_bootstrap"
    assert rep_default["paired_bootstrap_ci"]["n_resamples"] == 2000
    assert len(rep_default["paired_bootstrap_ci"]["conditions"]) == 51
    assert len(rep_default["paired_bootstrap_ci"]["paired_delta_vs_clean"]) == 50

    repo_skip, ids_skip = _prepare_cli_repo(tmp_path / "cli_skip")
    proc_skip = _run_cli(repo_skip, ids_skip, ["--skip-bootstrap"])
    assert proc_skip.returncode == 0, proc_skip.stderr
    rep_skip = json.loads(
        (repo_skip / "results" / "m5" / "m5_robustness_report.json").read_text()
    )
    assert rep_skip["experiment"] == "m5_exp_b_5class_weighted_ce_robustness"
    assert rep_skip["coral_evaluated"] is False
    assert rep_skip["paired_bootstrap_ci"]["status"] == "intentionally_skipped_via_cli_flag"
    assert rep_skip["paired_bootstrap_ci"]["n_resamples"] == 0


def test_resume_with_all_five_finished_folds_skips_inference_to_combine_and_bootstrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    micro_root, all_ids = _build_micro_repo(tmp_path, n_per_fold=2)
    _patch_micro_env(monkeypatch, micro_root, all_ids)

    # First run completes all 5 per-fold artifacts cleanly (skipping bootstrap for speed).
    first_rep = run_m5_evaluation(micro_root, mode="full", batch_size=4, skip_bootstrap=True)
    assert first_rep["status"] == "passed"

    # Remove final combined outputs and restore manifest so only all 5 fold artifacts remain.
    (micro_root / "results" / "m5" / "m5_robustness_report.json").unlink()
    (micro_root / "results" / "m5" / "m5_predictions_oof.csv.gz").unlink()
    subprocess.run(
        ["git", "-C", str(micro_root), "checkout", "--", "results/results_manifest.json"],
        check=True,
        capture_output=True,
    )

    def _forbid_recompute(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Finished folds must skip straight to combine + bootstrap on resume")

    monkeypatch.setattr(
        "retinagate.evaluation.m5_corruptions.evaluate_single_image_conditions",
        _forbid_recompute,
    )

    resumed_rep = run_m5_evaluation(micro_root, mode="full", batch_size=4, resume=True)
    assert resumed_rep["status"] == "passed"
    assert resumed_rep["resumed_folds"] == [0, 1, 2, 3, 4]
    assert resumed_rep["total_condition_rows"] == len(all_ids) * 51
    assert resumed_rep["paired_bootstrap_ci"]["n_resamples"] == 2000
    assert (micro_root / "results" / "m5" / "m5_predictions_oof.csv.gz").exists()
    assert (micro_root / "results" / "m5" / "m5_robustness_report.json").exists()
