#!/usr/bin/env python3
"""M6: Calibration, multi-score nested selective prediction, and quality-corruption probe."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import check_disk  # noqa: E402
from retinagate.calibration import (  # noqa: E402
    UNCERTAINTY_SCORE_NAMES,
    bootstrap_binary_selective_ci,
    compute_all_uncertainty_scores,
    evaluate_calibration,
    fit_temperature_scaling,
    run_nested_calibration_and_abstention,
)
from retinagate.corruptions import (  # noqa: E402
    CORRUPTION_FAMILIES,
    SEVERITY_LEVELS,
    derive_corruption_seed,
)
from retinagate.corruptions.synthetic import apply_corruption  # noqa: E402
from retinagate.metrics import (  # noqa: E402
    compute_multiclass_metrics,
    compute_referable_metrics,
    referable_probs_from_5class,
    softmax_np,
)
from retinagate.quality import compute_quality_diagnostics  # noqa: E402
from retinagate.results import current_git_sha, sha256_file, update_results_manifest  # noqa: E402
from retinagate.selective import (  # noqa: E402
    compute_risk_coverage_for_score,
    select_operating_threshold_from_curve,
)


def _validate_dev_oof_alignment(
    oof_df: pd.DataFrame,
    cache_manifest: dict[str, Any],
    cv_folds: dict[str, Any],
) -> None:
    if cache_manifest.get("partition") != "effective_train":
        raise AssertionError("M6 may inspect effective_train cache only.")

    expected_sha = {
        str(e["canonical_id"]): str(e["source_sha256"]) for e in cache_manifest["entries"]
    }
    if len(oof_df) != len(expected_sha) or oof_df["canonical_id"].nunique() != len(expected_sha):
        raise AssertionError(f"Expected {len(expected_sha)} unique OOF rows, got {len(oof_df)}")

    fold_by_id: dict[str, int] = {}
    for f_entry in cv_folds["folds"]:
        fid = int(f_entry["fold"])
        for cid in f_entry["val_ids"]:
            fold_by_id[str(cid)] = fid

    for _, row in oof_df.iterrows():
        cid = str(row["canonical_id"])
        if cid not in expected_sha:
            raise AssertionError(f"Unexpected canonical_id in OOF table: {cid}")
        if str(row["source_sha256"]) != expected_sha[cid]:
            raise AssertionError(f"Source SHA mismatch for {cid}")
        if int(row["fold"]) != fold_by_id[cid]:
            raise AssertionError(f"Fold mismatch for {cid}: {row['fold']} != {fold_by_id[cid]}")


def _bootstrap_calibration_ci(
    logits_raw: np.ndarray,
    logits_nested: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
    n_resamples: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """2,000-resample grade-stratified bootstrap CI for raw and nested calibration metrics."""
    rng = np.random.default_rng(seed)
    strata = [np.where(y_true == g)[0] for g in range(5)]

    metric_keys = (
        "nll_multiclass",
        "brier_multiclass",
        "brier_referable",
        "ece_top_class",
        "ece_referable",
    )
    samples_raw: dict[str, list[float]] = {k: [] for k in metric_keys}
    samples_cal: dict[str, list[float]] = {k: [] for k in metric_keys}

    for _ in range(n_resamples):
        idx = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata if len(s)])
        ev_raw = evaluate_calibration(logits_raw[idx], y_true[idx], temperature=1.0, n_bins=n_bins)[
            "raw"
        ]
        ev_cal = evaluate_calibration(
            logits_nested[idx], y_true[idx], temperature=1.0, n_bins=n_bins
        )["calibrated"]
        samples_raw["nll_multiclass"].append(ev_raw["nll_multiclass"])
        samples_raw["brier_multiclass"].append(ev_raw["brier_multiclass"])
        samples_raw["brier_referable"].append(ev_raw["brier_referable"])
        samples_raw["ece_top_class"].append(ev_raw["ece_top_class"]["ece"])
        samples_raw["ece_referable"].append(ev_raw["ece_referable"]["ece"])

        samples_cal["nll_multiclass"].append(ev_cal["nll_multiclass"])
        samples_cal["brier_multiclass"].append(ev_cal["brier_multiclass"])
        samples_cal["brier_referable"].append(ev_cal["brier_referable"])
        samples_cal["ece_top_class"].append(ev_cal["ece_top_class"]["ece"])
        samples_cal["ece_referable"].append(ev_cal["ece_referable"]["ece"])

    def _summ(arr_list: list[float]) -> dict[str, float]:
        arr = np.asarray(arr_list, dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "ci_low": float(np.percentile(arr, 2.5)),
            "ci_high": float(np.percentile(arr, 97.5)),
        }

    return {
        "n_resamples": n_resamples,
        "seed": seed,
        "raw": {k: _summ(samples_raw[k]) for k in metric_keys},
        "calibrated_nested": {k: _summ(samples_cal[k]) for k in metric_keys},
        "delta_nested_minus_raw": {
            k: _summ(
                (
                    np.asarray(samples_cal[k], dtype=np.float64)
                    - np.asarray(samples_raw[k], dtype=np.float64)
                ).tolist()
            )
            for k in metric_keys
        },
    }


def _select_stratified_probe_ids(
    cv_folds: dict[str, Any],
    grades_by_id: dict[str, int],
    n_per_fold: int = 16,
) -> list[str]:
    """Pick deterministic grade-balanced dev canonical IDs (80 total) for quality probe."""
    selected: list[str] = []
    for f_entry in cv_folds["folds"]:
        val_ids = sorted(str(cid) for cid in f_entry["val_ids"])
        by_grade: dict[int, list[str]] = {g: [] for g in range(5)}
        for cid in val_ids:
            by_grade[grades_by_id[cid]].append(cid)
        # Round-robin across DR grades 0..4 to preserve exact fold & class spread
        fold_pick: list[str] = []
        idx = 0
        while len(fold_pick) < n_per_fold:
            added = False
            for g in range(5):
                if idx < len(by_grade[g]):
                    fold_pick.append(by_grade[g][idx])
                    added = True
                    if len(fold_pick) >= n_per_fold:
                        break
            if not added:
                break
            idx += 1
        selected.extend(fold_pick)
    return sorted(selected)


def _run_quality_corruption_probe(
    repo_root: Path,
    cache_manifest: dict[str, Any],
    cv_folds: dict[str, Any],
    m5_pred_path: Path,
    clean_qual_df: pd.DataFrame,
    base_seed: int = 2026,
    frozen_uncertainty_threshold: float = 0.25,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute quality diagnostics on 80 dev images x 51 M5 conditions & join M5 predictions."""
    entries_by_id = {str(e["canonical_id"]): e for e in cache_manifest["entries"]}
    grades_by_id = {cid: int(e["dr_grade"]) for cid, e in entries_by_id.items()}
    probe_ids = _select_stratified_probe_ids(cv_folds, grades_by_id, n_per_fold=16)

    m5_df = pd.read_csv(m5_pred_path)
    m5_sub = m5_df[m5_df["canonical_id"].isin(probe_ids)].copy()
    m5_lookup = {
        (str(r["canonical_id"]), str(r["corruption_family"]), int(r["severity"])): r
        for _, r in m5_sub.iterrows()
    }

    rows: list[dict[str, Any]] = []
    for cid in probe_ids:
        entry = entries_by_id[cid]
        img_path = repo_root / str(entry["cached_path"])
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(img_path)
        clean_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Clean
        q_clean = compute_quality_diagnostics(clean_rgb)
        m5_row = m5_lookup[(cid, "clean", 0)]
        p_ref = float(m5_row["cal_nested_p_referable"])
        y_ref = bool(m5_row["true_referable"])
        pred_ref = p_ref >= 0.5
        unc_ref = float(m5_row["cal_nested_uncertainty_referable"])
        rows.append(
            {
                "canonical_id": cid,
                "condition": "clean",
                "corruption_family": "clean",
                "severity": 0,
                "true_dr_grade": int(m5_row["true_dr_grade"]),
                "true_referable": y_ref,
                "cal_nested_p_referable": p_ref,
                "cal_nested_uncertainty_referable": unc_ref,
                "referable_error": bool(pred_ref != y_ref),
                **q_clean,
            }
        )

        # 50 corrupted conditions per probe image
        for fam in CORRUPTION_FAMILIES:
            paired_seed = derive_corruption_seed(cid, fam, base_seed=base_seed)
            for sev in SEVERITY_LEVELS:
                corr_rgb = apply_corruption(clean_rgb, fam, sev, seed=paired_seed)
                q_c = compute_quality_diagnostics(corr_rgb)
                m5_r = m5_lookup[(cid, fam, int(sev))]
                p_r = float(m5_r["cal_nested_p_referable"])
                y_r = bool(m5_r["true_referable"])
                u_r = float(m5_r["cal_nested_uncertainty_referable"])
                rows.append(
                    {
                        "canonical_id": cid,
                        "condition": "corrupted",
                        "corruption_family": fam,
                        "severity": int(sev),
                        "true_dr_grade": int(m5_r["true_dr_grade"]),
                        "true_referable": y_r,
                        "cal_nested_p_referable": p_r,
                        "cal_nested_uncertainty_referable": u_r,
                        "referable_error": bool((p_r >= 0.5) != y_r),
                        **q_c,
                    }
                )

    probe_df = pd.DataFrame(rows)

    # Clean dev empirical reference bounds (computed on all 403 clean images)
    p05_blur = float(np.percentile(clean_qual_df["blur_laplacian_var"], 5))
    p01_blur = float(np.percentile(clean_qual_df["blur_laplacian_var"], 1))
    p05_luma = float(np.percentile(clean_qual_df["exposure_mean_luma"], 5))
    p95_luma = float(np.percentile(clean_qual_df["exposure_mean_luma"], 95))
    p95_glare = float(np.percentile(clean_qual_df["glare_saturated_fraction"], 95))
    p99_glare = float(np.percentile(clean_qual_df["glare_saturated_fraction"], 99))

    # Evaluate transparent rule flag on probe (clean vs corrupted)
    quality_flag = (
        (probe_df["blur_laplacian_var"] < p05_blur)
        | (probe_df["exposure_mean_luma"] < p05_luma)
        | (probe_df["exposure_mean_luma"] > p95_luma)
        | (probe_df["glare_saturated_fraction"] > p95_glare)
    )
    unc_ans = probe_df["cal_nested_uncertainty_referable"] <= frozen_uncertainty_threshold
    joint_ans = unc_ans & (~quality_flag)

    corrupted_mask = probe_df["condition"] == "corrupted"
    by_family_s5: dict[str, Any] = {}
    for fam in CORRUPTION_FAMILIES:
        sub = probe_df[(probe_df["corruption_family"] == fam) & (probe_df["severity"] == 5)]
        f_sub = quality_flag[sub.index]
        u_sub = unc_ans[sub.index]
        j_sub = joint_ans[sub.index]
        err_sub = sub["referable_error"]
        by_family_s5[fam] = {
            "n": int(len(sub)),
            "blur_laplacian_var_median": float(np.median(sub["blur_laplacian_var"])),
            "exposure_mean_luma_median": float(np.median(sub["exposure_mean_luma"])),
            "glare_saturated_fraction_median": float(np.median(sub["glare_saturated_fraction"])),
            "quality_flag_rate": float(np.mean(f_sub)),
            "uncertainty_only_coverage": float(np.mean(u_sub)),
            "uncertainty_only_risk": (float(np.mean(err_sub[u_sub])) if np.any(u_sub) else None),
            "joint_coverage": float(np.mean(j_sub)),
            "joint_risk": float(np.mean(err_sub[j_sub])) if np.any(j_sub) else None,
        }

    corr_u = unc_ans[corrupted_mask]
    corr_j = joint_ans[corrupted_mask]
    corr_err = probe_df.loc[corrupted_mask, "referable_error"]
    clean_mask = probe_df["condition"] == "clean"
    clean_u = unc_ans[clean_mask]
    clean_j = joint_ans[clean_mask]
    clean_err = probe_df.loc[clean_mask, "referable_error"]

    summary = {
        "n_probe_images": len(probe_ids),
        "n_probe_rows": int(len(probe_df)),
        "is_learned_gradability_model": False,
        "clean_403_reference_bounds_p05_p95": {
            "blur_laplacian_var_p01": p01_blur,
            "blur_laplacian_var_p05": p05_blur,
            "exposure_mean_luma_p05": p05_luma,
            "exposure_mean_luma_p95": p95_luma,
            "glare_saturated_fraction_p95": p95_glare,
            "glare_saturated_fraction_p99": p99_glare,
        },
        "clean_probe_slice": {
            "n": int(np.sum(clean_mask)),
            "quality_flag_rate": float(np.mean(quality_flag[clean_mask])),
            "uncertainty_only_coverage": float(np.mean(clean_u)),
            "uncertainty_only_risk": (
                float(np.mean(clean_err[clean_u])) if np.any(clean_u) else None
            ),
            "joint_coverage": float(np.mean(clean_j)),
            "joint_risk": float(np.mean(clean_err[clean_j])) if np.any(clean_j) else None,
        },
        "corrupted_probe_all_50": {
            "n": int(np.sum(corrupted_mask)),
            "quality_flag_rate": float(np.mean(quality_flag[corrupted_mask])),
            "uncertainty_only_coverage": float(np.mean(corr_u)),
            "uncertainty_only_risk": float(np.mean(corr_err[corr_u])) if np.any(corr_u) else None,
            "joint_coverage": float(np.mean(corr_j)),
            "joint_risk": float(np.mean(corr_err[corr_j])) if np.any(corr_j) else None,
        },
        "severity_5_by_family": by_family_s5,
        "limitation_note": (
            "Heuristic quality bounds reflect empirical IDRiD effective_train percentiles "
            "at 512x512, not clinical gradability. Note that additive Gaussian noise elevates "
            "Laplacian variance (blur_laplacian_var increases instead of dropping), so this "
            "blur/exposure/glare rule does not isolate additive noise without noise estimation."
        ),
    }
    return summary, probe_df


def _make_m6_plot(
    cal_raw: dict[str, Any],
    cal_nested: dict[str, Any],
    t_pooled: float,
    score_rcs: dict[str, dict[str, Any]],
    probe_df: pd.DataFrame,
    fig_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))

    # Panel 1: Referable DR Reliability (Raw vs Nested T_f)
    ax0 = axes[0]
    raw_bins = cal_raw["ece_referable"]["bins"]
    cal_bins = cal_nested["ece_referable"]["bins"]
    ax0.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect")
    ax0.plot(
        [b["mean_confidence"] for b in raw_bins],
        [b["empirical_rate"] for b in raw_bins],
        "o-",
        color="#b45309",
        label=f"Raw (ECE={cal_raw['ece_referable']['ece']:.4f})",
    )
    ax0.plot(
        [b["mean_confidence"] for b in cal_bins],
        [b["empirical_rate"] for b in cal_bins],
        "s-",
        color="#0f766e",
        label=f"Nested T_f (ECE={cal_nested['ece_referable']['ece']:.4f}, pooled T={t_pooled:.3f})",
    )
    ax0.set_title("M6 OOF Referable Reliability (10 Equal-Mass Bins)")
    ax0.set_xlabel("Mean P(referable DR)")
    ax0.set_ylabel("Empirical Referable Rate")
    ax0.grid(alpha=0.25)
    ax0.legend(fontsize=8)

    # Panel 2: Multi-Score Referable Risk-Coverage (Nested Calibrated OOF)
    ax1 = axes[1]
    palette = {
        "referable_boundary": "#0f766e",
        "binary_referable_entropy_norm": "#0369a1",
        "predictive_entropy_norm": "#7c3aed",
        "max_prob_complement": "#b45309",
    }
    for sname, rc in score_rcs.items():
        covs = [pt["coverage"] for pt in rc["curve"]]
        risks = [pt["selective_risk"] for pt in rc["curve"]]
        ax1.plot(
            covs,
            risks,
            linewidth=1.8,
            color=palette.get(sname, "#334155"),
            label=f"{sname} (AURC={rc['aurc']:.4f})",
        )
    ax1.set_title("M6 Referable Risk-Coverage by Uncertainty Score")
    ax1.set_xlabel("Coverage")
    ax1.set_ylabel("Selective Risk (Referable Error)")
    ax1.set_xlim(0.05, 1.02)
    ax1.set_ylim(0.0, 0.14)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.5)

    # Panel 3: Corrupted Probe Blur Laplacian Variance (Clean vs Blur vs Noise)
    ax2 = axes[2]
    clean_vals = probe_df[probe_df["condition"] == "clean"]["blur_laplacian_var"]
    g5_vals = probe_df[
        (probe_df["corruption_family"] == "gaussian_blur") & (probe_df["severity"] == 5)
    ]["blur_laplacian_var"]
    n5_vals = probe_df[
        (probe_df["corruption_family"] == "additive_noise") & (probe_df["severity"] == 5)
    ]["blur_laplacian_var"]
    ax2.boxplot(
        [clean_vals.to_numpy(), g5_vals.to_numpy(), n5_vals.to_numpy()],
        tick_labels=["Clean", "GaussBlur s5", "AddNoise s5"],
        showfliers=False,
    )
    ax2.set_yscale("log")
    ax2.set_title("M6 Quality Heuristic Signal: Blur vs. Additive Noise")
    ax2.set_ylabel("blur_laplacian_var (log scale)")
    ax2.grid(alpha=0.25)

    fig.suptitle(
        "RetinaGate M6: Calibration, Selective Abstention & Quality Probe (Dev OOF, N=403)"
    )
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def main() -> int:
    ok, stats = check_disk.check_disk(REPO_ROOT, required_gib=0.10, min_free_gib=1.5)
    print(
        f"Disk check ({REPO_ROOT}): free={stats['free_gib']:.2f} GiB, "
        f"projected={stats['projected_free_gib']:.2f} GiB",
        flush=True,
    )
    if not ok:
        print("ABORT: Insufficient free disk space (< 1.5 GiB).", file=sys.stderr)
        return 1

    cfg_m4_path = REPO_ROOT / "configs" / "m4_calibration_selective.json"
    cfg_m3_path = REPO_ROOT / "configs" / "m3_exp_b_finetune.json"
    cv_folds_path = REPO_ROOT / "configs" / "cv_folds_403_seed2026.json"
    cache_manifest_path = REPO_ROOT / "cache" / "idrid_512" / "cache_manifest.json"
    preprocess_spec_path = REPO_ROOT / "configs" / "preprocess_spec.json"
    oof_path = REPO_ROOT / "results" / "m3_exp_b_oof.csv"
    clean_qual_path = REPO_ROOT / "results" / "m4_quality_diagnostics_dev.csv"
    m5_pred_path = REPO_ROOT / "results" / "m5" / "m5_predictions_oof.csv.gz"
    m3_report_path = REPO_ROOT / "results" / "m3_exp_b_report.json"

    cfg_m4 = json.loads(cfg_m4_path.read_text(encoding="utf-8"))
    cfg_m3 = json.loads(cfg_m3_path.read_text(encoding="utf-8"))
    cv_folds = json.loads(cv_folds_path.read_text(encoding="utf-8"))
    cache_manifest = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
    m3_report = json.loads(m3_report_path.read_text(encoding="utf-8"))

    # Verify M3 Exp B fold checkpoints intact
    checkpoint_provenance: list[dict[str, Any]] = []
    for fm in m3_report["fold_metrics"]:
        ckpt_p = REPO_ROOT / str(fm["checkpoint_path"])
        actual_sha = sha256_file(ckpt_p)
        if actual_sha != str(fm["checkpoint_sha256"]):
            raise AssertionError(f"Checkpoint SHA mismatch for {ckpt_p}")
        checkpoint_provenance.append(
            {
                "fold": int(fm["fold"]),
                "path": str(fm["checkpoint_path"]),
                "sha256": actual_sha,
                "best_epoch": int(fm["best_epoch"]),
                "best_val_ce_loss": float(fm["best_val_ce_loss"]),
            }
        )
    best_fold_ckpt = min(checkpoint_provenance, key=lambda x: x["best_val_ce_loss"])

    oof_df = pd.read_csv(oof_path).sort_values("canonical_id").reset_index(drop=True)
    _validate_dev_oof_alignment(oof_df, cache_manifest, cv_folds)
    clean_qual_df = pd.read_csv(clean_qual_path).sort_values("canonical_id").reset_index(drop=True)

    logits = oof_df[["logit_0", "logit_1", "logit_2", "logit_3", "logit_4"]].to_numpy(
        dtype=np.float64
    )
    y_true = oof_df["true_dr_grade"].to_numpy(dtype=int)
    folds = oof_df["fold"].to_numpy(dtype=int)
    t_bounds = (float(cfg_m4["temperature_bounds"][0]), float(cfg_m4["temperature_bounds"][1]))
    n_bins = int(cfg_m4["ece_n_bins"])
    decision_thr = float(cfg_m4["referable_decision_threshold"])
    rule = cfg_m4["abstention_selection_rule"]
    min_cov = float(rule["min_coverage"])
    max_risk = float(rule["target_max_selective_risk"])
    fallback_cov = float(rule["fallback_target_coverage"])

    # 1. Calibration (raw vs pooled T vs strictly nested LOFO T_f)
    t_pooled = fit_temperature_scaling(logits, y_true, t_bounds=t_bounds)
    pooled_cal_full = evaluate_calibration(logits, y_true, temperature=t_pooled, n_bins=n_bins)

    # 2. Nested calibration + image-level nested LOFO threshold selection across all 4 scores
    nested_by_score_ref: dict[str, dict[str, Any]] = {}
    for sname in UNCERTAINTY_SCORE_NAMES:
        res = run_nested_calibration_and_abstention(
            logits=logits,
            y_true_grade=y_true,
            folds=folds,
            score_name=sname,
            t_bounds=t_bounds,
            n_bins=n_bins,
            min_coverage=min_cov,
            max_selective_risk=max_risk,
            fallback_coverage=fallback_cov,
            decision_threshold=decision_thr,
            task="referable",
        )
        nested_probs_here = softmax_np(res["nested_scaled_logits"])
        sel_ci = bootstrap_binary_selective_ci(
            y_true_grade=y_true,
            p_referable=referable_probs_from_5class(nested_probs_here),
            abstain_mask=res["nested_abstain_mask"],
            decision_threshold=decision_thr,
            n_resamples=2000,
            seed=2026,
        )
        res["nested_selective_bootstrap_ci"] = sel_ci
        nested_by_score_ref[sname] = res

    # Multiclass selective accuracy risk-coverage for max_prob and predictive_entropy
    primary_nested = nested_by_score_ref["referable_boundary"]
    nested_scaled_logits = primary_nested["nested_scaled_logits"]
    nested_probs = softmax_np(nested_scaled_logits)
    nested_pred_grade = np.argmax(nested_probs, axis=1)
    nested_p_ref = referable_probs_from_5class(nested_probs)
    nested_scores = compute_all_uncertainty_scores(nested_probs)

    mc_score_rcs: dict[str, Any] = {}
    for sname in ("max_prob_complement", "predictive_entropy_norm"):
        rc_mc = compute_risk_coverage_for_score(
            y_true_grade=y_true,
            pred_grade=nested_pred_grade,
            p_referable=nested_p_ref,
            uncertainty_scores=nested_scores[sname],
            score_name=sname,
            decision_threshold=decision_thr,
            task="multiclass",
        )
        mc_score_rcs[sname] = {
            "aurc": rc_mc["aurc"],
            "oracle_aurc": rc_mc["oracle_aurc"],
            "e_aurc": rc_mc["e_aurc"],
            "fixed_coverage_points": rc_mc["fixed_coverage_points"],
        }

    # Pooled dev-fit comparison (exploratory dev-fit, not image-level nested LOFO)
    pooled_probs = softmax_np(logits / t_pooled)
    pooled_p_ref = referable_probs_from_5class(pooled_probs)
    pooled_scores = compute_all_uncertainty_scores(pooled_probs)
    pooled_score_summary: dict[str, Any] = {}
    for sname in UNCERTAINTY_SCORE_NAMES:
        rc_p = compute_risk_coverage_for_score(
            y_true_grade=y_true,
            pred_grade=np.argmax(pooled_probs, axis=1),
            p_referable=pooled_p_ref,
            uncertainty_scores=pooled_scores[sname],
            score_name=sname,
            decision_threshold=decision_thr,
            task="referable",
        )
        sel_p = select_operating_threshold_from_curve(rc_p, min_cov, max_risk, fallback_cov)
        pooled_score_summary[sname] = {
            "aurc": rc_p["aurc"],
            "e_aurc": rc_p["e_aurc"],
            "fixed_coverage_points": rc_p["fixed_coverage_points"],
            "selected_operating_point": sel_p,
        }

    cal_bootstrap_ci = _bootstrap_calibration_ci(
        logits_raw=logits,
        logits_nested=nested_scaled_logits,
        y_true=y_true,
        n_bins=n_bins,
        n_resamples=2000,
        seed=2026,
    )

    # Frozen policy threshold: median of strictly nested per-fold thresholds tau_f for primary score
    frozen_primary_threshold = float(primary_nested["threshold_median"])

    # 3. Quality diagnostics + corruption probe (80 dev images x 51 conditions)
    qual_probe_summary, probe_df = _run_quality_corruption_probe(
        repo_root=REPO_ROOT,
        cache_manifest=cache_manifest,
        cv_folds=cv_folds,
        m5_pred_path=m5_pred_path,
        clean_qual_df=clean_qual_df,
        base_seed=2026,
        frozen_uncertainty_threshold=frozen_primary_threshold,
    )
    probe_csv_path = REPO_ROOT / "results" / "m6_quality_corruption_probe.csv"
    probe_df.to_csv(probe_csv_path, index=False)

    # Save enriched OOF table (403 rows)
    out_oof = oof_df.copy()
    for g in range(5):
        out_oof[f"cal_nested_prob_{g}"] = nested_probs[:, g]
        out_oof[f"cal_pooled_prob_{g}"] = pooled_probs[:, g]
    out_oof["cal_nested_p_referable"] = nested_p_ref
    out_oof["cal_pooled_p_referable"] = pooled_p_ref
    for sname in UNCERTAINTY_SCORE_NAMES:
        out_oof[f"unc_nested_{sname}"] = nested_scores[sname]
        out_oof[f"abstain_nested_oof_{sname}"] = nested_by_score_ref[sname]["nested_abstain_mask"]
    oof_out_path = REPO_ROOT / "results" / "m6_oof_predictions.csv"
    out_oof.to_csv(oof_out_path, index=False)

    # Figure
    fig_path = REPO_ROOT / "results" / "figures" / "m6_calibration_selective.png"
    _make_m6_plot(
        cal_raw=pooled_cal_full["raw"],
        cal_nested=primary_nested["calibration"],
        t_pooled=t_pooled,
        score_rcs={
            s: nested_by_score_ref[s]["nested_risk_coverage"] for s in UNCERTAINTY_SCORE_NAMES
        },
        probe_df=probe_df,
        fig_path=fig_path,
    )

    # Strip large arrays from JSON report
    nested_json_summary: dict[str, Any] = {}
    for sname, r in nested_by_score_ref.items():
        nested_json_summary[sname] = {
            k: v
            for k, v in r.items()
            if k not in {"nested_scaled_logits", "nested_abstain_mask", "nested_uncertainty"}
        }

    raw_ref_m = compute_referable_metrics(y_true, referable_probs_from_5class(softmax_np(logits)))
    cal_ref_m = compute_referable_metrics(y_true, nested_p_ref)
    mc_raw_m = compute_multiclass_metrics(y_true, np.argmax(softmax_np(logits), axis=1))
    mc_cal_m = compute_multiclass_metrics(y_true, nested_pred_grade)

    report = {
        "schema_version": 1,
        "milestone": "M6",
        "scope_disclaimer": (
            "Development-only N=403 pooled OOF and strictly nested leave-one-fold-out "
            "evaluation on M3 Exp B (5-class weighted CE, coral_evaluated=false). "
            "Locked test partitions remain unread."
        ),
        "provenance": {
            "git_sha": current_git_sha(REPO_ROOT),
            "seed": 2026,
            "m3_config_sha256": sha256_file(cfg_m3_path),
            "m4_calibration_config_sha256": sha256_file(cfg_m4_path),
            "cv_folds_sha256": sha256_file(cv_folds_path),
            "cache_manifest_sha256": sha256_file(cache_manifest_path),
            "preprocess_spec_sha256": sha256_file(preprocess_spec_path),
            "m3_exp_b_oof_sha256": sha256_file(oof_path),
            "checkpoints": checkpoint_provenance,
            "selected_deployment_checkpoint": best_fold_ckpt,
            "fellow_eye_caveat": cv_folds["fellow_eye_caveat"],
            "test_partition_accessed": False,
        },
        "conformal_prediction": {
            "status": "NOT_RUN",
            "reason": (
                "Deferred in M6 fast-path scope per protocol-deviation addendum (2026-12-01)."
            ),
            "coverage_guarantee_claimed": False,
        },
        "metrics_clean_oof_403": {
            "referable_raw": raw_ref_m,
            "referable_nested_calibrated": cal_ref_m,
            "multiclass_raw": mc_raw_m,
            "multiclass_nested_calibrated": mc_cal_m,
        },
        "calibration": {
            "t_bounds": list(t_bounds),
            "ece_n_bins": n_bins,
            "pooled_temperature_T": t_pooled,
            "nested_temperatures_per_fold": [
                fd["temperature_T_f"] for fd in primary_nested["fold_details"]
            ],
            "nested_temperature_mean": primary_nested["temperature_mean"],
            "nested_temperature_std": primary_nested["temperature_std"],
            "raw": pooled_cal_full["raw"],
            "pooled_calibrated_dev_fit": pooled_cal_full["calibrated"],
            "nested_calibrated_oof": primary_nested["calibration"],
            "bootstrap_2000_ci": cal_bootstrap_ci,
            "retrain_mismatch_limitation": (
                "Development OOF calibration reflects 5-fold subset models (322-323 train images) "
                "evaluated out-of-fold; shipping single checkpoint fold_3_best.pt without retrain "
                "preserves exact CV training regime, while OOF T remains an empirical estimate."
            ),
        },
        "selective_prediction_referable_nested_oof": nested_json_summary,
        "selective_prediction_multiclass_nested_oof": mc_score_rcs,
        "selective_prediction_pooled_dev_fit_reference": pooled_score_summary,
        "quality_diagnostics_analysis": qual_probe_summary,
        "artifacts": {
            "m6_oof_predictions_csv": "results/m6_oof_predictions.csv",
            "m6_quality_corruption_probe_csv": "results/m6_quality_corruption_probe.csv",
            "figure_m6_calibration_selective": "results/figures/m6_calibration_selective.png",
        },
    }

    report_path = REPO_ROOT / "results" / "m6_calibration_selective_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Freeze M6 reproducible configuration policy
    frozen_policy = {
        "schema_version": 1,
        "status": "frozen_development_policy_before_test_unlock",
        "seed": 2026,
        "model": {
            "architecture": cfg_m3["architecture"],
            "num_classes": int(cfg_m3["num_classes"]),
            "head_type": "5-class_weighted_cross_entropy_not_coral",
            "coral_evaluated": False,
            "referable_definition": "P(grade >= 2) = sum(softmax(logits / T)[2:])",
            "referable_decision_threshold": decision_thr,
            "selected_checkpoint_path": best_fold_ckpt["path"],
            "selected_checkpoint_sha256": best_fold_ckpt["sha256"],
            "selected_checkpoint_selection_rule": cfg_m3["checkpoint_selection"],
            "selected_checkpoint_fold": best_fold_ckpt["fold"],
            "selected_checkpoint_val_ce_loss": best_fold_ckpt["best_val_ce_loss"],
            "retrained_on_all_403": False,
        },
        "preprocessing": {
            "preprocess_spec_path": "configs/preprocess_spec.json",
            "preprocess_spec_sha256": sha256_file(preprocess_spec_path),
            "target_size": 512,
        },
        "calibration": {
            "method": "scalar_temperature_scaling",
            "t_bounds": list(t_bounds),
            "ece_binning": "equal_mass_quantile",
            "ece_n_bins": n_bins,
            "frozen_temperature_T": t_pooled,
            "nested_oof_temperature_mean": primary_nested["temperature_mean"],
            "nested_oof_temperatures_per_fold": [
                fd["temperature_T_f"] for fd in primary_nested["fold_details"]
            ],
        },
        "selective_prediction": {
            "primary_score": "referable_boundary",
            "primary_formula": "1 - abs(2 * p_referable - 1)",
            "selection_rule": rule,
            "frozen_threshold_nested_median": frozen_primary_threshold,
            "nested_thresholds_per_fold": [
                fd["selected_threshold_tau_f"] for fd in primary_nested["fold_details"]
            ],
            "pooled_dev_fit_threshold_reference": float(
                pooled_score_summary["referable_boundary"]["selected_operating_point"][
                    "operating_point"
                ]["uncertainty_threshold"]
            ),
            "secondary_scores": {
                sname: {
                    "frozen_threshold_nested_median": float(
                        nested_by_score_ref[sname]["threshold_median"]
                    ),
                    "nested_oof_aurc": float(
                        nested_by_score_ref[sname]["nested_risk_coverage"]["aurc"]
                    ),
                    "nested_oof_coverage": float(
                        nested_by_score_ref[sname]["nested_oof_abstention"]["coverage"]
                    ),
                    "nested_oof_selective_risk": float(
                        nested_by_score_ref[sname]["nested_oof_abstention"]["selective_risk"]
                    ),
                }
                for sname in UNCERTAINTY_SCORE_NAMES
            },
        },
        "quality_diagnostics": {
            "is_learned_gradability_model": False,
            "is_clinical_cutoff": False,
            "clean_403_reference_bounds_p05_p95": qual_probe_summary[
                "clean_403_reference_bounds_p05_p95"
            ],
        },
        "conformal_prediction": {
            "status": "NOT_RUN",
            "coverage_guarantee_claimed": False,
        },
        "provenance": {
            "git_sha": current_git_sha(REPO_ROOT),
            "m6_report_path": "results/m6_calibration_selective_report.json",
            "m6_report_sha256": sha256_file(report_path),
            "cv_folds_sha256": sha256_file(cv_folds_path),
            "cache_manifest_sha256": sha256_file(cache_manifest_path),
            "test_partition_accessed": False,
        },
    }
    frozen_policy_path = REPO_ROOT / "configs" / "m6_frozen_policy.json"
    frozen_policy_path.write_text(json.dumps(frozen_policy, indent=2) + "\n", encoding="utf-8")

    update_results_manifest(
        manifest_path=REPO_ROOT / "results" / "results_manifest.json",
        run_id="m6_calibration_selective",
        repo_root=REPO_ROOT,
        config_hash=sha256_file(frozen_policy_path),
        data_manifest_hash=sha256_file(cache_manifest_path),
        seeds=[2026],
        artifacts=[
            {"path": "configs/m6_frozen_policy.json", "sha256": sha256_file(frozen_policy_path)},
            {
                "path": "results/m6_calibration_selective_report.json",
                "sha256": sha256_file(report_path),
            },
            {"path": "results/m6_oof_predictions.csv", "sha256": sha256_file(oof_out_path)},
            {
                "path": "results/m6_quality_corruption_probe.csv",
                "sha256": sha256_file(probe_csv_path),
            },
            {
                "path": "results/figures/m6_calibration_selective.png",
                "sha256": sha256_file(fig_path),
            },
        ],
        notes=(
            "M6 calibration, image-level nested LOFO multi-score selective prediction "
            "(patient/fellow-eye separation cannot be guaranteed), "
            "quality corruption probe, and frozen policy (conformal NOT RUN)."
        ),
    )

    print(
        f"M6 DONE: T_pooled={t_pooled:.4f}, "
        f"T_nested_mean={primary_nested['temperature_mean']:.4f}, "
        f"raw_NLL={pooled_cal_full['raw']['nll_multiclass']:.4f} -> "
        f"nested_NLL={primary_nested['calibration']['nll_multiclass']:.4f}, "
        f"raw_ECE_top={pooled_cal_full['raw']['ece_top_class']['ece']:.4f} -> "
        f"nested_ECE_top={primary_nested['calibration']['ece_top_class']['ece']:.4f}, "
        f"raw_ECE_ref={pooled_cal_full['raw']['ece_referable']['ece']:.4f} -> "
        f"nested_ECE_ref={primary_nested['calibration']['ece_referable']['ece']:.4f}"
    )
    print(
        f"M6 NESTED SELECTIVE (primary referable_boundary, "
        f"median_tau={frozen_primary_threshold:.5f}): "
        f"cov={primary_nested['nested_oof_abstention']['coverage']:.4f}, "
        f"risk={primary_nested['nested_oof_abstention']['selective_risk']:.4f}, "
        f"AURC={primary_nested['nested_risk_coverage']['aurc']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
