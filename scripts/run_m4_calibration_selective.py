#!/usr/bin/env python3
"""M4 Phases E, F, G: OOF validation, Temperature Scaling, ECE, and Selective Prediction."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from retinagate.calibration import (  # noqa: E402
    evaluate_calibration,
    fit_temperature_scaling,
)
from retinagate.metrics import (  # noqa: E402
    compute_multiclass_metrics,
    compute_referable_metrics,
    referable_probs_from_5class,
    softmax_np,
)
from retinagate.results import sha256_file, update_results_manifest  # noqa: E402
from retinagate.selective import (  # noqa: E402
    compute_risk_coverage_curve,
    referable_uncertainty,
)


def validate_oof_dataframe(df: pd.DataFrame, cache_manifest: dict[str, Any]) -> None:
    """Verify OOF table has 403 unique effective_train IDs, matching SHA-256s, zero test IDs."""
    expected = {
        str(e["canonical_id"]): str(e["source_sha256"]) for e in cache_manifest["entries"]
    }
    if len(df) != len(expected) or df["canonical_id"].nunique() != len(expected):
        raise AssertionError(f"Expected {len(expected)} unique OOF rows, got {len(df)}")
    for _, row in df.iterrows():
        cid = str(row["canonical_id"])
        if cid not in expected:
            raise AssertionError(f"Unexpected ID in OOF table: {cid}")
        if str(row["source_sha256"]) != expected[cid]:
            raise AssertionError(f"SHA-256 mismatch for {cid}")
        if int(row["fold"]) not in {0, 1, 2, 3, 4}:
            raise AssertionError(f"Invalid fold {row['fold']} for {cid}")


def select_operating_threshold(rc: dict[str, Any], rule: dict[str, Any]) -> dict[str, Any]:
    """Select abstention threshold deterministically using pre-registered development rule."""
    min_cov = float(rule["min_coverage"])
    max_risk = float(rule["target_max_selective_risk"])
    fallback_cov = float(rule["fallback_target_coverage"])

    curve = [pt for pt in rc["curve"] if pt["selective_risk"] is not None]
    candidates = [
        pt for pt in curve if pt["coverage"] >= min_cov and pt["selective_risk"] <= max_risk
    ]
    if candidates:
        chosen = max(candidates, key=lambda pt: (pt["coverage"], -pt["selective_risk"]))
        reason = f"Highest coverage >= {min_cov:.2f} achieving selective_risk <= {max_risk:.3f}"
    else:
        chosen = min(curve, key=lambda pt: abs(pt["coverage"] - fallback_cov))
        reason = f"Fallback closest coverage to {fallback_cov:.2f}"
    return {"selection_reason": reason, "operating_point": chosen}


def analyze_model_oof(
    name: str,
    oof_path: Path,
    cache_manifest: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    df = pd.read_csv(oof_path)
    validate_oof_dataframe(df, cache_manifest)

    logits = df[["logit_0", "logit_1", "logit_2", "logit_3", "logit_4"]].to_numpy(dtype=np.float64)
    y_true = df["true_dr_grade"].to_numpy(dtype=int)
    folds = df["fold"].to_numpy(dtype=int)

    t_bounds = (float(cfg["temperature_bounds"][0]), float(cfg["temperature_bounds"][1]))
    n_bins = int(cfg["ece_n_bins"])

    # 1. Pooled development-fit temperature scaling
    temp_pooled = fit_temperature_scaling(logits, y_true, t_bounds=t_bounds)
    cal_dev_fit = evaluate_calibration(logits, y_true, temperature=temp_pooled, n_bins=n_bins)

    # 2. Nested leave-one-fold-out temperature evaluation (reduces optimism)
    nested_temps: list[float] = []
    nested_cal_logits = np.zeros_like(logits)
    for f in range(5):
        fit_mask = folds != f
        eval_mask = folds == f
        t_f = fit_temperature_scaling(logits[fit_mask], y_true[fit_mask], t_bounds=t_bounds)
        nested_temps.append(t_f)
        nested_cal_logits[eval_mask] = logits[eval_mask] / t_f
    nested_eval = evaluate_calibration(
        nested_cal_logits, y_true, temperature=1.0, n_bins=n_bins
    )["calibrated"]

    probs_cal = softmax_np(logits / temp_pooled)
    p_ref_cal = referable_probs_from_5class(probs_cal)
    unc_cal = referable_uncertainty(p_ref_cal)

    rc = compute_risk_coverage_curve(
        y_true,
        p_ref_cal,
        decision_threshold=float(cfg["referable_decision_threshold"]),
    )
    selected = select_operating_threshold(rc, cfg["abstention_selection_rule"])

    out_df = df.copy()
    for g in range(5):
        out_df[f"cal_prob_{g}"] = probs_cal[:, g]
    out_df["cal_p_referable"] = p_ref_cal
    out_df["uncertainty_referable"] = unc_cal
    out_df["abstain_at_proposed_threshold"] = (
        unc_cal > float(selected["operating_point"]["uncertainty_threshold"])
    )

    ref_raw = compute_referable_metrics(y_true, df["raw_p_referable"].to_numpy(dtype=np.float64))
    ref_cal = compute_referable_metrics(y_true, p_ref_cal)
    mc_raw = compute_multiclass_metrics(y_true, df["pred_dr_grade"].to_numpy(dtype=int))

    result = {
        "model_name": name,
        "analysis_scope": "model_development_oof_analysis_not_independent_validation",
        "n": int(len(df)),
        "referable_raw": ref_raw,
        "referable_after_scalar_temperature": ref_cal,
        "multiclass_raw": mc_raw,
        "temperature_scaling": {
            "pooled_oof_temperature": temp_pooled,
            "nested_oof_temperatures_per_fold": nested_temps,
            "nested_oof_temperature_mean": float(np.mean(nested_temps)),
            "nested_oof_temperature_std": float(np.std(nested_temps)),
            "development_fit_diagnostics": cal_dev_fit,
            "nested_oof_calibrated_diagnostics": nested_eval,
            "limitation_note": (
                "Same OOF predictions were used to fit pooled T and evaluate development-fit "
                "calibration; nested leave-one-fold-out calibration is also reported. In "
                "addition, a final model retrained on all 403 images may differ in sharpness "
                "from 5-fold subset models. Independent calibration evaluation occurs once "
                "on the locked test set."
            ),
        },
        "selective_prediction": {
            "uncertainty_score": rc["uncertainty_score"],
            "aurc": rc["aurc"],
            "fixed_coverage_points": rc["fixed_coverage_points"],
            "proposed_development_threshold": selected,
            "curve": rc["curve"],
        },
    }
    return result, out_df, cal_dev_fit


def make_plots(
    res_a: dict[str, Any],
    df_a: pd.DataFrame,
    res_b: dict[str, Any],
    df_b: pd.DataFrame,
    fig_dir: Path,
) -> dict[str, Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Reliability diagram (Referable DR, equal-mass 10 bins)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, res, title in [
        (axes[0], res_a, "Exp A: Frozen EfficientNet-B0 + LogReg"),
        (axes[1], res_b, "Exp B: Fine-Tuned EfficientNet-B0"),
    ]:
        dev_diag = res["temperature_scaling"]["development_fit_diagnostics"]
        raw_ref_ece = dev_diag["raw"]["ece_referable"]
        cal_ref_ece = dev_diag["calibrated"]["ece_referable"]
        raw_bins = raw_ref_ece["bins"]
        cal_bins = cal_ref_ece["bins"]
        raw_ece = raw_ref_ece["ece"]
        cal_ece = cal_ref_ece["ece"]
        t_val = res["temperature_scaling"]["pooled_oof_temperature"]

        ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect calibration")
        ax.plot(
            [b["mean_confidence"] for b in raw_bins],
            [b["empirical_rate"] for b in raw_bins],
            "o-",
            color="#b45309",
            label=f"Raw OOF (ECE={raw_ece:.4f})",
        )
        ax.plot(
            [b["mean_confidence"] for b in cal_bins],
            [b["empirical_rate"] for b in cal_bins],
            "s-",
            color="#0f766e",
            label=f"Temp-scaled T={t_val:.3f} (ECE={cal_ece:.4f})",
        )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Mean Predicted Referable Probability")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Empirical Referable Fraction (Equal-Mass Bins)")
    fig.suptitle("Development OOF Reliability Diagrams (Referable DR, N=403)", fontsize=12)
    fig.tight_layout()
    rel_path = fig_dir / "m4_reliability_diagram.png"
    fig.savefig(rel_path, dpi=150)
    plt.close(fig)

    # 2. Confidence distributions (raw vs calibrated P(referable))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, df, title in [
        (axes[0], df_a, "Exp A: Raw vs Calibrated P(referable)"),
        (axes[1], df_b, "Exp B: Raw vs Calibrated P(referable)"),
    ]:
        ax.hist(df["raw_p_referable"], bins=20, alpha=0.55, color="#b45309", label="Raw")
        ax.hist(df["cal_p_referable"], bins=20, alpha=0.55, color="#0f766e", label="Calibrated")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Predicted P(referable DR)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Images")
    fig.suptitle("Development OOF Referable-Probability Distributions (N=403)", fontsize=12)
    fig.tight_layout()
    conf_path = fig_dir / "m4_confidence_histogram.png"
    fig.savefig(conf_path, dpi=150)
    plt.close(fig)

    # 3. Risk-coverage curves
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for res, color, label in [
        (res_a, "#1d4ed8", "Exp A (Frozen + LogReg)"),
        (res_b, "#0f766e", "Exp B (Fine-Tuned EfficientNet-B0)"),
    ]:
        curve = res["selective_prediction"]["curve"]
        covs = [pt["coverage"] for pt in curve]
        risks = [pt["selective_risk"] for pt in curve]
        aurc = res["selective_prediction"]["aurc"]
        prop = res["selective_prediction"]["proposed_development_threshold"]["operating_point"]
        ax.plot(covs, risks, "-", linewidth=2, color=color, label=f"{label} (AURC={aurc:.4f})")
        ax.scatter([prop["coverage"]], [prop["selective_risk"]], color=color, s=60, zorder=5)
    ax.set_xlabel("Coverage (Fraction Answered)")
    ax.set_ylabel("Selective Risk (Error Rate Among Answered)")
    ax.set_title("Development OOF Risk-Coverage Curve (Referable DR, N=403)")
    ax.set_xlim(0.0, 1.03)
    ax.set_ylim(-0.005, max(0.20, ax.get_ylim()[1]))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    rc_path = fig_dir / "m4_risk_coverage.png"
    fig.savefig(rc_path, dpi=150)
    plt.close(fig)

    return {
        "reliability_diagram": rel_path,
        "confidence_histogram": conf_path,
        "risk_coverage_curve": rc_path,
    }


def main() -> int:
    cfg_path = REPO_ROOT / "configs" / "m4_calibration_selective.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cache_manifest_path = REPO_ROOT / "cache" / "idrid_512" / "cache_manifest.json"
    cache_manifest = json.loads(cache_manifest_path.read_text(encoding="utf-8"))

    exp_a_oof = REPO_ROOT / "results" / "m3_exp_a_oof.csv"
    exp_b_oof = REPO_ROOT / "results" / "m3_exp_b_oof.csv"

    res_a, df_a, _ = analyze_model_oof("exp_a_frozen_logreg", exp_a_oof, cache_manifest, cfg)
    res_b, df_b, _ = analyze_model_oof(
        "exp_b_finetuned_efficientnet_b0", exp_b_oof, cache_manifest, cfg
    )

    out_df_a = REPO_ROOT / "results" / "m4_oof_calibrated_exp_a.csv"
    out_df_b = REPO_ROOT / "results" / "m4_oof_calibrated_exp_b.csv"
    df_a.to_csv(out_df_a, index=False)
    df_b.to_csv(out_df_b, index=False)

    figs = make_plots(res_a, df_a, res_b, df_b, REPO_ROOT / "results" / "figures")

    # Model comparison artifact (M3 Phase D)
    rep_a = json.loads((REPO_ROOT / "results" / "m3_exp_a_report.json").read_text(encoding="utf-8"))
    rep_b = json.loads((REPO_ROOT / "results" / "m3_exp_b_report.json").read_text(encoding="utf-8"))

    def _model_block(rep: dict[str, Any]) -> dict[str, Any]:
        oof = rep["pooled_oof"]
        return {
            "referable_auroc": oof["referable"]["auroc"],
            "referable_auroc_ci95": oof["bootstrap_95_ci"]["intervals"]["referable_auroc"],
            "referable_auprc": oof["referable"]["auprc"],
            "referable_sens_at_spec90": oof["referable"]["sensitivity_at_specificity_90"],
            "qwk": oof["multiclass"]["quadratic_weighted_kappa"],
            "macro_f1": oof["multiclass"]["macro_f1"],
            "accuracy": oof["multiclass"]["accuracy"],
        }

    block_a = _model_block(rep_a)
    block_b = _model_block(rep_b)
    comparison = {
        "evaluation_scope": "pooled_5fold_oof_image_level_n403",
        "fellow_eye_caveat": rep_a["caveat"],
        "exp_a_frozen_logreg": block_a,
        "exp_b_finetuned_efficientnet_b0": block_b,
        "deltas_b_minus_a": {
            "referable_auroc": block_b["referable_auroc"] - block_a["referable_auroc"],
            "referable_auprc": block_b["referable_auprc"] - block_a["referable_auprc"],
            "referable_sens_at_spec90": (
                block_b["referable_sens_at_spec90"] - block_a["referable_sens_at_spec90"]
            ),
            "qwk": block_b["qwk"] - block_a["qwk"],
            "macro_f1": block_b["macro_f1"] - block_a["macro_f1"],
        },
    }
    comp_path = REPO_ROOT / "results" / "m3_model_comparison.json"
    comp_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")

    # Strip full curve points from summary? Keep full curve in report JSON cleanly
    m4_report = {
        "config": cfg,
        "exp_a": res_a,
        "exp_b": res_b,
        "figures": {k: str(v.relative_to(REPO_ROOT)) for k, v in figs.items()},
    }
    m4_report_path = REPO_ROOT / "results" / "m4_calibration_selective_report.json"
    m4_report_path.write_text(json.dumps(m4_report, indent=2) + "\n", encoding="utf-8")

    # Save proposed development policy artifact (traceable to M4 report)
    policy = {
        "schema_version": 1,
        "status": "development_oof_proposed_policy_not_test_tuned",
        "exp_a": {
            "temperature": res_a["temperature_scaling"]["pooled_oof_temperature"],
            "proposed_uncertainty_threshold": res_a["selective_prediction"][
                "proposed_development_threshold"
            ]["operating_point"]["uncertainty_threshold"],
            "development_operating_point": res_a["selective_prediction"][
                "proposed_development_threshold"
            ],
        },
        "exp_b": {
            "temperature": res_b["temperature_scaling"]["pooled_oof_temperature"],
            "proposed_uncertainty_threshold": res_b["selective_prediction"][
                "proposed_development_threshold"
            ]["operating_point"]["uncertainty_threshold"],
            "development_operating_point": res_b["selective_prediction"][
                "proposed_development_threshold"
            ],
        },
    }
    policy_path = REPO_ROOT / "configs" / "m4_frozen_dev_policy.json"
    policy_path.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")

    fig_artifacts = [
        {
            "path": str(p.relative_to(REPO_ROOT)),
            "sha256": sha256_file(p),
        }
        for p in figs.values()
    ]
    update_results_manifest(
        manifest_path=REPO_ROOT / "results" / "results_manifest.json",
        run_id="m4_calibration_selective",
        repo_root=REPO_ROOT,
        config_hash=sha256_file(cfg_path),
        data_manifest_hash=sha256_file(cache_manifest_path),
        seeds=[int(cfg["seed"])],
        artifacts=[
            {"path": "results/m3_model_comparison.json", "sha256": sha256_file(comp_path)},
            {
                "path": "results/m4_calibration_selective_report.json",
                "sha256": sha256_file(m4_report_path),
            },
            {"path": "results/m4_oof_calibrated_exp_a.csv", "sha256": sha256_file(out_df_a)},
            {"path": "results/m4_oof_calibrated_exp_b.csv", "sha256": sha256_file(out_df_b)},
            {"path": "configs/m4_frozen_dev_policy.json", "sha256": sha256_file(policy_path)},
            *fig_artifacts,
        ],
        notes="M4 temperature scaling, ECE, reliability diagrams, and selective prediction on OOF.",
    )
    print("M3/M4 calibration and selective prediction complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
