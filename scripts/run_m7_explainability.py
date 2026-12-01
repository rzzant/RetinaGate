#!/usr/bin/env python3
"""M7 Phase B: Exact CAM explainability, randomisation sanity check & dev failure gallery."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import check_disk  # noqa: E402
from retinagate.corruptions import derive_corruption_seed  # noqa: E402
from retinagate.corruptions.synthetic import apply_corruption  # noqa: E402
from retinagate.explainability import (  # noqa: E402
    compute_cam_overlay_rgb,
    run_parameter_randomisation_sanity_check,
)
from retinagate.metrics import referable_probs_from_5class, softmax_np  # noqa: E402
from retinagate.models import EfficientNetB0WithCAM, build_efficientnet_b0  # noqa: E402
from retinagate.preprocessing import load_preprocess_spec, normalize_rgb_uint8  # noqa: E402
from retinagate.results import current_git_sha, sha256_file, update_results_manifest  # noqa: E402
from retinagate.selective import referable_uncertainty  # noqa: E402


def _infer_both(
    cam_model: EfficientNetB0WithCAM,
    ort_sess: ort.InferenceSession,
    tensor: torch.Tensor,
    temperature: float,
    family: str = "clean",
) -> dict[str, Any]:
    with torch.no_grad():
        pt_logits_t, pt_cam_t = cam_model(tensor)
        pt_logits = pt_logits_t.detach().cpu().numpy()[0].astype(np.float64)
        pt_cam = pt_cam_t.detach().cpu().numpy()[0].astype(np.float64)

    input_name = ort_sess.get_inputs()[0].name
    ort_logits_raw, ort_cam_raw = ort_sess.run(
        None, {input_name: tensor.detach().cpu().numpy().astype(np.float32)}
    )
    ort_logits = np.asarray(ort_logits_raw[0], dtype=np.float64)
    ort_cam = np.asarray(ort_cam_raw[0], dtype=np.float64)

    max_logit_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    cam_diff = np.abs(pt_cam - ort_cam)
    max_cam_diff = float(np.max(cam_diff))
    mean_cam_diff = float(np.mean(cam_diff))
    if family == "clean" and (
        max_logit_diff > 5e-5 or mean_cam_diff > 5e-5 or max_cam_diff > 1e-3
    ):
        raise AssertionError(
            f"Clean CAM/ONNX parity failed: logit={max_logit_diff}, "
            f"mean_cam={mean_cam_diff}, max_cam={max_cam_diff}"
        )

    probs = softmax_np((pt_logits / temperature)[None, :])[0]
    p_ref = float(referable_probs_from_5class(probs[None, :])[0])
    u_ref = float(referable_uncertainty(np.array([p_ref]))[0])
    pred_grade = int(np.argmax(probs))
    return {
        "pred_grade": pred_grade,
        "p_referable": p_ref,
        "uncertainty": u_ref,
        "cam_pred": pt_cam[pred_grade],
        "cam_all": pt_cam,
        "max_logit_diff": max_logit_diff,
        "max_cam_diff": max_cam_diff,
    }


def _select_gallery_cases(
    fold3_oof: pd.DataFrame,
    fold3_m5: pd.DataFrame,
) -> list[dict[str, Any]]:
    f3 = fold3_oof.copy()
    f3["true_referable"] = f3["true_dr_grade"].astype(int) >= 2
    f3["pred_ref"] = f3["cal_nested_p_referable"] >= 0.5
    f3["ref_err"] = f3["pred_ref"] != f3["true_referable"].astype(bool)
    f3["grade_err"] = f3["pred_dr_grade"].astype(int) != f3["true_dr_grade"].astype(int)
    f3["abs_ref_margin_err"] = np.abs(
        f3["cal_nested_p_referable"] - f3["true_referable"].astype(float)
    )

    used_ids: set[str] = set()

    def _pick(df_cand: pd.DataFrame, sort_col: str, asc: bool, fallback: pd.DataFrame) -> Any:
        c = df_cand[~df_cand["canonical_id"].isin(used_ids)]
        if len(c) == 0:
            c = fallback[~fallback["canonical_id"].isin(used_ids)]
        row = c.sort_values([sort_col, "canonical_id"], ascending=[asc, True]).iloc[0]
        used_ids.add(str(row["canonical_id"]))
        return row

    s1 = _pick(
        f3[(f3["true_dr_grade"] == 0) & (~f3["ref_err"])], "cal_nested_p_referable", True, f3
    )
    s2 = _pick(
        f3[(f3["true_dr_grade"] == 4) & (~f3["ref_err"])], "cal_nested_p_referable", False, f3
    )
    s3 = _pick(
        f3[(f3["true_dr_grade"] == 2) & (~f3["ref_err"]) & (~f3["grade_err"])],
        "cal_nested_p_referable",
        False,
        f3,
    )
    s4 = _pick(
        f3[f3["abstain_nested_oof_referable_boundary"].astype(bool)],
        "unc_nested_referable_boundary",
        False,
        f3,
    )

    # Failure / edge cases (clean errors + M5 corrupted failures on distinct Fold-3 images)
    e1 = _pick(f3[f3["ref_err"]], "abs_ref_margin_err", False, f3)
    e2 = _pick(f3[f3["grade_err"]], "abs_ref_margin_err", False, f3)

    m5_blur = fold3_m5[
        (fold3_m5["corruption_family"] == "gaussian_blur") & (fold3_m5["severity"] == 4)
    ].copy()
    m5_blur["ref_err"] = (m5_blur["cal_nested_p_referable"] >= 0.5) != m5_blur[
        "true_referable"
    ].astype(bool)
    e3 = _pick(m5_blur[m5_blur["ref_err"]], "cal_nested_uncertainty_referable", True, m5_blur)

    m5_noise = fold3_m5[
        (fold3_m5["corruption_family"] == "additive_noise") & (fold3_m5["severity"] == 4)
    ].copy()
    m5_noise["ref_err"] = (m5_noise["cal_nested_p_referable"] >= 0.5) != m5_noise[
        "true_referable"
    ].astype(bool)
    e4 = _pick(m5_noise[m5_noise["ref_err"]], "cal_nested_uncertainty_referable", True, m5_noise)

    return [
        {
            "slot": "success_clean_g0",
            "group": "success",
            "family": "clean",
            "severity": 0,
            "row": s1,
        },
        {
            "slot": "success_clean_g4",
            "group": "success",
            "family": "clean",
            "severity": 0,
            "row": s2,
        },
        {
            "slot": "success_clean_g2",
            "group": "success",
            "family": "clean",
            "severity": 0,
            "row": s3,
        },
        {
            "slot": "success_clean_abstained",
            "group": "success",
            "family": "clean",
            "severity": 0,
            "row": s4,
        },
        {
            "slot": "failure_clean_referable",
            "group": "failure",
            "family": "clean",
            "severity": 0,
            "row": e1,
        },
        {
            "slot": "failure_clean_multiclass",
            "group": "failure",
            "family": "clean",
            "severity": 0,
            "row": e2,
        },
        {
            "slot": "failure_gaussian_blur_s4",
            "group": "failure",
            "family": "gaussian_blur",
            "severity": 4,
            "row": e3,
        },
        {
            "slot": "failure_additive_noise_s4",
            "group": "failure",
            "family": "additive_noise",
            "severity": 4,
            "row": e4,
        },
    ]


def main() -> int:
    ok, stats = check_disk.check_disk(REPO_ROOT, required_gib=0.05, min_free_gib=1.5)
    print(f"Disk check: free={stats['free_gib']:.2f} GiB", flush=True)
    if not ok:
        print("ABORT: Insufficient free disk space.", file=sys.stderr)
        return 1

    policy = json.loads(
        (REPO_ROOT / "configs" / "m6_frozen_policy.json").read_text(encoding="utf-8")
    )
    preprocess_spec = load_preprocess_spec(REPO_ROOT / "configs" / "preprocess_spec.json")
    cache_manifest_path = REPO_ROOT / "cache" / "idrid_512" / "cache_manifest.json"
    cache_manifest = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
    if cache_manifest.get("partition") != "effective_train":
        raise AssertionError("Explainability may inspect effective_train cache only.")
    entries_by_id = {str(e["canonical_id"]): e for e in cache_manifest["entries"]}

    ckpt_path = REPO_ROOT / str(policy["model"]["selected_checkpoint_path"])
    expected_sha = str(policy["model"]["selected_checkpoint_sha256"])
    if sha256_file(ckpt_path) != expected_sha:
        raise AssertionError("Selected checkpoint SHA mismatch.")

    onnx_path = REPO_ROOT / "artifacts" / "m7_final" / "retinagate_exp_b_fold3_fp32.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError(f"Export ONNX first: {onnx_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    base_model = build_efficientnet_b0(num_classes=5, pretrained=False)
    base_model.load_state_dict(ckpt["model_state_dict"])
    base_model.eval()
    cam_model = EfficientNetB0WithCAM(base_model).eval()

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    ort_sess = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )

    temperature = float(policy["calibration"]["frozen_temperature_T"])
    unc_thr = float(policy["selective_prediction"]["frozen_threshold_nested_median"])

    m6_oof = pd.read_csv(REPO_ROOT / "results" / "m6_oof_predictions.csv")
    m5_oof = pd.read_csv(REPO_ROOT / "results" / "m5" / "m5_predictions_oof.csv.gz")
    fold3_oof = m6_oof[m6_oof["fold"] == 3].copy()
    fold3_m5 = m5_oof[m5_oof["fold"] == 3].copy()

    cases = _select_gallery_cases(fold3_oof, fold3_m5)
    gallery_dir = REPO_ROOT / "results" / "m7_gallery"
    gallery_dir.mkdir(parents=True, exist_ok=True)

    sanity_tensors: list[torch.Tensor] = []
    sanity_rgbs: list[np.ndarray] = []
    gallery_records: list[dict[str, Any]] = []

    for item in cases:
        row = item["row"]
        cid = str(row["canonical_id"])
        ent = entries_by_id[cid]
        clean_rgb = cv2.cvtColor(
            cv2.imread(str(REPO_ROOT / str(ent["cached_path"])), cv2.IMREAD_COLOR),
            cv2.COLOR_BGR2RGB,
        )
        fam = str(item["family"])
        sev = int(item["severity"])
        if fam == "clean":
            rgb = clean_rgb
            sanity_tensors.append(normalize_rgb_uint8(rgb, preprocess_spec).unsqueeze(0))
            sanity_rgbs.append(rgb)
        else:
            pseed = derive_corruption_seed(cid, fam, base_seed=2026)
            rgb = apply_corruption(clean_rgb, fam, sev, seed=pseed)

        tensor = normalize_rgb_uint8(rgb, preprocess_spec).unsqueeze(0)
        inf = _infer_both(cam_model, ort_sess, tensor, temperature=temperature, family=fam)
        _, overlay_rgb = compute_cam_overlay_rgb(rgb, inf["cam_pred"], alpha=0.45)

        slot = str(item["slot"])
        orig_out = gallery_dir / f"{slot}_orig.png"
        cam_out = gallery_dir / f"{slot}_cam.png"
        cv2.imwrite(
            str(orig_out),
            cv2.cvtColor(
                cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR
            ),
        )
        cv2.imwrite(
            str(cam_out),
            cv2.cvtColor(
                cv2.resize(overlay_rgb, (256, 256), interpolation=cv2.INTER_AREA),
                cv2.COLOR_RGB2BGR,
            ),
        )

        true_grade = int(row["true_dr_grade"])
        true_ref = bool(true_grade >= 2)
        pred_ref = bool(inf["p_referable"] >= 0.5)
        gallery_records.append(
            {
                "slot": slot,
                "group": item["group"],
                "canonical_id": cid,
                "source_sha256": str(ent["source_sha256"]),
                "dataset_attribution": "IDRiD (CC BY 4.0, DOI 10.21227/H25W98), Fold 3 dev split",
                "corruption_family": fam,
                "severity": sev,
                "true_dr_grade": true_grade,
                "true_referable": true_ref,
                "pred_dr_grade": inf["pred_grade"],
                "calibrated_p_referable": round(inf["p_referable"], 6),
                "pred_referable": pred_ref,
                "uncertainty_referable": round(inf["uncertainty"], 6),
                "abstained": bool(inf["uncertainty"] > unc_thr),
                "referable_correct": bool(pred_ref == true_ref),
                "attention_label": "attention map, not lesion localisation",
                "orig_image_path": f"results/m7_gallery/{slot}_orig.png",
                "cam_image_path": f"results/m7_gallery/{slot}_cam.png",
                "max_logit_diff_vs_onnx": inf["max_logit_diff"],
                "max_cam_diff_vs_onnx": inf["max_cam_diff"],
                "_rgb_for_plot": rgb,
                "_overlay_for_plot": overlay_rgb,
            }
        )

    # Parameter-randomisation sanity check on clean Fold-3 tensors (use 8 clean Fold-3 images)
    if len(sanity_tensors) < 8:
        used_clean = {
            r["canonical_id"] for r in gallery_records if r["corruption_family"] == "clean"
        }
        for cid in sorted(str(c) for c in fold3_oof["canonical_id"]):
            if cid in used_clean:
                continue
            ent = entries_by_id[cid]
            rgb = cv2.cvtColor(
                cv2.imread(str(REPO_ROOT / str(ent["cached_path"])), cv2.IMREAD_COLOR),
                cv2.COLOR_BGR2RGB,
            )
            sanity_tensors.append(normalize_rgb_uint8(rgb, preprocess_spec).unsqueeze(0))
            sanity_rgbs.append(rgb)
            if len(sanity_tensors) >= 8:
                break

    sanity_res = run_parameter_randomisation_sanity_check(base_model, sanity_tensors, seed=2026)
    if not sanity_res["sanity_check_passed"]:
        raise AssertionError(f"CAM randomisation sanity check failed: {sanity_res}")

    # Plot 1: Gallery grid (4 successes top + 4 failures/edge bottom; orig + CAM pairs)
    fig, axes = plt.subplots(4, 4, figsize=(13.5, 13.0))
    for i, rec in enumerate(gallery_records):
        row_i = i // 2
        col_i = (i % 2) * 2
        ax_orig = axes[row_i, col_i]
        ax_cam = axes[row_i, col_i + 1]
        ax_orig.imshow(rec["_rgb_for_plot"])
        ax_orig.set_title(
            f"{rec['canonical_id']} ({rec['corruption_family']} s{rec['severity']})\n"
            f"True G{rec['true_dr_grade']} | Pred G{rec['pred_dr_grade']} "
            f"(p_ref={rec['calibrated_p_referable']:.2f}, u={rec['uncertainty_referable']:.2f})",
            fontsize=8,
        )
        ax_orig.axis("off")

        ax_cam.imshow(rec["_overlay_for_plot"])
        ab_txt = "ABSTAIN" if rec["abstained"] else "ANSWER"
        ok_txt = "OK" if rec["referable_correct"] else "ERROR"
        ax_cam.set_title(
            f"CAM Overlay ({ab_txt} | {ok_txt})\nattention map, not lesion localisation",
            fontsize=8,
        )
        ax_cam.axis("off")
    fig.suptitle(
        "RetinaGate M7 Development Gallery (Fold 3 Held-Out Images Only; Not Test Data)",
        fontsize=12,
    )
    fig.tight_layout()
    fig_gallery_path = REPO_ROOT / "results" / "figures" / "m7_failure_gallery.png"
    fig_gallery_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_gallery_path, dpi=150)
    plt.close(fig)

    # Plot 2: Parameter-randomisation sanity visual (Trained vs Head vs Full on 2 images)
    head_base = copy.deepcopy(base_model).eval()
    torch.manual_seed(2026)
    torch.nn.init.kaiming_normal_(head_base.classifier[1].weight)
    torch.nn.init.zeros_(head_base.classifier[1].bias)
    head_cam_m = EfficientNetB0WithCAM(head_base).eval()

    full_base = copy.deepcopy(base_model).eval()
    torch.manual_seed(2027)
    for m in full_base.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            torch.nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)
        elif isinstance(m, torch.nn.BatchNorm2d):
            if m.weight is not None:
                torch.nn.init.ones_(m.weight)
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)
    full_cam_m = EfficientNetB0WithCAM(full_base).eval()

    fig_s, axes_s = plt.subplots(2, 4, figsize=(13.5, 6.8))
    for r_i in range(2):
        x_in = sanity_tensors[r_i]
        rgb_in = sanity_rgbs[r_i]
        with torch.no_grad():
            tr_l, tr_c = cam_model(x_in)
            c_idx = int(torch.argmax(tr_l[0]).item())
            _, h_c = head_cam_m(x_in)
            _, f_c = full_cam_m(x_in)
        _, ov_tr = compute_cam_overlay_rgb(rgb_in, tr_c[0, c_idx].numpy())
        _, ov_hd = compute_cam_overlay_rgb(rgb_in, h_c[0, c_idx].numpy())
        _, ov_fl = compute_cam_overlay_rgb(rgb_in, f_c[0, c_idx].numpy())
        axes_s[r_i, 0].imshow(rgb_in)
        axes_s[r_i, 0].set_title("Input (512 px Dev)", fontsize=9)
        axes_s[r_i, 1].imshow(ov_tr)
        axes_s[r_i, 1].set_title(f"Trained CAM (class {c_idx})", fontsize=9)
        axes_s[r_i, 2].imshow(ov_hd)
        axes_s[r_i, 2].set_title(
            f"Head Randomised (r={sanity_res['per_image_head_randomised'][r_i]['pearson_r']:.2f})",
            fontsize=9,
        )
        axes_s[r_i, 3].imshow(ov_fl)
        axes_s[r_i, 3].set_title(
            f"Full Randomised (r={sanity_res['per_image_full_randomised'][r_i]['pearson_r']:.2f})",
            fontsize=9,
        )
        for ax in axes_s[r_i]:
            ax.axis("off")
    fig_s.suptitle(
        "M7 Parameter-Randomisation Sanity Check (Attention Map, Not Lesion Localisation)",
        fontsize=11,
    )
    fig_s.tight_layout()
    fig_sanity_path = REPO_ROOT / "results" / "figures" / "m7_cam_sanity_check.png"
    fig_s.savefig(fig_sanity_path, dpi=150)
    plt.close(fig_s)

    clean_gallery = [
        {k: v for k, v in rec.items() if not k.startswith("_")} for rec in gallery_records
    ]
    report = {
        "schema_version": 1,
        "milestone": "M7_EXPLAINABILITY_CAM",
        "git_sha": current_git_sha(REPO_ROOT),
        "seed": 2026,
        "checkpoint_path": str(policy["model"]["selected_checkpoint_path"]),
        "checkpoint_sha256": expected_sha,
        "onnx_path": "artifacts/m7_final/retinagate_exp_b_fold3_fp32.onnx",
        "onnx_sha256": sha256_file(onnx_path),
        "cam_method": (
            "Exact CAM over 16x16 EfficientNet-B0 features (linear classifier weights); "
            "attention map, not lesion localisation."
        ),
        "limitations": [
            (
                "16x16 spatial resolution (32x downsampling of 512x512) shows coarse region "
                "attention, not pixel-level microaneurysm or exudate localisation."
            ),
            (
                "CAM highlights linear evidence for the target logit and does not constitute "
                "clinical lesion proof or causality."
            ),
        ],
        "parameter_randomisation_sanity_check": sanity_res,
        "development_gallery": clean_gallery,
        "figures": {
            "sanity_check_png": "results/figures/m7_cam_sanity_check.png",
            "failure_gallery_png": "results/figures/m7_failure_gallery.png",
        },
        "test_partition_accessed": False,
    }
    report_path = REPO_ROOT / "results" / "m7_explainability_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    manifest_arts = [
        {"path": "results/m7_explainability_report.json", "sha256": sha256_file(report_path)},
        {"path": "results/figures/m7_cam_sanity_check.png", "sha256": sha256_file(fig_sanity_path)},
        {"path": "results/figures/m7_failure_gallery.png", "sha256": sha256_file(fig_gallery_path)},
    ]
    update_results_manifest(
        manifest_path=REPO_ROOT / "results" / "results_manifest.json",
        run_id="m7_explainability_cam",
        repo_root=REPO_ROOT,
        config_hash=sha256_file(REPO_ROOT / "configs" / "m6_frozen_policy.json"),
        data_manifest_hash=sha256_file(cache_manifest_path),
        seeds=[2026],
        artifacts=manifest_arts,
        notes=(
            "M7 exact 16x16 CAM explainability, parameter-randomisation sanity check, "
            "and Fold-3 development success/failure gallery."
        ),
    )
    print(
        f"M7 CAM OK: sanity_passed={sanity_res['sanity_check_passed']}, "
        f"head_r={sanity_res['classifier_head_randomised']['mean_abs_pearson_r']:.3f}, "
        f"full_r={sanity_res['full_network_randomised']['mean_abs_pearson_r']:.3f}, "
        f"full_iou={sanity_res['full_network_randomised']['mean_top20_iou']:.3f}, "
        f"gallery={len(clean_gallery)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
