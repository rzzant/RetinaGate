#!/usr/bin/env python3
"""Stage local ONNX, WASM runtime, dev gallery PNGs, and evidence JSON for web/."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import check_disk  # noqa: E402
from retinagate.results import sha256_file  # noqa: E402


def main() -> int:
    ok, stats = check_disk.check_disk(REPO_ROOT, required_gib=0.10, min_free_gib=1.5)
    print(f"Disk check: free={stats['free_gib']:.2f} GiB", flush=True)
    if not ok:
        print("ABORT: Insufficient disk space.", file=sys.stderr)
        return 1

    web_public = REPO_ROOT / "web" / "public"
    ort_dst = web_public / "ort"
    models_dst = web_public / "models"
    audit_dst = web_public / "audit"
    gallery_dst = web_public / "gallery"
    data_dst = web_public / "data"

    for d in (ort_dst, models_dst, audit_dst, gallery_dst, data_dst):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Stage onnxruntime-web WASM assets (same-origin /ort/)
    ort_src = REPO_ROOT / "web" / "node_modules" / "onnxruntime-web" / "dist"
    for fname in ("ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"):
        src_p = ort_src / fname
        if not src_p.exists():
            raise FileNotFoundError(f"Missing ORT asset: {src_p}")
        shutil.copy2(src_p, ort_dst / fname)

    # 2. Stage final M7 FP32 ONNX model
    onnx_src = REPO_ROOT / "artifacts" / "m7_final" / "retinagate_exp_b_fold3_fp32.onnx"
    if not onnx_src.exists():
        raise FileNotFoundError(f"Missing M7 ONNX model: {onnx_src}")
    shutil.copy2(onnx_src, models_dst / onnx_src.name)

    # 3. Stage M7 audit reference tensors for automated Chrome parity & negative control tests
    ref_dir = REPO_ROOT / "artifacts" / "m7_final"
    for p in sorted(ref_dir.glob("ref_input_*.bin")):
        shutil.copy2(p, audit_dst / p.name)
    shutil.copy2(ref_dir / "reference_io.json", audit_dst / "reference_io.json")

    # 4. Stage CC BY 4.0 IDRiD Fold-3 gallery PNGs
    gal_src = REPO_ROOT / "results" / "m7_gallery"
    for p in sorted(gal_src.glob("*.png")):
        shutil.copy2(p, gallery_dst / p.name)

    # 5. Build compact, strictly artifact-backed evidence_bundle.json
    m3_cmp = json.loads((REPO_ROOT / "results" / "m3_model_comparison.json").read_text())
    m5_sum = json.loads((REPO_ROOT / "results" / "m5" / "m5_summary.json").read_text())
    m6_rep = json.loads(
        (REPO_ROOT / "results" / "m6_calibration_selective_report.json").read_text()
    )
    m6_pol = json.loads((REPO_ROOT / "configs" / "m6_frozen_policy.json").read_text())
    m7_onnx = json.loads((REPO_ROOT / "results" / "m7_onnx_report.json").read_text())
    m7_exp = json.loads((REPO_ROOT / "results" / "m7_explainability_report.json").read_text())
    m1_exc = json.loads((REPO_ROOT / "results" / "m1_exclusion_summary.json").read_text())
    m8_lock_path = REPO_ROOT / "results" / "m8_test_lock.json"
    m8_completed = (
        m8_lock_path.exists()
        and json.loads(m8_lock_path.read_text(encoding="utf-8")).get("status") == "COMPLETED"
    )

    # Subsample risk-coverage curve cleanly to ~85 points preserving endpoints for compact SVG
    def _compact_curve(pts: list[dict[str, Any]]) -> list[dict[str, float]]:
        if len(pts) <= 85:
            return [
                {
                    "coverage": round(float(p["coverage"]), 5),
                    "selective_risk": round(float(p["selective_risk"]), 5),
                    "threshold": round(float(p["uncertainty_threshold"]), 5),
                }
                for p in pts
            ]
        idxs = sorted(
            set([0, len(pts) - 1] + [int(round(i * (len(pts) - 1) / 80)) for i in range(81)])
        )
        return [
            {
                "coverage": round(float(pts[i]["coverage"]), 5),
                "selective_risk": round(float(pts[i]["selective_risk"]), 5),
                "threshold": round(float(pts[i]["uncertainty_threshold"]), 5),
            }
            for i in idxs
        ]

    m6_sel_curves = {
        sname: {
            "aurc": d["nested_risk_coverage"]["aurc"],
            "e_aurc": d["nested_risk_coverage"]["e_aurc"],
            "threshold_median": d["threshold_median"],
            "nested_oof_coverage": d["nested_oof_abstention"]["coverage"],
            "nested_oof_selective_risk": d["nested_oof_abstention"]["selective_risk"],
            "coverage_ci": d["nested_selective_bootstrap_ci"]["coverage"],
            "selective_risk_ci": d["nested_selective_bootstrap_ci"]["selective_risk"],
            "sensitivity_answered": d["nested_oof_abstention"]["sensitivity_answered"],
            "specificity_answered": d["nested_oof_abstention"]["specificity_answered"],
            "curve": _compact_curve(d["nested_risk_coverage"]["curve"]),
        }
        for sname, d in m6_rep["selective_prediction_referable_nested_oof"].items()
    }

    gallery_web = [
        {
            **{k: v for k, v in rec.items() if not k.endswith("_path")},
            "orig_url": f"/gallery/{Path(rec['orig_image_path']).name}",
            "cam_url": f"/gallery/{Path(rec['cam_image_path']).name}",
        }
        for rec in m7_exp["development_gallery"]
    ]

    scope_disclaimer = (
        "Development OOF evidence (Sections 1-4, N=403; M3 Exp B 5-class weighted CE; CORAL "
        "not implemented/evaluated; conformal NOT RUN). Held-out M8 evaluation completed once "
        "(N=102 primary test, N=103 official sensitivity evaluation); M8 results are frozen "
        "with no rerun."
        if m8_completed
        else (
            "Development-only N=403 OOF evidence (M3 Exp B 5-class weighted CE; "
            "coral_evaluated=false). Both locked test partitions (102 primary, "
            "103 sensitivity) remain unread."
        )
    )

    bundle = {
        "schema_version": 1,
        "scope_disclaimer": scope_disclaimer,
        "dataset": {
            "source": "IDRiD Disease Grading (DOI 10.21227/H25W98, CC BY 4.0)",
            "official_train_count": m1_exc["original_counts"]["train_n"],
            "excluded_train_count": m1_exc["effective_counts"]["excluded_train_n"],
            "effective_train_count": m1_exc["effective_counts"]["train_n"],
            "primary_test_count": m1_exc["effective_counts"]["primary_test_n"],
            "official_test_sensitivity_count": m1_exc["effective_counts"][
                "secondary_official_test_n"
            ],
            "test_partitions_locked": not m8_completed,
            "m8_evaluation_status": "COMPLETED_FROZEN_NO_RERUN" if m8_completed else "LOCKED",
        },
        "frozen_policy": m6_pol,
        "m3_comparison": m3_cmp,
        "m6_calibration": {
            "pooled_temperature_T": m6_rep["calibration"]["pooled_temperature_T"],
            "nested_temperatures_per_fold": m6_rep["calibration"]["nested_temperatures_per_fold"],
            "raw": m6_rep["calibration"]["raw"],
            "nested_calibrated_oof": m6_rep["calibration"]["nested_calibrated_oof"],
            "bootstrap_2000_ci": m6_rep["calibration"]["bootstrap_2000_ci"],
            "conformal_prediction": m6_rep["conformal_prediction"],
        },
        "m6_selective_curves": m6_sel_curves,
        "m6_quality_probe": m6_rep["quality_diagnostics_analysis"],
        "m5_summary": {
            "image_count_evaluated": m5_sum["image_count_evaluated"],
            "total_condition_rows": m5_sum["total_condition_rows"],
            "clean_m3_oof_parity": m5_sum["clean_m3_oof_parity"],
            "bootstrap_metadata": m5_sum["bootstrap_metadata"],
            "conditions": m5_sum["conditions"],
        },
        "m7_onnx": {
            "onnx_filename": m7_onnx["artifact"]["onnx_path"].split("/")[-1],
            "onnx_size_bytes": m7_onnx["artifact"]["onnx_size_bytes"],
            "onnx_size_mib": m7_onnx["artifact"]["onnx_size_mib"],
            "onnx_sha256": m7_onnx["artifact"]["onnx_sha256"],
            "opset_version": m7_onnx["artifact"]["opset_version"],
            "fits_25mib_limit": m7_onnx["artifact"]["fits_25mib_limit"],
            "fits_12mib_stretch_target": m7_onnx["artifact"]["fits_12mib_stretch_target"],
            "checkpoint_path": m7_onnx["checkpoint"]["path"],
            "checkpoint_sha256": m7_onnx["checkpoint"]["sha256"],
        },
        "m7_explainability": {
            "cam_method": m7_exp["cam_method"],
            "limitations": m7_exp["limitations"],
            "parameter_randomisation_sanity_check": {
                "sanity_check_passed": m7_exp["parameter_randomisation_sanity_check"][
                    "sanity_check_passed"
                ],
                "classifier_head_randomised": m7_exp["parameter_randomisation_sanity_check"][
                    "classifier_head_randomised"
                ],
                "full_network_randomised": m7_exp["parameter_randomisation_sanity_check"][
                    "full_network_randomised"
                ],
            },
            "development_gallery": gallery_web,
        },
    }

    bundle_path = data_dst / "evidence_bundle.json"
    bundle_path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(
        f"Staged web assets OK: onnx={sha256_file(models_dst / onnx_src.name)[:12]} "
        f"bundle_bytes={bundle_path.stat().st_size} "
        f"gallery_pngs={len(list(gallery_dst.glob('*.png')))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
