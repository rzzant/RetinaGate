#!/usr/bin/env python3
"""M7 Phase A: Export final trained FP32 dual-output ONNX (logits + exact CAM) & verify parity."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import check_disk  # noqa: E402
from retinagate.export import export_cam_model_to_onnx, verify_cam_onnx_parity  # noqa: E402
from retinagate.models import MODEL_SPEC, EfficientNetB0WithCAM, build_efficientnet_b0  # noqa: E402
from retinagate.preprocessing import load_preprocess_spec, normalize_rgb_uint8  # noqa: E402
from retinagate.results import current_git_sha, sha256_file, update_results_manifest  # noqa: E402


def _select_fold3_dev_probe_images(
    cache_manifest: dict[str, Any],
    cv_folds: dict[str, Any],
) -> list[dict[str, Any]]:
    fold3_val_ids = set(str(cid) for cid in cv_folds["folds"][3]["val_ids"])
    entries = {str(e["canonical_id"]): e for e in cache_manifest["entries"]}
    picked: list[dict[str, Any]] = []
    for target_grade, label in [(0, "dev_g0"), (2, "dev_g2"), (4, "dev_g4")]:
        matches = sorted(
            cid for cid in fold3_val_ids if int(entries[cid]["dr_grade"]) == target_grade
        )
        if not matches:
            raise AssertionError(f"No Fold-3 dev image with DR grade {target_grade}")
        cid = matches[0]
        picked.append({"name": label, "entry": entries[cid]})
    return picked


def main() -> int:
    ok, stats = check_disk.check_disk(REPO_ROOT, required_gib=0.10, min_free_gib=1.5)
    print(
        f"Disk check: free={stats['free_gib']:.2f} GiB, "
        f"projected={stats['projected_free_gib']:.2f} GiB",
        flush=True,
    )
    if not ok:
        print("ABORT: Insufficient disk space (< 1.5 GiB).", file=sys.stderr)
        return 1

    policy_path = REPO_ROOT / "configs" / "m6_frozen_policy.json"
    preprocess_spec_path = REPO_ROOT / "configs" / "preprocess_spec.json"
    cache_manifest_path = REPO_ROOT / "cache" / "idrid_512" / "cache_manifest.json"
    cv_folds_path = REPO_ROOT / "configs" / "cv_folds_403_seed2026.json"

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    preprocess_spec = load_preprocess_spec(preprocess_spec_path)
    cache_manifest = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
    if cache_manifest.get("partition") != "effective_train":
        raise AssertionError("Refusing non-effective_train cache manifest.")
    cv_folds = json.loads(cv_folds_path.read_text(encoding="utf-8"))

    ckpt_rel = str(policy["model"]["selected_checkpoint_path"])
    ckpt_path = REPO_ROOT / ckpt_rel
    expected_ckpt_sha = str(policy["model"]["selected_checkpoint_sha256"])
    actual_ckpt_sha = sha256_file(ckpt_path)
    if actual_ckpt_sha != expected_ckpt_sha:
        raise AssertionError(
            f"Checkpoint SHA mismatch for {ckpt_rel}: {actual_ckpt_sha} != {expected_ckpt_sha}"
        )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    base_model = build_efficientnet_b0(
        num_classes=int(policy["model"]["num_classes"]),
        pretrained=False,
    )
    base_model.load_state_dict(ckpt["model_state_dict"])
    base_model.eval()
    cam_model = EfficientNetB0WithCAM(base_model).eval()

    artifact_dir = REPO_ROOT / "artifacts" / "m7_final"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = artifact_dir / "retinagate_exp_b_fold3_fp32.onnx"

    torch.manual_seed(2026)
    gen = torch.Generator(device="cpu").manual_seed(2026)
    noise_tensor = torch.randn((1, 3, 512, 512), generator=gen, dtype=torch.float32)

    export_cam_model_to_onnx(
        cam_model=cam_model,
        sample_input=noise_tensor,
        onnx_path=onnx_path,
        opset_version=18,
    )

    onnx_size_bytes = onnx_path.stat().st_size
    onnx_size_mib = onnx_size_bytes / (1024 * 1024)
    onnx_sha256 = sha256_file(onnx_path)
    if onnx_size_bytes >= 25 * 1024 * 1024:
        raise AssertionError(f"ONNX size {onnx_size_mib:.2f} MiB exceeds 25 MiB limit!")

    # Build 4 probe tensors (3 real Fold-3 dev images + 1 Gaussian noise tensor)
    probes: list[dict[str, Any]] = []
    for item in _select_fold3_dev_probe_images(cache_manifest, cv_folds):
        ent = item["entry"]
        bgr = cv2.imread(str(REPO_ROOT / ent["cached_path"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(ent["cached_path"])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tensor = normalize_rgb_uint8(rgb, preprocess_spec).unsqueeze(0)
        probes.append(
            {
                "name": item["name"],
                "canonical_id": ent["canonical_id"],
                "source_sha256": ent["source_sha256"],
                "dr_grade": int(ent["dr_grade"]),
                "tensor": tensor,
            }
        )
    probes.append(
        {
            "name": "synthetic_noise",
            "canonical_id": None,
            "source_sha256": None,
            "dr_grade": None,
            "tensor": noise_tensor,
        }
    )

    tol_cpu = 5.0e-5
    tol_browser = 1.0e-4
    probe_results: dict[str, Any] = {}
    for p_item in probes:
        name = str(p_item["name"])
        tensor = p_item["tensor"]
        bin_name = f"ref_input_{name}.bin"
        bin_path = artifact_dir / bin_name
        bin_np = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype="<f4")
        bin_path.write_bytes(bin_np.tobytes())

        parity = verify_cam_onnx_parity(
            cam_model=cam_model,
            onnx_path=onnx_path,
            sample_input=tensor,
            max_abs_tolerance=tol_cpu,
        )
        if not parity["passed"]:
            raise AssertionError(f"ONNX Python parity failed on {name}: {parity}")
        probe_results[name] = {
            "canonical_id": p_item["canonical_id"],
            "source_sha256": p_item["source_sha256"],
            "dr_grade": p_item["dr_grade"],
            "input_bin": bin_name,
            "input_bin_sha256": sha256_file(bin_path),
            **parity,
        }

    # Explicit negative-control test: +1e-3 uniform input perturbation must FAIL parity
    pert_tensor = noise_tensor + 1.0e-3
    with torch.no_grad():
        pert_logits_t, _ = cam_model(pert_tensor)
        pert_logits = pert_logits_t.detach().cpu().numpy().astype(np.float32).ravel()
    clean_logits = np.asarray(probe_results["synthetic_noise"]["pytorch_logits"], dtype=np.float32)
    neg_ctrl_max_diff = float(np.max(np.abs(pert_logits - clean_logits)))
    neg_ctrl_passed_rejection = neg_ctrl_max_diff > tol_browser
    if not neg_ctrl_passed_rejection:
        raise AssertionError(
            f"Negative control did not exceed {tol_browser}: {neg_ctrl_max_diff}"
        )

    ref_io = {
        "schema_version": 1,
        "onnx_filename": onnx_path.name,
        "onnx_sha256": onnx_sha256,
        "onnx_size_bytes": onnx_size_bytes,
        "onnx_size_mib": round(onnx_size_mib, 4),
        "opset_version": 18,
        "checkpoint_path": ckpt_rel,
        "checkpoint_sha256": actual_ckpt_sha,
        "temperature_T": float(policy["calibration"]["frozen_temperature_T"]),
        "uncertainty_threshold": float(
            policy["selective_prediction"]["frozen_threshold_nested_median"]
        ),
        "tolerance_cpu": tol_cpu,
        "tolerance_browser": tol_browser,
        "probes": probe_results,
        "negative_control": {
            "perturbation": "+1e-3 uniform on synthetic_noise input",
            "perturbed_pytorch_logits": [float(x) for x in pert_logits],
            "max_abs_diff_vs_clean": neg_ctrl_max_diff,
            "exceeds_browser_tolerance": neg_ctrl_passed_rejection,
        },
    }
    ref_io_path = artifact_dir / "reference_io.json"
    ref_io_path.write_text(json.dumps(ref_io, indent=2) + "\n", encoding="utf-8")

    report = {
        "schema_version": 1,
        "milestone": "M7_ONNX_EXPORT",
        "git_sha": current_git_sha(REPO_ROOT),
        "seed": 2026,
        "model_spec": MODEL_SPEC.to_dict(),
        "cam_method": (
            "Exact global-average-pooling linear CAM: Conv2d 1x1 with classifier linear "
            "weights [5, 1280, 1, 1] over 16x16 features; mean(cam_maps) + bias == logits."
        ),
        "checkpoint": {
            "path": ckpt_rel,
            "sha256": actual_ckpt_sha,
            "fold": int(policy["model"]["selected_checkpoint_fold"]),
            "val_ce_loss": float(policy["model"]["selected_checkpoint_val_ce_loss"]),
            "retrained_on_all_403": False,
        },
        "artifact": {
            "onnx_path": str(onnx_path.relative_to(REPO_ROOT)),
            "onnx_size_bytes": onnx_size_bytes,
            "onnx_size_mib": round(onnx_size_mib, 4),
            "onnx_sha256": onnx_sha256,
            "opset_version": 18,
            "quantization": "deferred_fast_path_fp32_shipped",
            "fits_25mib_limit": onnx_size_bytes <= 25 * 1024 * 1024,
            "fits_12mib_stretch_target": onnx_size_bytes <= 12 * 1024 * 1024,
        },
        "python_parity_probes": probe_results,
        "negative_control": ref_io["negative_control"],
        "test_partition_accessed": False,
    }
    report_path = REPO_ROOT / "results" / "m7_onnx_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    update_results_manifest(
        manifest_path=REPO_ROOT / "results" / "results_manifest.json",
        run_id="m7_final_onnx_export",
        repo_root=REPO_ROOT,
        config_hash=sha256_file(policy_path),
        data_manifest_hash=sha256_file(cache_manifest_path),
        seeds=[2026],
        artifacts=[
            {"path": "results/m7_onnx_report.json", "sha256": sha256_file(report_path)},
        ],
        notes=(
            "M7 FP32 dual-output ONNX export (logits + 16x16 CAM) from fold_3_best.pt "
            "with Python ORT parity & +1e-3 negative-control check."
        ),
    )

    print(
        f"M7 ONNX OK: {onnx_path.name} bytes={onnx_size_bytes} ({onnx_size_mib:.3f} MiB) "
        f"sha256={onnx_sha256[:12]} max_logit_diff="
        f"{max(v['max_abs_logit_diff'] for v in probe_results.values()):.3e} "
        f"max_cam_diff={max(v['max_abs_cam_diff'] for v in probe_results.values()):.3e} "
        f"neg_ctrl_diff={neg_ctrl_max_diff:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
