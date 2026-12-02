"""Protocol-compliant M8 held-out evaluation architecture and exclusive one-shot lock.

Strict safety and provenance design:
- Never accesses `primary_test` or `official_test_sensitivity` unless `run_unlocked_m8_cli()`
  explicitly passes ALL startup preflight checks, SHA-256 verification against all six
  independently pinned hashes, clean working tree check, M6/M7 gate verification, live CPU
  ONNX parity check, and exclusive `O_CREAT | O_EXCL` lock acquisition.
- Removes any self-authorizing `--resume` or `--rerun` overrides: any pre-existing lock state
  (`RUNNING`, `INTERRUPTED`, `COMPLETED`, `CORRUPT`, `UNKNOWN`, empty) fails closed.
- Reuses existing `retinagate` preprocessing, calibration, metrics, corruptions, quality, and
  selective abstention primitives identically to M5/M6/M7.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from sklearn.metrics import roc_curve

from retinagate.calibration import (
    compute_all_uncertainty_scores,
    evaluate_calibration,
)
from retinagate.corruptions import (
    CORRUPTION_FAMILIES,
    SEVERITY_LEVELS,
    derive_corruption_seed,
)
from retinagate.corruptions.synthetic import apply_corruption
from retinagate.data import (
    DatasetRecord,
    verify_partition_disjointness,
    verify_test_view_relationship,
)
from retinagate.export import verify_cam_onnx_parity
from retinagate.metrics import (
    compute_multiclass_metrics,
    compute_referable_metrics,
    referable_probs_from_5class,
    softmax_np,
)
from retinagate.models import EfficientNetB0WithCAM, build_efficientnet_b0
from retinagate.preprocessing import (
    load_preprocess_spec,
    normalize_rgb_uint8,
    preprocess_to_resized_rgb_uint8,
)
from retinagate.quality import compute_quality_diagnostics
from retinagate.results import current_git_sha, sha256_file
from retinagate.selective import (
    compute_risk_coverage_for_score,
    evaluate_uncertainty_at_threshold,
)

REQUIRED_UNLOCK_PHRASE = "APPROVE M8 TEST UNLOCK"

# Independently pinned SHA-256 checksums for all six frozen M1-M7 pre-M8 artifacts.
PINNED_FROZEN_SHA256: dict[str, str] = {
    "checkpoint": "da96918412150b7d47222c1f6add5bca6801588b1b795a0ff2c2e451d5be89f6",
    "onnx": "723b4e59f18d2915a0a8185d4c88480ce606c5fe1a80cdca6ebe4f9aee6d8156",
    "m6_policy": "6aa1b9fa8455bde2ed9a1214df0bb01554276ad92542c83ca3b9380d6c8bc61e",
    "preprocess_spec": "c98c74dabb00fe3ed2cab00e3242c3048652f2ee3e213c534acac000a92ef669",
    "cv_folds": "9121a8424ac3eaa49d403a3edb812ed5a367c4497a894df4289b91d6d55bd869",
    "exclusion_manifest": "eacc3d71c2285e4f01d4a0f84b2bbb010ace77b2440b0a07e2b8bf4d30682720",
}

FROZEN_ARTIFACT_PATHS: dict[str, str] = {
    "checkpoint": "artifacts/m3_exp_b/fold_3_best.pt",
    "onnx": "artifacts/m7_final/retinagate_exp_b_fold3_fp32.onnx",
    "m6_policy": "configs/m6_frozen_policy.json",
    "preprocess_spec": "configs/preprocess_spec.json",
    "cv_folds": "configs/cv_folds_403_seed2026.json",
    "exclusion_manifest": "configs/idrid_exclusion_manifest.json",
}

KNOWN_LOCK_STATES = frozenset({"RUNNING", "INTERRUPTED", "COMPLETED"})


class M8PreflightRefusalError(RuntimeError):
    """Raised whenever M8 preflight, clean-tree, hash, report, or lock check fails."""


def verify_dataset_structure_metadata_only(dataset_root: Path) -> Path:
    """Validate expected IDRiD directories and CSV paths using metadata checks only.

    Uses Path.is_dir()/is_file() solely; never reads CSV contents, enumerates test images,
    hashes test files, or invokes IDRiDAdapter.load_partition().
    """
    if not dataset_root.is_dir():
        raise M8PreflightRefusalError(
            f"M8 REFUSED: dataset root directory does not exist: {dataset_root}"
        )
    nested = dataset_root / "B. Disease Grading"
    base = nested if nested.is_dir() else dataset_root
    expected_dirs = [
        base / "1. Original Images" / "a. Training Set",
        base / "1. Original Images" / "b. Testing Set",
    ]
    expected_csvs = [
        base / "2. Groundtruths" / "a. IDRiD_Disease Grading_Training Labels.csv",
        base / "2. Groundtruths" / "b. IDRiD_Disease Grading_Testing Labels.csv",
    ]
    for d in expected_dirs:
        if not d.is_dir():
            raise M8PreflightRefusalError(f"M8 REFUSED: missing IDRiD image directory: {d}")
    for c in expected_csvs:
        if not c.is_file():
            raise M8PreflightRefusalError(f"M8 REFUSED: missing IDRiD label CSV: {c}")
    return base


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def check_disk_space(
    repo_root: Path,
    required_gib: float = 0.25,
    min_free_gib: float = 1.5,
) -> tuple[bool, dict[str, float]]:
    """Measure filesystem space dynamically without depending on scripts/ import path."""
    import shutil

    usage = shutil.disk_usage(repo_root)
    gib = float(1024**3)
    free_gib = usage.free / gib
    projected = free_gib - required_gib
    stats = {
        "total_gib": usage.total / gib,
        "used_gib": usage.used / gib,
        "free_gib": free_gib,
        "required_gib": required_gib,
        "projected_free_gib": projected,
        "min_free_gib": min_free_gib,
    }
    return projected >= min_free_gib, stats


def sanitize_m8_referable_metrics(ref_metrics: dict[str, Any]) -> dict[str, Any]:
    """Convert non-finite ROC sentinel thresholds (e.g., np.inf) into JSON null + status."""
    out = dict(ref_metrics)
    if "threshold_at_specificity_90" in out:
        thr = out["threshold_at_specificity_90"]
        if thr is None or (isinstance(thr, (int, float)) and not math.isfinite(float(thr))):
            out["threshold_at_specificity_90"] = None
            out["threshold_at_specificity_90_status"] = "all_negative_roc_sentinel"
    return out


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write strict RFC-8259 JSON (rejecting NaN/Infinity via allow_nan=False)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        data = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
        fd = os.open(str(tmp_path), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        try:
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """Atomically write DataFrame CSV cleanly with temp cleanup on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        df.to_csv(tmp_path, index=False)
        with tmp_path.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def inspect_lock_file(lock_path: Path) -> dict[str, Any]:
    """Inspect lock file without mutating, deleting, or resetting it."""
    if not lock_path.exists():
        return {"exists": False, "state": "ABSENT", "payload": None}
    try:
        raw = lock_path.read_text(encoding="utf-8")
        if not raw.strip():
            return {"exists": True, "state": "CORRUPT", "error": "empty lock file", "payload": None}
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            return {
                "exists": True,
                "state": "CORRUPT",
                "error": "non-object lock JSON",
                "payload": None,
            }
        status = str(payload.get("status", ""))
        if status in KNOWN_LOCK_STATES:
            return {"exists": True, "state": status, "payload": payload}
        return {
            "exists": True,
            "state": "UNKNOWN",
            "error": f"unknown lock status {status!r}",
            "payload": payload,
        }
    except Exception as exc:
        return {"exists": True, "state": "CORRUPT", "error": repr(exc), "payload": None}


def acquire_m8_lock_exclusive(
    lock_path: Path,
    preflight_state: dict[str, Any],
    command: str,
) -> dict[str, Any]:
    """Acquire one-shot M8 lock atomically with O_CREAT | O_EXCL.

    Never overwrites, resets, or resumes an existing lock (whether RUNNING,
    INTERRUPTED, COMPLETED, UNKNOWN, or CORRUPT).
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "status": "RUNNING",
        "pid": os.getpid(),
        "started_at_utc": utc_now_iso(),
        "completed_at_utc": None,
        "git_sha": preflight_state["git_sha"],
        "command": command,
        "frozen_hashes": preflight_state["hashes"],
        "error": None,
    }
    encoded = (json.dumps(payload, indent=2) + "\n").encode("utf-8")

    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        info = inspect_lock_file(lock_path)
        detail = info.get("error") or info.get("state")
        raise M8PreflightRefusalError(
            f"M8 REFUSED: existing lock {lock_path} in state {info['state']} ({detail}). "
            "One-shot lock cannot be automatically bypassed or reset."
        ) from exc

    try:
        view = memoryview(encoded)
        written = 0
        while written < len(encoded):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("Short zero-byte write while initializing M8 lock.")
            written += n
        os.fsync(fd)
    finally:
        os.close(fd)

    return payload


def finalize_m8_lock(
    lock_path: Path,
    lock_payload: dict[str, Any],
    status: str,
    error: str | None = None,
) -> dict[str, Any]:
    """Transition the lock owned exclusively by this run to COMPLETED or INTERRUPTED."""
    if status not in {"COMPLETED", "INTERRUPTED"}:
        raise ValueError(f"Unsupported final lock status: {status!r}")
    updated = dict(lock_payload)
    updated["status"] = status
    updated["completed_at_utc"] = utc_now_iso()
    updated["error"] = error
    atomic_write_json(lock_path, updated)
    return updated


def verify_six_pinned_hashes(
    repo_root: Path,
    pinned_hashes: dict[str, str] | None = None,
) -> dict[str, str]:
    """Independently compute and compare SHA-256 for all six frozen M1-M7 artifacts."""
    expected = pinned_hashes if pinned_hashes is not None else PINNED_FROZEN_SHA256
    actual: dict[str, str] = {}
    for key, rel_path in FROZEN_ARTIFACT_PATHS.items():
        path = repo_root / rel_path
        if not path.exists():
            raise M8PreflightRefusalError(f"M8 REFUSED: missing frozen artifact {rel_path}.")
        digest = sha256_file(path)
        if digest != expected[key]:
            raise M8PreflightRefusalError(
                f"M8 REFUSED: SHA-256 mismatch on frozen artifact '{key}' ({rel_path}): "
                f"expected {expected[key]}, got {digest}."
            )
        actual[key] = digest
    return actual


def verify_m6_m7_reports_independent(
    repo_root: Path,
    actual_hashes: dict[str, str],
) -> dict[str, Any]:
    """Independently validate M6/M7 report contents, structure, and dev-only provenance."""
    policy_path = repo_root / FROZEN_ARTIFACT_PATHS["m6_policy"]
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if policy.get("provenance", {}).get("test_partition_accessed") is not False:
        raise M8PreflightRefusalError(
            "M8 REFUSED: m6_frozen_policy test_partition_accessed != false."
        )
    if policy.get("conformal_prediction", {}).get("status") != "NOT_RUN":
        raise M8PreflightRefusalError("M8 REFUSED: m6_frozen_policy conformal status != NOT_RUN.")
    if policy.get("model", {}).get("selected_checkpoint_sha256") != actual_hashes["checkpoint"]:
        raise M8PreflightRefusalError("M8 REFUSED: policy internal checkpoint hash disagrees.")
    if (
        policy.get("preprocessing", {}).get("preprocess_spec_sha256")
        != actual_hashes["preprocess_spec"]
    ):
        raise M8PreflightRefusalError("M8 REFUSED: policy internal preprocess hash disagrees.")
    if policy.get("provenance", {}).get("cv_folds_sha256") != actual_hashes["cv_folds"]:
        raise M8PreflightRefusalError("M8 REFUSED: policy internal cv_folds hash disagrees.")

    # Verify M6 calibration report + OOF CSV + quality probe CSV are dev-only
    m6_rep_path = repo_root / "results" / "m6_calibration_selective_report.json"
    m6_oof_path = repo_root / "results" / "m6_oof_predictions.csv"
    m6_probe_path = repo_root / "results" / "m6_quality_corruption_probe.csv"
    for p in (m6_rep_path, m6_oof_path, m6_probe_path):
        if not p.exists():
            raise M8PreflightRefusalError(f"M8 REFUSED: missing M6 artifact {p.name}.")

    m6_rep = json.loads(m6_rep_path.read_text(encoding="utf-8"))
    if m6_rep.get("milestone") != "M6":
        raise M8PreflightRefusalError("M8 REFUSED: invalid M6 milestone marker.")
    m6_prov = m6_rep.get("provenance", {})
    if m6_prov.get("cv_folds_sha256") != actual_hashes["cv_folds"]:
        raise M8PreflightRefusalError("M8 REFUSED: M6 report cv_folds SHA mismatch.")
    if m6_prov.get("preprocess_spec_sha256") != actual_hashes["preprocess_spec"]:
        raise M8PreflightRefusalError("M8 REFUSED: M6 report preprocess SHA mismatch.")
    if str(policy.get("provenance", {}).get("m6_report_sha256", "")) != sha256_file(m6_rep_path):
        raise M8PreflightRefusalError("M8 REFUSED: M6 report SHA disagrees with frozen policy.")

    oof_df = pd.read_csv(m6_oof_path)
    if len(oof_df) != 403 or not oof_df["canonical_id"].astype(str).str.startswith("train/").all():
        raise M8PreflightRefusalError(
            "M8 REFUSED: m6_oof_predictions.csv must contain exactly 403 train/ IDs."
        )
    probe_df = pd.read_csv(m6_probe_path)
    if (
        len(probe_df) != 4080
        or not probe_df["canonical_id"].astype(str).str.startswith("train/").all()
    ):
        raise M8PreflightRefusalError(
            "M8 REFUSED: m6_quality_corruption_probe.csv must contain 4080 dev-only train/ rows."
        )

    # Verify M7 ONNX export report
    m7_onnx_path = repo_root / "results" / "m7_onnx_report.json"
    if not m7_onnx_path.exists():
        raise M8PreflightRefusalError("M8 REFUSED: missing results/m7_onnx_report.json.")
    m7_onnx = json.loads(m7_onnx_path.read_text(encoding="utf-8"))
    if m7_onnx.get("test_partition_accessed") is not False:
        raise M8PreflightRefusalError(
            "M8 REFUSED: m7_onnx_report test_partition_accessed != false."
        )
    if m7_onnx.get("checkpoint", {}).get("sha256") != actual_hashes["checkpoint"]:
        raise M8PreflightRefusalError("M8 REFUSED: m7_onnx_report checkpoint SHA mismatch.")
    if m7_onnx.get("artifact", {}).get("onnx_sha256") != actual_hashes["onnx"]:
        raise M8PreflightRefusalError("M8 REFUSED: m7_onnx_report ONNX SHA mismatch.")
    if not m7_onnx.get("artifact", {}).get("fits_25mib_limit"):
        raise M8PreflightRefusalError("M8 REFUSED: ONNX asset exceeds 25 MiB limit.")
    py_probes = m7_onnx.get("python_parity_probes", {})
    if set(py_probes.keys()) != {"dev_g0", "dev_g2", "dev_g4", "synthetic_noise"}:
        raise M8PreflightRefusalError("M8 REFUSED: unexpected M7 Python parity probe set.")
    for name, info in py_probes.items():
        cid = info.get("canonical_id")
        if cid is not None and not str(cid).startswith("train/"):
            raise M8PreflightRefusalError(f"M8 REFUSED: non-train ID {cid!r} in M7 probe {name}.")
        if not info.get("passed") or float(info.get("max_abs_logit_diff", 1.0)) > 5e-5:
            raise M8PreflightRefusalError(f"M8 REFUSED: M7 Python probe {name} failed 5e-5 parity.")
    if not m7_onnx.get("negative_control", {}).get("exceeds_browser_tolerance"):
        raise M8PreflightRefusalError("M8 REFUSED: M7 ONNX negative control check not verified.")

    # Verify M7 explainability report
    m7_exp_path = repo_root / "results" / "m7_explainability_report.json"
    if not m7_exp_path.exists():
        raise M8PreflightRefusalError("M8 REFUSED: missing results/m7_explainability_report.json.")
    m7_exp = json.loads(m7_exp_path.read_text(encoding="utf-8"))
    if m7_exp.get("test_partition_accessed") is not False:
        raise M8PreflightRefusalError(
            "M8 REFUSED: m7_explainability test_partition_accessed != false."
        )
    if m7_exp.get("checkpoint_sha256") != actual_hashes["checkpoint"]:
        raise M8PreflightRefusalError("M8 REFUSED: m7_explainability checkpoint SHA mismatch.")
    if m7_exp.get("onnx_sha256") != actual_hashes["onnx"]:
        raise M8PreflightRefusalError("M8 REFUSED: m7_explainability ONNX SHA mismatch.")
    sanity = m7_exp.get("parameter_randomisation_sanity_check", {})
    if not sanity.get("sanity_check_passed"):
        raise M8PreflightRefusalError("M8 REFUSED: M7 CAM sanity check did not pass.")
    if float(sanity.get("full_network_randomised", {}).get("mean_abs_pearson_r", 1.0)) >= 0.35:
        raise M8PreflightRefusalError("M8 REFUSED: randomized CAM correlation did not collapse.")
    gallery = m7_exp.get("development_gallery", [])
    if len(gallery) != 8 or any(
        not str(g.get("canonical_id", "")).startswith("train/") for g in gallery
    ):
        raise M8PreflightRefusalError("M8 REFUSED: M7 gallery must hold 8 train/ dev cases only.")

    # Verify M7 browser E2E & parity report
    m7_e2e_path = repo_root / "results" / "m7_browser_e2e_report.json"
    if not m7_e2e_path.exists():
        raise M8PreflightRefusalError("M8 REFUSED: missing results/m7_browser_e2e_report.json.")
    m7_e2e = json.loads(m7_e2e_path.read_text(encoding="utf-8"))
    priv = m7_e2e.get("privacy_and_security", {})
    if not m7_e2e.get("e2e_passed"):
        raise M8PreflightRefusalError("M8 REFUSED: M7 browser E2E failed.")
    if priv.get("external_requests") != 0 or priv.get("non_get_requests") != 0:
        raise M8PreflightRefusalError(
            "M8 REFUSED: M7 browser privacy check detected non-local network I/O."
        )
    if priv.get("storage_persistence") != {
        "localStorageLength": 0,
        "sessionStorageLength": 0,
        "indexedDbCount": 0,
    }:
        raise M8PreflightRefusalError("M8 REFUSED: M7 browser storage persistence not empty.")
    if not m7_e2e.get("offline_reload", {}).get("passed"):
        raise M8PreflightRefusalError("M8 REFUSED: M7 offline Service Worker check failed.")
    baud = m7_e2e.get("browser_python_parity_audit", {})
    if not baud.get("allProbesPassed"):
        raise M8PreflightRefusalError("M8 REFUSED: M7 browser parity probes did not pass.")
    for pname, pinfo in baud.get("probes", {}).items():
        if not pinfo.get("strictLogit1e4Passed"):
            raise M8PreflightRefusalError(
                f"M8 REFUSED: M7 browser probe {pname} did not pass strict 1e-4 parity."
            )
    if not baud.get("negativeControl", {}).get("negativeControlFailedParity"):
        raise M8PreflightRefusalError("M8 REFUSED: browser +1e-3 negative control not rejected.")

    return {
        "policy": policy,
        "m6_summary": {"oof_rows": int(len(oof_df)), "probe_rows": int(len(probe_df))},
        "m7_onnx": m7_onnx,
        "m7_explainability": m7_exp,
        "m7_browser_e2e": m7_e2e,
    }


def verify_m8_preflight(
    repo_root: Path,
    *,
    unlock_phrase: str | None = None,
    require_unlock_phrase: bool = True,
    require_clean_git: bool = True,
    lock_rel: str = "results/m8_test_lock.json",
    verify_live_onnx_parity: bool = True,
    pinned_hashes: dict[str, str] | None = None,
    min_free_disk_gib: float = 1.5,
) -> dict[str, Any]:
    """Verify every M8 gate without reading, listing, or mutating locked test partitions."""
    if require_unlock_phrase and unlock_phrase != REQUIRED_UNLOCK_PHRASE:
        raise M8PreflightRefusalError(
            "M8 REFUSED: exact --unlock-phrase 'APPROVE M8 TEST UNLOCK' is required."
        )

    st = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    )
    dirty = bool(st.stdout.strip())
    if require_clean_git and dirty:
        raise M8PreflightRefusalError(
            "M8 REFUSED: Git working tree is dirty. Commit or restore changes before M8."
        )
    git_sha = current_git_sha(repo_root)

    ok_disk, disk_stats = check_disk_space(
        repo_root, required_gib=0.25, min_free_gib=min_free_disk_gib
    )
    if not ok_disk:
        raise M8PreflightRefusalError(
            f"M8 REFUSED: insufficient free disk space ({disk_stats['free_gib']:.2f} GiB < "
            f"{min_free_disk_gib:.2f})."
        )

    actual_hashes = verify_six_pinned_hashes(repo_root, pinned_hashes=pinned_hashes)
    reports = verify_m6_m7_reports_independent(repo_root, actual_hashes)
    policy = reports["policy"]

    if verify_live_onnx_parity:
        ckpt_path = repo_root / FROZEN_ARTIFACT_PATHS["checkpoint"]
        onnx_path = repo_root / FROZEN_ARTIFACT_PATHS["onnx"]
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        base = build_efficientnet_b0(
            num_classes=int(policy["model"]["num_classes"]),
            pretrained=False,
        )
        base.load_state_dict(ckpt["model_state_dict"], strict=True)
        cam_m = EfficientNetB0WithCAM(base).eval()
        torch.manual_seed(int(policy.get("seed", 2026)))
        probe_x = torch.randn((1, 3, 512, 512), dtype=torch.float32)
        parity = verify_cam_onnx_parity(cam_m, onnx_path, probe_x, max_abs_tolerance=5e-5)
        if not parity["passed"]:
            raise M8PreflightRefusalError(
                f"M8 REFUSED: live PyTorch vs. ONNX CPU parity failed "
                f"({parity['max_abs_logit_diff']})."
            )

    lock_info = inspect_lock_file(repo_root / lock_rel)
    if lock_info["exists"]:
        detail = lock_info.get("error") or lock_info.get("state")
        raise M8PreflightRefusalError(
            f"M8 REFUSED: existing lock {lock_rel} in state {lock_info['state']} ({detail})."
        )

    return {
        "schema_version": 1,
        "git_sha": git_sha,
        "working_tree_dirty": dirty,
        "disk_stats": disk_stats,
        "hashes": actual_hashes,
        "policy": policy,
        "lock_status": lock_info["state"],
        "test_partition_accessed": False,
        "reports_verified": {
            "m6_oof_rows": reports["m6_summary"]["oof_rows"],
            "m6_probe_rows": reports["m6_summary"]["probe_rows"],
            "m7_onnx_probes_passed": True,
            "m7_cam_sanity_passed": True,
            "m7_browser_e2e_passed": True,
        },
    }


def _specificity_at_sensitivity(
    y_bin: np.ndarray,
    p_ref: np.ndarray,
    target_sens: float = 0.90,
) -> float:
    fpr, tpr, _ = roc_curve(y_bin, p_ref)
    valid = tpr >= target_sens
    if not np.any(valid):
        return 0.0
    return float(1.0 - np.min(fpr[valid]))


def _sensitivity_at_specificity(
    y_bin: np.ndarray,
    p_ref: np.ndarray,
    target_spec: float = 0.95,
) -> float:
    fpr, tpr, _ = roc_curve(y_bin, p_ref)
    spec = 1.0 - fpr
    valid = spec >= target_spec
    if not np.any(valid):
        return 0.0
    return float(np.max(tpr[valid]))


def _quality_flagged_flags(
    q_diag: dict[str, Any],
    q_bounds: dict[str, Any],
) -> bool:
    blur_low = float(q_diag["blur_laplacian_var"]) < float(q_bounds["blur_laplacian_var_p05"])
    luma_low = float(q_diag["exposure_mean_luma"]) < float(q_bounds["exposure_mean_luma_p05"])
    luma_high = float(q_diag["exposure_mean_luma"]) > float(q_bounds["exposure_mean_luma_p95"])
    glare_high = float(q_diag["glare_saturated_fraction"]) > float(
        q_bounds["glare_saturated_fraction_p95"]
    )
    return bool(blur_low or luma_low or luma_high or glare_high)


def _bootstrap_referable_metrics(
    y_true_grade: np.ndarray,
    p_ref: np.ndarray,
    logits: np.ndarray,
    tau: float,
    temperature_t: float,
    decision_threshold: float,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Compute stratified image-level bootstrap 95% CIs aligned with Protocol §2."""
    if n_resamples <= 0:
        return {"n_resamples": 0, "intervals": {}}
    y_t = np.asarray(y_true_grade, dtype=int)
    p_arr = np.asarray(p_ref, dtype=np.float64)
    l_arr = np.asarray(logits, dtype=np.float64)
    y_bin = (y_t >= 2).astype(int)
    strata = [np.where(y_t == g)[0] for g in range(5)]

    rng = np.random.default_rng(seed)
    metrics_buf: dict[str, list[float]] = {
        "auroc": [],
        "auprc": [],
        "accuracy": [],
        "qwk": [],
        "selective_coverage": [],
        "selective_risk": [],
    }
    for _ in range(n_resamples):
        idx = np.concatenate(
            [rng.choice(s, size=len(s), replace=True) for s in strata if len(s) > 0]
        )
        yb_s = y_bin[idx]
        yg_s = y_t[idx]
        p_s = p_arr[idx]
        l_s = l_arr[idx]
        probs_s = softmax_np(l_s / temperature_t)
        pred_g_s = np.argmax(probs_s, axis=1)

        if len(np.unique(yb_s)) == 2:
            ref_m = compute_referable_metrics(yg_s, p_s, threshold=decision_threshold)
            metrics_buf["auroc"].append(ref_m["auroc"])
            metrics_buf["auprc"].append(ref_m["auprc"])

        mc_m = compute_multiclass_metrics(yg_s, pred_g_s)
        metrics_buf["accuracy"].append(mc_m["accuracy"])
        if np.isfinite(mc_m["quadratic_weighted_kappa"]):
            metrics_buf["qwk"].append(mc_m["quadratic_weighted_kappa"])

        u_s = compute_all_uncertainty_scores(probs_s)["referable_boundary"]
        sel_m = evaluate_uncertainty_at_threshold(
            y_true_grade=yg_s,
            pred_grade=pred_g_s,
            p_referable=p_s,
            uncertainty_scores=u_s,
            uncertainty_threshold=tau,
            decision_threshold=decision_threshold,
            task="referable",
        )
        metrics_buf["selective_coverage"].append(sel_m["coverage"])
        if sel_m["selective_risk"] is not None:
            metrics_buf["selective_risk"].append(float(sel_m["selective_risk"]))

    intervals: dict[str, Any] = {}
    for k, vals in metrics_buf.items():
        if not vals:
            intervals[k] = None
        else:
            arr = np.asarray(vals, dtype=np.float64)
            intervals[k] = {
                "mean": float(np.mean(arr)),
                "ci_low": float(np.quantile(arr, 0.025)),
                "ci_high": float(np.quantile(arr, 0.975)),
                "n_valid": int(len(arr)),
            }
    return {"n_resamples": n_resamples, "seed": seed, "intervals": intervals}


def summarize_partition_predictions(
    df: pd.DataFrame,
    logits: np.ndarray,
    policy: dict[str, Any],
    *,
    bootstrap_resamples: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute full classification, calibration, selective, and quality summary for one split."""
    temperature_t = float(policy["calibration"]["frozen_temperature_T"])
    tau = float(policy["selective_prediction"]["frozen_threshold_nested_median"])
    decision_thr = float(policy["model"]["referable_decision_threshold"])
    ece_bins = int(policy["calibration"]["ece_n_bins"])

    y_grade = df["true_dr_grade"].to_numpy(dtype=int)
    y_bin = (y_grade >= 2).astype(int)
    probs_raw = softmax_np(logits)
    probs_cal = softmax_np(logits / temperature_t)
    p_ref_raw = referable_probs_from_5class(probs_raw)
    p_ref_cal = referable_probs_from_5class(probs_cal)
    pred_grade_raw = np.argmax(probs_raw, axis=1)
    pred_grade_cal = np.argmax(probs_cal, axis=1)

    single_class = len(np.unique(y_bin)) < 2
    if not single_class:
        ref_cal = compute_referable_metrics(y_grade, p_ref_cal, threshold=decision_thr)
        ref_cal["sensitivity_at_specificity_95"] = _sensitivity_at_specificity(
            y_bin, p_ref_cal, target_spec=0.95
        )
        ref_cal["specificity_at_sensitivity_90"] = _specificity_at_sensitivity(
            y_bin, p_ref_cal, target_sens=0.90
        )
        ref_cal = sanitize_m8_referable_metrics(ref_cal)
        ref_raw = sanitize_m8_referable_metrics(
            compute_referable_metrics(y_grade, p_ref_raw, threshold=decision_thr)
        )
    else:
        ref_cal = {"n": int(len(y_grade)), "note": "single referable class in partition"}
        ref_raw = {"n": int(len(y_grade)), "note": "single referable class in partition"}

    mc_cal = compute_multiclass_metrics(y_grade, pred_grade_cal)
    mc_raw = compute_multiclass_metrics(y_grade, pred_grade_raw)
    cal_eval = evaluate_calibration(logits, y_grade, temperature=temperature_t, n_bins=ece_bins)

    scores_cal = compute_all_uncertainty_scores(probs_cal)
    selective_by_score: dict[str, Any] = {}
    for s_name, u_arr in scores_cal.items():
        rc = compute_risk_coverage_for_score(
            y_true_grade=y_grade,
            pred_grade=pred_grade_cal,
            p_referable=p_ref_cal,
            uncertainty_scores=u_arr,
            score_name=s_name,
            decision_threshold=decision_thr,
            task="referable",
        )
        op_point = None
        if s_name == "referable_boundary":
            op_point = evaluate_uncertainty_at_threshold(
                y_true_grade=y_grade,
                pred_grade=pred_grade_cal,
                p_referable=p_ref_cal,
                uncertainty_scores=u_arr,
                uncertainty_threshold=tau,
                decision_threshold=decision_thr,
                task="referable",
            )
        selective_by_score[s_name] = {
            "aurc": rc["aurc"],
            "e_aurc": rc["e_aurc"],
            "fixed_coverage_points": {
                k: {
                    "coverage": v["coverage"],
                    "selective_risk": v["selective_risk"],
                }
                for k, v in rc["fixed_coverage_points"].items()
            },
            "frozen_operating_point": op_point,
        }

    q_flagged = df["quality_flagged"].to_numpy(dtype=bool)
    u_primary = scores_cal["referable_boundary"]
    unc_ans = u_primary <= tau
    joint_ans = unc_ans & (~q_flagged)
    pred_bin = (p_ref_cal >= decision_thr).astype(int)
    joint_cov = float(np.mean(joint_ans)) if len(joint_ans) else 0.0
    joint_risk = (
        float(np.mean(pred_bin[joint_ans] != y_bin[joint_ans])) if np.any(joint_ans) else None
    )

    bootstrap = _bootstrap_referable_metrics(
        y_true_grade=y_grade,
        p_ref=p_ref_cal,
        logits=logits,
        tau=tau,
        temperature_t=temperature_t,
        decision_threshold=decision_thr,
        n_resamples=bootstrap_resamples,
        seed=seed,
    )

    return {
        "n": int(len(df)),
        "referable_calibrated": ref_cal,
        "referable_raw": ref_raw,
        "multiclass_calibrated": mc_cal,
        "multiclass_raw": mc_raw,
        "calibration": {
            "raw": cal_eval["raw"],
            "calibrated": cal_eval["calibrated"],
        },
        "selective_referable": selective_by_score,
        "quality_diagnostics": {
            "is_learned_gradability_model": False,
            "quality_flag_rate": float(np.mean(q_flagged)),
            "uncertainty_only_coverage": float(np.mean(unc_ans)),
            "joint_quality_uncertainty_coverage": joint_cov,
            "joint_quality_uncertainty_risk": joint_risk,
        },
        "bootstrap_ci": bootstrap,
    }


def evaluate_records_with_frozen_model(
    records: list[DatasetRecord],
    *,
    partition_name: str,
    cam_model: EfficientNetB0WithCAM,
    ort_session: ort.InferenceSession,
    preprocess_spec: Any,
    policy: dict[str, Any],
    device: torch.device,
    include_corruptions: bool = False,
    corruption_families: tuple[str, ...] = CORRUPTION_FAMILIES,
    severity_levels: tuple[int, ...] = SEVERITY_LEVELS,
    base_seed: int = 2026,
    batch_size: int = 4,
) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Run deterministic frozen model inference and ONNX clean parity check over records."""
    temperature_t = float(policy["calibration"]["frozen_temperature_T"])
    tau = float(policy["selective_prediction"]["frozen_threshold_nested_median"])
    decision_thr = float(policy["model"]["referable_decision_threshold"])
    q_bounds = policy["quality_diagnostics"]["clean_403_reference_bounds_p05_p95"]

    rows: list[dict[str, Any]] = []
    all_logits: list[np.ndarray] = []
    max_onnx_clean_diff = 0.0
    ort_input_name = ort_session.get_inputs()[0].name

    cam_model.eval()
    for rec in records:
        bgr = cv2.imread(str(rec.image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to load image: {rec.image_path}")
        rgb_orig = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        clean_rgb = preprocess_to_resized_rgb_uint8(rgb_orig, preprocess_spec)
        clean_tensor = normalize_rgb_uint8(clean_rgb, preprocess_spec)
        if clean_tensor.dtype != torch.float32 or tuple(clean_tensor.shape) != (3, 512, 512):
            raise AssertionError(
                f"Invalid tensor shape {tuple(clean_tensor.shape)} for {rec.canonical_id}"
            )

        # Cross-verify PyTorch vs exported FP32 ONNX CPU parity on every clean image
        with torch.inference_mode():
            pt_logits_t, pt_cam_t = cam_model(clean_tensor.unsqueeze(0).to(device))
            pt_clean = pt_logits_t.detach().cpu().numpy().astype(np.float32)[0]
            cam_clean = pt_cam_t.detach().cpu().numpy().astype(np.float32)[0]
        if not np.isfinite(pt_clean).all() or not np.isfinite(cam_clean).all():
            raise AssertionError(f"Non-finite model output on {rec.canonical_id}")

        ort_logits_raw = ort_session.run(
            None, {ort_input_name: clean_tensor.unsqueeze(0).numpy().astype(np.float32)}
        )[0][0]
        clean_diff = float(np.max(np.abs(pt_clean - np.asarray(ort_logits_raw, dtype=np.float32))))
        max_onnx_clean_diff = max(max_onnx_clean_diff, clean_diff)
        if clean_diff > 1e-4:
            raise AssertionError(
                f"Clean PyTorch vs ONNX parity exceeded 1e-4 on {rec.canonical_id}: {clean_diff}"
            )

        cond_list: list[tuple[str, str, int, np.ndarray]] = [("clean", "clean", 0, clean_rgb)]
        if include_corruptions:
            for fam in corruption_families:
                pseed = derive_corruption_seed(rec.canonical_id, fam, base_seed=base_seed)
                for sev in severity_levels:
                    corr_rgb = apply_corruption(clean_rgb, fam, int(sev), seed=pseed)
                    cond_list.append(("corrupted", fam, int(sev), corr_rgb))

        for start in range(0, len(cond_list), max(1, batch_size)):
            chunk = cond_list[start : start + max(1, batch_size)]
            tensors = [normalize_rgb_uint8(c[3], preprocess_spec) for c in chunk]
            batch_t = torch.stack(tensors, dim=0).to(device=device, dtype=torch.float32)
            with torch.inference_mode():
                b_logits_t, _ = cam_model(batch_t)
            b_logits = b_logits_t.detach().cpu().numpy().astype(np.float32)
            if not np.isfinite(b_logits).all():
                raise AssertionError(f"Non-finite batch logits on {rec.canonical_id}")

            probs_cal = softmax_np(b_logits.astype(np.float64) / temperature_t)
            p_ref_cal = referable_probs_from_5class(probs_cal)
            u_scores = compute_all_uncertainty_scores(probs_cal)

            for idx, (cond, fam, sev, rgb_img) in enumerate(chunk):
                q_diag = compute_quality_diagnostics(rgb_img)
                q_flag = _quality_flagged_flags(q_diag, q_bounds)
                p_ref_val = float(p_ref_cal[idx])
                u_val = float(u_scores["referable_boundary"][idx])
                pred_g = int(np.argmax(probs_cal[idx]))
                l_vec = b_logits[idx]
                all_logits.append(l_vec)
                rows.append(
                    {
                        "partition": partition_name,
                        "canonical_id": rec.canonical_id,
                        "true_dr_grade": int(rec.dr_grade),
                        "true_referable": bool(rec.referable_dr),
                        "condition": cond,
                        "corruption_family": fam,
                        "severity": int(sev),
                        "pred_dr_grade": pred_g,
                        "calibrated_p_referable": p_ref_val,
                        "pred_referable": bool(p_ref_val >= decision_thr),
                        "u_referable_boundary": u_val,
                        "u_max_prob_complement": float(u_scores["max_prob_complement"][idx]),
                        "u_predictive_entropy_norm": float(
                            u_scores["predictive_entropy_norm"][idx]
                        ),
                        "abstained": bool(u_val > tau),
                        "quality_flagged": q_flag,
                        "blur_laplacian_var": float(q_diag["blur_laplacian_var"]),
                        "exposure_mean_luma": float(q_diag["exposure_mean_luma"]),
                        "glare_saturated_fraction": float(q_diag["glare_saturated_fraction"]),
                        "logit_0": float(l_vec[0]),
                        "logit_1": float(l_vec[1]),
                        "logit_2": float(l_vec[2]),
                        "logit_3": float(l_vec[3]),
                        "logit_4": float(l_vec[4]),
                    }
                )

    df = pd.DataFrame(rows)
    logits_arr = np.vstack(all_logits).astype(np.float64)
    return df, logits_arr, max_onnx_clean_diff


def run_m8_evaluation_pipeline(
    *,
    primary_records: list[DatasetRecord],
    sensitivity_records: list[DatasetRecord],
    dev_records: list[DatasetRecord] | None = None,
    checkpoint_path: Path,
    onnx_path: Path,
    preprocess_spec_path: Path,
    policy_path: Path,
    out_report_path: Path,
    out_predictions_csv: Path,
    git_sha: str,
    hashes: dict[str, str],
    is_real_locked_test: bool,
    quarantined_id: str = "test/IDRiD_064",
    include_corruptions: bool = True,
    corruption_families: tuple[str, ...] = CORRUPTION_FAMILIES,
    severity_levels: tuple[int, ...] = SEVERITY_LEVELS,
    bootstrap_resamples: int = 2000,
    seed: int = 2026,
    batch_size: int = 4,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Execute full protocol-compliant M8 evaluation over injected primary & sensitivity records."""
    if dev_records is not None:
        verify_partition_disjointness(dev_records, primary_records)
        verify_partition_disjointness(dev_records, sensitivity_records)
    verify_test_view_relationship(
        primary_records, sensitivity_records, quarantined_id=quarantined_id
    )

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    preprocess_spec = load_preprocess_spec(preprocess_spec_path)
    eval_device = device if device is not None else torch.device("cpu")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    base_model = build_efficientnet_b0(
        num_classes=int(policy["model"]["num_classes"]),
        pretrained=False,
    )
    base_model.load_state_dict(ckpt["model_state_dict"], strict=True)
    cam_model = EfficientNetB0WithCAM(base_model).to(eval_device).eval()

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    ort_session = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )

    prim_df, prim_logits, prim_onnx_diff = evaluate_records_with_frozen_model(
        primary_records,
        partition_name="primary_test",
        cam_model=cam_model,
        ort_session=ort_session,
        preprocess_spec=preprocess_spec,
        policy=policy,
        device=eval_device,
        include_corruptions=include_corruptions,
        corruption_families=corruption_families,
        severity_levels=severity_levels,
        base_seed=seed,
        batch_size=batch_size,
    )
    sens_df, sens_logits, sens_onnx_diff = evaluate_records_with_frozen_model(
        sensitivity_records,
        partition_name="official_test_sensitivity",
        cam_model=cam_model,
        ort_session=ort_session,
        preprocess_spec=preprocess_spec,
        policy=policy,
        device=eval_device,
        include_corruptions=False,
        base_seed=seed,
        batch_size=batch_size,
    )

    clean_mask = prim_df["condition"] == "clean"
    clean_primary_summary = summarize_partition_predictions(
        prim_df[clean_mask].reset_index(drop=True),
        prim_logits[clean_mask.to_numpy()],
        policy,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    sensitivity_summary = summarize_partition_predictions(
        sens_df,
        sens_logits,
        policy,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )

    corruption_summaries: dict[str, Any] = {}
    if include_corruptions:
        for fam in corruption_families:
            for sev in severity_levels:
                c_mask = (prim_df["corruption_family"] == fam) & (prim_df["severity"] == int(sev))
                key = f"{fam}_s{int(sev)}"
                corruption_summaries[key] = summarize_partition_predictions(
                    prim_df[c_mask].reset_index(drop=True),
                    prim_logits[c_mask.to_numpy()],
                    policy,
                    bootstrap_resamples=bootstrap_resamples,
                    seed=seed,
                )

    combined_df = pd.concat([prim_df, sens_df], ignore_index=True)
    atomic_write_csv(combined_df, out_predictions_csv)

    report: dict[str, Any] = {
        "schema_version": 1,
        "milestone": "M8_TEST_EVALUATION",
        "test_partition_accessed": bool(is_real_locked_test),
        "synthetic_fixture_run": not bool(is_real_locked_test),
        "git_sha": git_sha,
        "seed": int(seed),
        "frozen_hashes": hashes,
        "model_provenance": {
            "head_type": policy["model"]["head_type"],
            "coral_evaluated": False,
            "selected_checkpoint_fold": int(policy["model"]["selected_checkpoint_fold"]),
            "retrained_on_all_403": False,
            "oof_calibration_approximation_note": (
                "Scalar T and median nested threshold tau originate from M6 5-fold pooled/nested "
                "OOF logits across 403 dev examples and are approximate for single Fold-3."
            ),
            "max_clean_pytorch_vs_onnx_diff": float(max(prim_onnx_diff, sens_onnx_diff)),
        },
        "conformal_prediction": {
            "status": "NOT_RUN",
            "coverage_guarantee_claimed": False,
        },
        "primary_test_clean": clean_primary_summary,
        "official_test_sensitivity_clean": sensitivity_summary,
        "primary_test_corrupted": corruption_summaries,
        "artifacts": {
            "predictions_csv": str(out_predictions_csv),
        },
    }
    atomic_write_json(out_report_path, report)
    return report
