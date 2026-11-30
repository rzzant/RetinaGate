"""M5 controlled-corruption robustness evaluation for M3 Exp B checkpoints.

Scope & Protocol Discrepancy Note:
- Evaluates the five M3 Experiment B EfficientNet-B0 5-class weighted CE fold checkpoints
  (`artifacts/m3_exp_b/fold_{0..4}_best.pt`). M3 Experiment A is out of scope.
- `docs/PROTOCOL.md` Section 3 originally registered an ordinal CORAL head as primary and
  5-class cross-entropy as baseline. In M3, only 5-class weighted CE (Exp B) and frozen
  logistic regression (Exp A) were trained; Exp B is therefore evaluated transparently as the
  actual trained 5-class softmax model, not silently represented as the CORAL architecture.
- Raw probabilities and metrics are the primary uncalibrated results.
- Primary calibrated OOF metrics use nested leave-one-fold-out temperatures `T_f` from M4.
- Pooled `T = 1.134606338126036` (fit across all 403 clean M3 Exp B OOF logits) and proposed
  abstention threshold `0.2583426937421007` are reported strictly as secondary/exploratory
  development references, never as independent test validation.
- Strictly development-only (`effective_train`, 403 images); never accesses locked test splits
  or calls `load_test_identifiers_only()`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import shutil
import subprocess
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from retinagate.calibration import (
    binary_brier,
    compute_ece_equal_mass,
    multiclass_brier,
    multiclass_nll,
)
from retinagate.corruptions import (
    CORRUPTION_FAMILIES,
    SEVERITY_LEVELS,
    corruption_spec_sha256,
    derive_corruption_seed,
)
from retinagate.corruptions.synthetic import apply_corruption
from retinagate.data import IDRiDAdapter, verify_dev_records_clean
from retinagate.metrics import (
    compute_multiclass_metrics,
    compute_referable_metrics,
    referable_probs_from_5class,
    softmax_np,
)
from retinagate.models import MODEL_SPEC, build_efficientnet_b0
from retinagate.preprocessing import load_preprocess_spec, normalize_rgb_uint8
from retinagate.quality import compute_quality_diagnostics
from retinagate.results import (
    current_git_sha,
    package_versions,
    sha256_file,
    update_results_manifest,
)
from retinagate.selective import (
    compute_risk_coverage_curve,
    evaluate_abstention_at_threshold,
    referable_uncertainty,
)
from retinagate.training import load_cache_entries, verify_cv_folds

PROTOCOL_DISCREPANCY_NOTE = (
    "docs/PROTOCOL.md Section 3 originally registered an ordinal CORAL head as primary and "
    "5-class cross-entropy as secondary baseline. M3 actually trained 5-class weighted CE "
    "EfficientNet-B0 (Exp B) and frozen LogReg (Exp A). M5 evaluates M3 Exp B checkpoints "
    "directly and does not misrepresent them as the original CORAL architecture."
)

SYNTHETIC_512_LIMITATION_NOTE = (
    "All 10 corruption families are synthetic transforms applied at the standardized 512x512 "
    "post-FOV-crop and post-downsampling stage rather than raw camera optical acquisition "
    "(4288x2848); synthetic corruptions approximate signal degradation and do not substitute "
    "for real clinical ungradable captures."
)


@dataclass(frozen=True)
class ProtocolDiscrepancyNote:
    """Structured provenance record documenting protocol vs implemented M3 model."""

    registered_primary_head: str = "CORAL ordinal head (shared weights + 4 ordered biases)"
    evaluated_m3_model: str = (
        "M3 Exp B: torchvision.models.efficientnet_b0 with 5-class weighted CE "
        "(logits for DR grades [0, 1, 2, 3, 4])"
    )
    excluded_m3_model: str = "M3 Exp A (frozen ImageNet features + LogisticRegression)"
    coral_evaluated: bool = False
    protocol_addendum: str = "docs/PROTOCOL.md (2026-11-30 Protocol-Deviation Addendum)"
    explanation: str = PROTOCOL_DISCREPANCY_NOTE


@dataclass(frozen=True)
class M5EvalConfig:
    """Versioned runtime and evaluation settings for M5 controlled-corruption evaluation."""

    schema_version: int = 1
    base_seed: int = 2026
    batch_size: int = 4
    num_workers: int = 0
    bootstrap_resamples: int = 2000
    referable_decision_threshold: float = 0.5
    ece_n_bins: int = 10
    min_free_disk_gib: float = 1.5
    smoke_required_disk_gib: float = 0.01
    full_required_disk_gib: float = 0.05

    def sha256(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


class M5EvaluationError(RuntimeError):
    """Fail-closed evaluation error carrying a structured error report path/payload."""

    def __init__(self, message: str, error_report: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.error_report = error_report


def sanitize_json_value(value: Any) -> Any:
    """Convert non-finite floats (NaN/Inf) to None recursively for RFC-strict JSON."""
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(v) for v in value]
    return value


def _write_json_atomic(target_path: Path, payload: dict[str, Any]) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    clean_payload = sanitize_json_value(payload)
    encoded = json.dumps(clean_payload, indent=2, allow_nan=False) + "\n"
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as f:
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _write_csv_gz_atomic(target_path: Path, df: pd.DataFrame) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    try:
        df.to_csv(tmp_path, index=False, compression="gzip")
        with tmp_path.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _is_git_dirty(repo_root: Path) -> bool | None:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=all"],
            check=True,
            capture_output=True,
            text=True,
        )
        return bool(res.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _require_clean_git_for_full(repo_root: Path, resume: bool = False) -> None:
    """Refuse full-sweep execution when the Git working tree is dirty."""
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=all"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise M5EvaluationError(
            "Refusing full M5 evaluation: unable to verify clean Git repository state."
        ) from exc

    dirty_lines = [line for line in res.stdout.splitlines() if line.strip()]
    if resume:
        allowed_prefixes = (
            "results/m5/folds/",
            "results/m5/folds",
            "results/m5/m5_error_report.json",
        )
        dirty_lines = [
            line
            for line in dirty_lines
            if not (
                line[:2] == "??"
                and (
                    line[3:].strip().startswith(allowed_prefixes[0])
                    or line[3:].strip() in allowed_prefixes[1:]
                )
            )
        ]

    if dirty_lines:
        sample = "; ".join(dirty_lines[:5])
        raise M5EvaluationError(
            f"Refusing full M5 evaluation on dirty Git working tree ({sample}). "
            "Commit or clean changes before running mode='full'."
        )


def derive_clean_parity_tolerance(backend: str) -> tuple[float, str]:
    """Derive clean-logit parity tolerance from IEEE-754 float32 and backend behavior.

    M3 Exp B evaluated with float32 on MPS (`val_batch_size=8`), whereas M5 evaluates with
    float32 (`batch_size=4`). Floating-point matrix/conv reduction order differences in float32
    (`eps = 2^-23 ~= 1.192e-7`) across batch sizes and MPS/CPU backends typically sit around
    `1e-6` to `3e-5` (M5 MPS smoke diff `1.192e-6`; M2 ORT/PyTorch/Chrome audit `3.46e-6`),
    while M2's `+1e-3` input negative control gave `8.43e-4`.
    """
    eps_f32 = float(np.finfo(np.float32).eps)
    if backend.startswith("mps"):
        tol = 1e-4
        rationale = (
            f"MPS float32 (eps={eps_f32:.3e}) batch-size/Metal reduction tolerance set to "
            f"{tol:.1e} (~840x float32 eps; ~84x above observed MPS smoke diff 1.192e-6 and "
            "~8.4x below M2 +1e-3 negative-control diff 8.43e-4); also requires 100% predicted "
            "grade agreement."
        )
    else:
        tol = 5e-5
        rationale = (
            f"CPU float32 (eps={eps_f32:.3e}) reduction tolerance set to {tol:.1e} "
            "(~420x float32 eps; allows minor batch-order/CPU vs M3 MPS float32 accumulation "
            "differences while remaining >16x below M2 negative-control diff 8.43e-4); also "
            "requires 100% predicted grade agreement."
        )
    return tol, rationale


def build_condition_schedule(canonical_id: str, base_seed: int = 2026) -> list[dict[str, Any]]:
    """Build the 51 conditions (1 clean + 10x5 corrupted with paired seeds) for one image."""
    specs: list[dict[str, Any]] = [
        {
            "condition": "clean",
            "corruption_family": "clean",
            "severity": 0,
            "paired_seed": None,
        }
    ]
    for family in CORRUPTION_FAMILIES:
        paired_seed = derive_corruption_seed(canonical_id, family, base_seed=base_seed)
        for severity in SEVERITY_LEVELS:
            specs.append(
                {
                    "condition": "corrupted",
                    "corruption_family": family,
                    "severity": int(severity),
                    "paired_seed": int(paired_seed),
                }
            )
    return specs


def _expected_condition_keys() -> set[tuple[str, str, int]]:
    keys: set[tuple[str, str, int]] = {("clean", "clean", 0)}
    for family in CORRUPTION_FAMILIES:
        for severity in SEVERITY_LEVELS:
            keys.add(("corrupted", family, int(severity)))
    return keys


def load_verified_fold_checkpoint(
    ckpt_path: Path,
    expected_fold: int,
    expected_sha256: str,
    device: torch.device,
) -> tuple[nn.Module, str, dict[str, Any]]:
    """Load one M3 Exp B fold checkpoint after verifying its SHA-256 and fold metadata."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing fold checkpoint: {ckpt_path}")

    actual_sha = sha256_file(ckpt_path)
    if actual_sha != expected_sha256:
        raise AssertionError(
            f"Checkpoint SHA-256 mismatch for {ckpt_path}: "
            f"expected {expected_sha256}, got {actual_sha}"
        )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if int(ckpt["fold"]) != int(expected_fold):
        raise AssertionError(
            f"Checkpoint fold mismatch in {ckpt_path}: "
            f"expected fold {expected_fold}, got {ckpt['fold']}"
        )

    model = build_efficientnet_b0(num_classes=5, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    model.to(device)
    meta = {
        "fold": int(ckpt["fold"]),
        "best_epoch": int(ckpt["best_epoch"]),
        "best_val_ce_loss": float(ckpt["best_val_ce_loss"]),
        "checkpoint_sha256": actual_sha,
    }
    return model, actual_sha, meta


def _current_mps_memory_bytes(device: torch.device) -> dict[str, int] | None:
    if device.type != "mps" or not hasattr(torch, "mps"):
        return None
    stats: dict[str, int] = {}
    if hasattr(torch.mps, "current_allocated_memory"):
        stats["mps_current_allocated_bytes"] = int(torch.mps.current_allocated_memory())
    if hasattr(torch.mps, "driver_allocated_memory"):
        stats["mps_driver_allocated_bytes"] = int(torch.mps.driver_allocated_memory())
    return stats or None


def _compute_row_predictions(
    canonical_id: str,
    entry: dict[str, Any],
    fold_id: int,
    checkpoint_id: str,
    checkpoint_sha256: str,
    cond_spec: dict[str, Any],
    logits_f32: np.ndarray,
    quality_diag: dict[str, Any],
    nested_temperature: float,
    pooled_temperature: float,
    decision_threshold: float,
    proposed_uncertainty_threshold: float,
) -> dict[str, Any]:
    """Build one complete per-(image, condition) prediction row from raw float32 logits."""
    logits_2d = np.asarray(logits_f32, dtype=np.float32).reshape(1, 5)
    raw_probs = softmax_np(logits_2d)[0]
    raw_p_ref = float(referable_probs_from_5class(raw_probs.reshape(1, 5))[0])
    raw_pred = int(np.argmax(raw_probs))
    raw_top_conf = float(np.max(raw_probs))
    raw_unc = float(referable_uncertainty(np.array([raw_p_ref], dtype=np.float64))[0])

    # Primary calibrated OOF predictions: nested leave-one-fold-out temperature T_f
    nested_probs = softmax_np(logits_2d / np.float32(nested_temperature))[0]
    nested_p_ref = float(referable_probs_from_5class(nested_probs.reshape(1, 5))[0])
    nested_pred = int(np.argmax(nested_probs))
    nested_top_conf = float(np.max(nested_probs))
    nested_unc = float(referable_uncertainty(np.array([nested_p_ref], dtype=np.float64))[0])

    # Secondary descriptive reference: pooled OOF T (fit across all 403 clean OOF logits)
    pooled_probs = softmax_np(logits_2d / np.float32(pooled_temperature))[0]
    pooled_p_ref = float(referable_probs_from_5class(pooled_probs.reshape(1, 5))[0])
    pooled_pred = int(np.argmax(pooled_probs))
    pooled_top_conf = float(np.max(pooled_probs))
    pooled_unc = float(referable_uncertainty(np.array([pooled_p_ref], dtype=np.float64))[0])

    y_grade = int(entry["dr_grade"])
    y_ref = bool(y_grade >= 2)

    return {
        "canonical_id": canonical_id,
        "source_sha256": str(entry["source_sha256"]),
        "true_dr_grade": y_grade,
        "true_referable": y_ref,
        "fold": int(fold_id),
        "checkpoint_id": checkpoint_id,
        "checkpoint_sha256": checkpoint_sha256,
        "condition": str(cond_spec["condition"]),
        "corruption_family": str(cond_spec["corruption_family"]),
        "severity": int(cond_spec["severity"]),
        "paired_seed": cond_spec["paired_seed"],
        "logit_0": float(logits_2d[0, 0]),
        "logit_1": float(logits_2d[0, 1]),
        "logit_2": float(logits_2d[0, 2]),
        "logit_3": float(logits_2d[0, 3]),
        "logit_4": float(logits_2d[0, 4]),
        "raw_prob_0": float(raw_probs[0]),
        "raw_prob_1": float(raw_probs[1]),
        "raw_prob_2": float(raw_probs[2]),
        "raw_prob_3": float(raw_probs[3]),
        "raw_prob_4": float(raw_probs[4]),
        "raw_pred_dr_grade": raw_pred,
        "raw_p_referable": raw_p_ref,
        "raw_top_class_confidence": raw_top_conf,
        "raw_uncertainty_referable": raw_unc,
        "correct_5class_raw": bool(raw_pred == y_grade),
        "correct_referable_raw": bool((raw_p_ref >= decision_threshold) == y_ref),
        "nested_temperature": float(nested_temperature),
        "cal_nested_prob_0": float(nested_probs[0]),
        "cal_nested_prob_1": float(nested_probs[1]),
        "cal_nested_prob_2": float(nested_probs[2]),
        "cal_nested_prob_3": float(nested_probs[3]),
        "cal_nested_prob_4": float(nested_probs[4]),
        "cal_nested_pred_dr_grade": nested_pred,
        "cal_nested_p_referable": nested_p_ref,
        "cal_nested_top_class_confidence": nested_top_conf,
        "cal_nested_uncertainty_referable": nested_unc,
        "abstain_nested_at_proposed_threshold": bool(nested_unc > proposed_uncertainty_threshold),
        "correct_referable_cal_nested": bool((nested_p_ref >= decision_threshold) == y_ref),
        "pooled_temperature_secondary": float(pooled_temperature),
        "cal_pooled_p_referable_secondary": pooled_p_ref,
        "cal_pooled_pred_dr_grade_secondary": pooled_pred,
        "cal_pooled_top_class_confidence_secondary": pooled_top_conf,
        "cal_pooled_uncertainty_referable_secondary": pooled_unc,
        "abstain_pooled_at_proposed_threshold_secondary": bool(
            pooled_unc > proposed_uncertainty_threshold
        ),
        "correct_referable_cal_pooled_secondary": bool(
            (pooled_p_ref >= decision_threshold) == y_ref
        ),
        "blur_laplacian_var": float(quality_diag["blur_laplacian_var"]),
        "blur_tenengrad": float(quality_diag["blur_tenengrad"]),
        "exposure_mean_luma": float(quality_diag["exposure_mean_luma"]),
        "exposure_std_luma": float(quality_diag["exposure_std_luma"]),
        "exposure_p05_luma": float(quality_diag["exposure_p05_luma"]),
        "exposure_p95_luma": float(quality_diag["exposure_p95_luma"]),
        "underexposed_fraction": float(quality_diag["underexposed_fraction"]),
        "overexposed_fraction": float(quality_diag["overexposed_fraction"]),
        "glare_saturated_fraction": float(quality_diag["glare_saturated_fraction"]),
        "framing_fov_area_ratio": float(quality_diag["framing_fov_area_ratio"]),
        "framing_border_touch_fraction": float(quality_diag["framing_border_touch_fraction"]),
    }


def evaluate_single_image_conditions(
    canonical_id: str,
    entry: dict[str, Any],
    repo_root: Path,
    fold_id: int,
    checkpoint_id: str,
    checkpoint_sha256: str,
    model: nn.Module,
    preprocess_spec: dict[str, Any],
    device: torch.device,
    nested_temperature: float,
    pooled_temperature: float,
    cfg: M5EvalConfig,
    proposed_uncertainty_threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate 1 clean + 50 corrupted conditions for one cached dev image in small batches."""
    if entry.get("split") != "train" or not canonical_id.startswith("train/"):
        raise AssertionError(f"Non-development image blocked from M5 evaluation: {canonical_id}")

    img_path = repo_root / entry["cached_path"]
    if not img_path.exists():
        raise FileNotFoundError(f"Missing cached image: {img_path}")
    actual_cached_sha = sha256_file(img_path)
    if actual_cached_sha != str(entry["cached_sha256"]):
        raise AssertionError(f"Cached PNG SHA-256 mismatch for {canonical_id}")

    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"OpenCV failed reading {img_path}")
    rgb_clean = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb_clean.shape != (512, 512, 3) or rgb_clean.dtype != np.uint8:
        raise AssertionError(
            f"Unexpected cached image contract for {canonical_id}: "
            f"{rgb_clean.shape} {rgb_clean.dtype}"
        )

    cond_specs = build_condition_schedule(canonical_id, base_seed=cfg.base_seed)
    rows: list[dict[str, Any]] = []
    batch_size = max(1, int(cfg.batch_size))
    tensor_dtypes: set[str] = set()
    tensor_shapes: set[tuple[int, ...]] = set()
    logit_shapes: set[tuple[int, ...]] = set()

    model.eval()
    for start in range(0, len(cond_specs), batch_size):
        chunk = cond_specs[start : start + batch_size]
        tensors: list[torch.Tensor] = []
        q_diags: list[dict[str, Any]] = []

        for spec_item in chunk:
            if spec_item["condition"] == "clean":
                rgb_item = rgb_clean.copy()
            else:
                rgb_item = apply_corruption(
                    rgb_clean,
                    str(spec_item["corruption_family"]),
                    int(spec_item["severity"]),
                    seed=int(spec_item["paired_seed"]),
                )
            q_diags.append(compute_quality_diagnostics(rgb_item))
            t = normalize_rgb_uint8(rgb_item, preprocess_spec)
            if t.dtype != torch.float32 or tuple(t.shape) != (3, 512, 512):
                raise AssertionError(f"Unexpected tensor contract: {t.dtype} {tuple(t.shape)}")
            tensor_dtypes.add(str(t.dtype))
            tensor_shapes.add(tuple(t.shape))
            tensors.append(t)

        batch_x = torch.stack(tensors, dim=0).to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            logits_t = model(batch_x)
        logits_np = logits_t.detach().cpu().numpy().astype(np.float32)
        if logits_np.shape != (len(chunk), 5) or not np.isfinite(logits_np).all():
            raise AssertionError(f"Invalid or non-finite logits for {canonical_id}")
        logit_shapes.add(tuple(logits_np.shape))

        for idx, spec_item in enumerate(chunk):
            rows.append(
                _compute_row_predictions(
                    canonical_id=canonical_id,
                    entry=entry,
                    fold_id=fold_id,
                    checkpoint_id=checkpoint_id,
                    checkpoint_sha256=checkpoint_sha256,
                    cond_spec=spec_item,
                    logits_f32=logits_np[idx],
                    quality_diag=q_diags[idx],
                    nested_temperature=nested_temperature,
                    pooled_temperature=pooled_temperature,
                    decision_threshold=cfg.referable_decision_threshold,
                    proposed_uncertainty_threshold=proposed_uncertainty_threshold,
                )
            )

    diagnostics = {
        "n_conditions": len(rows),
        "tensor_dtypes": sorted(tensor_dtypes),
        "single_tensor_shapes": [list(s) for s in sorted(tensor_shapes)],
        "batch_logit_shapes": [list(s) for s in sorted(logit_shapes)],
    }
    return rows, diagnostics


def validate_predictions_df(
    df: pd.DataFrame,
    expected_ids: set[str],
    expected_fold_by_id: dict[str, int] | None = None,
    expected_ckpt_sha_by_fold: dict[int, str] | None = None,
) -> None:
    """Strictly validate row counts, IDs, conditions, uniqueness, and finite values."""
    expected_rows = len(expected_ids) * 51
    if df.empty or len(df) != expected_rows:
        raise AssertionError(
            f"Expected {expected_rows} prediction rows for {len(expected_ids)} images, "
            f"got {len(df)}"
        )

    actual_ids = set(df["canonical_id"].astype(str))
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)[:5]
        extra = sorted(actual_ids - expected_ids)[:5]
        raise AssertionError(
            f"canonical_id mismatch: missing={missing}, extra={extra}"
        )

    key_cols = ["canonical_id", "condition", "corruption_family", "severity"]
    if df.duplicated(subset=key_cols).any():
        raise AssertionError(
            "Duplicate (canonical_id, condition, corruption_family, severity) rows"
        )

    expected_keys = _expected_condition_keys()
    for cid, grp in df.groupby("canonical_id", sort=False):
        if len(grp) != 51:
            raise AssertionError(f"Expected 51 conditions for {cid}, got {len(grp)}")
        cond_set = {
            (str(c), str(f), int(s))
            for c, f, s in zip(grp["condition"], grp["corruption_family"], grp["severity"])
        }
        if cond_set != expected_keys:
            raise AssertionError(f"Condition set mismatch for {cid}")

    logit_cols = ["logit_0", "logit_1", "logit_2", "logit_3", "logit_4"]
    logit_arr = df[logit_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(logit_arr).all():
        raise AssertionError("Non-finite logits detected in predictions")

    prob_cols = [f"raw_prob_{i}" for i in range(5)] + [f"cal_nested_prob_{i}" for i in range(5)]
    prob_arr = df[prob_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(prob_arr).all():
        raise AssertionError("Non-finite probabilities detected in predictions")

    if expected_fold_by_id is not None:
        clean_sub = df[df["condition"] == "clean"]
        for cid, fold_val in zip(clean_sub["canonical_id"].astype(str), clean_sub["fold"]):
            if expected_fold_by_id.get(cid) != int(fold_val):
                raise AssertionError(
                    f"Fold assignment mismatch for {cid}: expected {expected_fold_by_id.get(cid)}, "
                    f"got {int(fold_val)}"
                )

    if expected_ckpt_sha_by_fold is not None:
        for f_val, sha_val in zip(df["fold"], df["checkpoint_sha256"].astype(str)):
            if expected_ckpt_sha_by_fold.get(int(f_val)) != sha_val:
                raise AssertionError(
                    f"Checkpoint SHA mismatch on fold {int(f_val)}: "
                    f"expected {expected_ckpt_sha_by_fold.get(int(f_val))}, got {sha_val}"
                )


def _fold_artifact_paths(repo_root: Path, fold_id: int) -> tuple[Path, Path]:
    fold_dir = repo_root / "results" / "m5" / "folds"
    return (
        fold_dir / f"fold_{fold_id}_predictions.csv.gz",
        fold_dir / f"fold_{fold_id}_meta.json",
    )


def _expected_fold_provenance_token(
    fold_id: int,
    expected_val_ids: list[str],
    expected_ckpt_sha: str,
    nested_temperature: float,
    pooled_temperature: float,
    cfg: M5EvalConfig,
    spec_hashes: dict[str, str],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "fold": int(fold_id),
        "val_ids": sorted(expected_val_ids),
        "expected_row_count": len(expected_val_ids) * 51,
        "checkpoint_sha256": expected_ckpt_sha,
        "nested_temperature": float(nested_temperature),
        "pooled_temperature": float(pooled_temperature),
        "runner_config_hash": cfg.sha256(),
        **spec_hashes,
    }


def _try_load_verified_fold_artifact(
    pred_path: Path,
    meta_path: Path,
    expected_provenance: dict[str, Any],
) -> pd.DataFrame:
    if not pred_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Missing fold resume artifacts for fold {expected_provenance['fold']}"
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key, exp_val in expected_provenance.items():
        if meta.get(key) != exp_val:
            raise AssertionError(
                f"Stale or mismatched fold_{expected_provenance['fold']} provenance field '{key}'"
            )

    actual_pred_sha = sha256_file(pred_path)
    if meta.get("predictions_sha256") != actual_pred_sha:
        raise AssertionError(
            f"Corrupt fold_{expected_provenance['fold']} predictions SHA mismatch"
        )

    df_fold = pd.read_csv(pred_path)
    fold_id = int(expected_provenance["fold"])
    val_ids = [str(cid) for cid in expected_provenance["val_ids"]]
    validate_predictions_df(
        df_fold,
        expected_ids=set(val_ids),
        expected_fold_by_id={cid: fold_id for cid in val_ids},
        expected_ckpt_sha_by_fold={fold_id: str(expected_provenance["checkpoint_sha256"])},
    )
    return df_fold


def measure_clean_oof_parity(
    clean_rows: list[dict[str, Any]],
    m3_oof_csv_path: Path,
    backend: str,
    expected_n: int,
    tolerance: float | None = None,
) -> dict[str, Any]:
    """Measure and fail-closed validate clean logit parity against recorded M3 Exp B OOF."""
    resolved_tol, rationale = derive_clean_parity_tolerance(backend)
    if tolerance is not None:
        resolved_tol = float(tolerance)

    if not clean_rows:
        return {
            "backend": backend,
            "reference_artifact": str(m3_oof_csv_path),
            "expected_n": expected_n,
            "n_compared": 0,
            "tolerance": resolved_tol,
            "tolerance_rationale": rationale,
            "max_abs_logit_diff": None,
            "mean_abs_logit_diff": None,
            "p95_abs_logit_diff": None,
            "max_abs_p_referable_diff": None,
            "pred_grade_matches": 0,
            "all_pred_grades_match": False,
            "outliers": [],
            "passed": False,
            "failure_reason": "empty_clean_rows",
        }

    if len(clean_rows) != expected_n:
        return {
            "backend": backend,
            "reference_artifact": str(m3_oof_csv_path),
            "expected_n": expected_n,
            "n_compared": len(clean_rows),
            "tolerance": resolved_tol,
            "tolerance_rationale": rationale,
            "max_abs_logit_diff": None,
            "mean_abs_logit_diff": None,
            "p95_abs_logit_diff": None,
            "max_abs_p_referable_diff": None,
            "pred_grade_matches": 0,
            "all_pred_grades_match": False,
            "outliers": [],
            "passed": False,
            "failure_reason": f"expected_{expected_n}_clean_rows_got_{len(clean_rows)}",
        }

    m3_df = pd.read_csv(m3_oof_csv_path).set_index("canonical_id")
    logit_cols = ["logit_0", "logit_1", "logit_2", "logit_3", "logit_4"]

    max_abs_logit_diff = 0.0
    all_abs_logit_diffs: list[float] = []
    max_abs_p_ref_diff = 0.0
    grade_matches = 0
    per_image: list[dict[str, Any]] = []
    outliers: list[dict[str, Any]] = []

    for row in clean_rows:
        cid = str(row["canonical_id"])
        if cid not in m3_df.index:
            raise AssertionError(f"Clean image missing from M3 Exp B OOF CSV: {cid}")
        ref = m3_df.loc[cid]
        if int(ref["fold"]) != int(row["fold"]):
            raise AssertionError(
                f"Fold mismatch for {cid}: M5 evaluated fold {row['fold']}, "
                f"M3 OOF recorded fold {int(ref['fold'])}"
            )
        ref_logits = ref[logit_cols].to_numpy(dtype=np.float64)
        cur_logits = np.array([row[c] for c in logit_cols], dtype=np.float64)
        if not np.isfinite(cur_logits).all():
            raise AssertionError(f"Non-finite clean logits for {cid}")
        diffs = np.abs(cur_logits - ref_logits)
        img_max_diff = float(np.max(diffs))
        img_mean_diff = float(np.mean(diffs))
        p_ref_diff = float(abs(float(row["raw_p_referable"]) - float(ref["raw_p_referable"])))
        pred_match = int(row["raw_pred_dr_grade"]) == int(ref["pred_dr_grade"])
        if pred_match:
            grade_matches += 1

        max_abs_logit_diff = max(max_abs_logit_diff, img_max_diff)
        all_abs_logit_diffs.extend(diffs.tolist())
        max_abs_p_ref_diff = max(max_abs_p_ref_diff, p_ref_diff)
        entry = {
            "canonical_id": cid,
            "fold": int(row["fold"]),
            "max_abs_logit_diff": img_max_diff,
            "mean_abs_logit_diff": img_mean_diff,
            "abs_p_referable_diff": p_ref_diff,
            "pred_grade_match": bool(pred_match),
        }
        per_image.append(entry)
        if img_max_diff > resolved_tol or not pred_match:
            outliers.append(entry)

    all_grade_match = grade_matches == len(clean_rows)
    within_tol = max_abs_logit_diff <= resolved_tol
    passed = bool(all_grade_match and within_tol and len(outliers) == 0)
    failure_reasons: list[str] = []
    if not all_grade_match:
        failure_reasons.append(f"pred_grade_mismatch_count={len(clean_rows) - grade_matches}")
    if not within_tol:
        failure_reasons.append(
            f"max_abs_logit_diff={max_abs_logit_diff:.3e}_exceeds_tolerance={resolved_tol:.3e}"
        )

    top_sorted = sorted(per_image, key=lambda x: x["max_abs_logit_diff"], reverse=True)
    return {
        "backend": backend,
        "reference_artifact": str(m3_oof_csv_path),
        "expected_n": expected_n,
        "n_compared": len(clean_rows),
        "tolerance": resolved_tol,
        "tolerance_rationale": rationale,
        "max_abs_logit_diff": max_abs_logit_diff,
        "mean_abs_logit_diff": float(np.mean(all_abs_logit_diffs)),
        "p95_abs_logit_diff": float(np.percentile(all_abs_logit_diffs, 95)),
        "max_abs_p_referable_diff": max_abs_p_ref_diff,
        "pred_grade_matches": grade_matches,
        "all_pred_grades_match": all_grade_match,
        "outliers": outliers,
        "top_diff_images": top_sorted[:10],
        "passed": passed,
        "failure_reason": ";".join(failure_reasons) if failure_reasons else None,
    }


def _evaluate_probability_block(
    y_true_grade: np.ndarray,
    logits: np.ndarray,
    probs: np.ndarray,
    temperature_applied: np.ndarray | float,
    decision_threshold: float,
    ece_n_bins: int,
    proposed_uncertainty_threshold: float,
) -> dict[str, Any]:
    """Compute classification, calibration, and selective-prediction metrics for one view."""
    y_t = np.asarray(y_true_grade, dtype=int)
    y_ref = (y_t >= 2).astype(int)
    p_ref = referable_probs_from_5class(probs)
    y_pred = np.argmax(probs, axis=1)

    if len(np.unique(y_ref)) >= 2:
        ref_metrics = compute_referable_metrics(y_t, p_ref, threshold=decision_threshold)
    else:
        ref_metrics = {
            "n": int(len(y_t)),
            "auroc": None,
            "auprc": None,
            "sensitivity": None,
            "specificity": None,
            "sensitivity_at_specificity_90": None,
            "undefined_reason": "single_class_referable_slice",
        }

    mc_raw = compute_multiclass_metrics(y_t, y_pred)
    qwk_val = mc_raw.get("quadratic_weighted_kappa")
    if isinstance(qwk_val, float) and not math.isfinite(qwk_val):
        mc_raw["quadratic_weighted_kappa"] = None
        mc_raw["qwk_undefined_reason"] = "single_unique_label_across_true_and_pred"

    t_arr = np.asarray(temperature_applied, dtype=np.float64)
    if t_arr.ndim == 0:
        nll = multiclass_nll(logits, y_t, temperature=float(t_arr))
    else:
        scaled = logits / t_arr[:, np.newaxis]
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        nll = float(-np.mean(log_probs[np.arange(len(y_t)), y_t]))

    top_conf = np.max(probs, axis=1)
    top_acc = (y_pred == y_t).astype(int)
    ece_top = compute_ece_equal_mass(top_conf, top_acc, n_bins=ece_n_bins)
    ece_ref = compute_ece_equal_mass(p_ref, y_ref, n_bins=ece_n_bins)
    rc = compute_risk_coverage_curve(y_t, p_ref, decision_threshold=decision_threshold)
    proposed = evaluate_abstention_at_threshold(
        y_t,
        p_ref,
        uncertainty_threshold=proposed_uncertainty_threshold,
        decision_threshold=decision_threshold,
    )

    return {
        "referable": ref_metrics,
        "multiclass": mc_raw,
        "calibration": {
            "nll_multiclass": nll,
            "brier_multiclass": multiclass_brier(probs, y_t),
            "brier_referable": binary_brier(p_ref, y_ref),
            "ece_top_class": ece_top["ece"],
            "ece_referable": ece_ref["ece"],
            "mean_top_class_confidence": float(np.mean(top_conf)),
            "mean_referable_prob": float(np.mean(p_ref)),
        },
        "selective_prediction": {
            "aurc": rc["aurc"],
            "fixed_coverage_points": {
                k: {
                    "coverage": v["coverage"],
                    "selective_risk": v["selective_risk"],
                    "n_answered": v["n_answered"],
                }
                for k, v in rc["fixed_coverage_points"].items()
            },
            "exploratory_dev_policy_operating_point": proposed,
        },
    }


def compute_condition_metrics(
    df_slice: pd.DataFrame,
    decision_threshold: float = 0.5,
    ece_n_bins: int = 10,
    proposed_uncertainty_threshold: float = 0.2583426937421007,
) -> dict[str, Any]:
    """Compute primary raw, primary nested-T_f calibrated, and secondary pooled-T metrics."""
    y_true = df_slice["true_dr_grade"].to_numpy(dtype=int)
    logits = df_slice[["logit_0", "logit_1", "logit_2", "logit_3", "logit_4"]].to_numpy(
        dtype=np.float64
    )
    raw_probs = df_slice[[f"raw_prob_{i}" for i in range(5)]].to_numpy(dtype=np.float64)
    nested_probs = df_slice[[f"cal_nested_prob_{i}" for i in range(5)]].to_numpy(dtype=np.float64)
    nested_temps = df_slice["nested_temperature"].to_numpy(dtype=np.float64)

    pooled_t = float(df_slice["pooled_temperature_secondary"].iloc[0])
    pooled_probs = softmax_np(logits / pooled_t)

    return {
        "n": int(len(df_slice)),
        "raw_primary": _evaluate_probability_block(
            y_true,
            logits,
            raw_probs,
            temperature_applied=1.0,
            decision_threshold=decision_threshold,
            ece_n_bins=ece_n_bins,
            proposed_uncertainty_threshold=proposed_uncertainty_threshold,
        ),
        "calibrated_nested_primary": _evaluate_probability_block(
            y_true,
            logits,
            nested_probs,
            temperature_applied=nested_temps,
            decision_threshold=decision_threshold,
            ece_n_bins=ece_n_bins,
            proposed_uncertainty_threshold=proposed_uncertainty_threshold,
        ),
        "calibrated_pooled_secondary": {
            "provenance_note": (
                f"Pooled T={pooled_t:.6f} was fit on all 403 clean M3 Exp B OOF logits; "
                "reported strictly as secondary descriptive comparison."
            ),
            **_evaluate_probability_block(
                y_true,
                logits,
                pooled_probs,
                temperature_applied=pooled_t,
                decision_threshold=decision_threshold,
                ece_n_bins=ece_n_bins,
                proposed_uncertainty_threshold=proposed_uncertainty_threshold,
            ),
        },
    }


def _fast_exact_aurc(
    y_true_grade: np.ndarray,
    p_referable: np.ndarray,
    decision_threshold: float = 0.5,
) -> float:
    """Exact O(N log N) AURC matching selective.abstention.compute_risk_coverage_curve."""
    y_ref = (np.asarray(y_true_grade, dtype=int) >= 2).astype(int)
    p = np.clip(np.asarray(p_referable, dtype=np.float64), 0.0, 1.0)
    u = 1.0 - np.abs(2.0 * p - 1.0)
    pred = (p >= decision_threshold).astype(int)
    errors = (pred != y_ref).astype(np.float64)

    order = np.argsort(u, kind="mergesort")
    u_s = u[order]
    err_s = errors[order]
    n = len(u_s)
    cum_err = np.cumsum(err_s)
    # Match np.unique thresholds by taking the last index of each tied uncertainty value
    tie_ends = np.flatnonzero(np.r_[u_s[1:] != u_s[:-1], True])
    counts = tie_ends + 1
    covs = counts.astype(np.float64) / float(n)
    risks = cum_err[tie_ends] / counts.astype(np.float64)

    covs_full = np.concatenate([[0.0], covs])
    risks_full = np.concatenate([[risks[0]], risks])
    return float(np.trapezoid(risks_full, covs_full))


def _summarize_bootstrap_array(
    arr: np.ndarray,
    low_q: float,
    high_q: float,
    undefined_reason_default: str,
) -> dict[str, Any]:
    finite_mask = np.isfinite(arr)
    n_valid = int(np.sum(finite_mask))
    n_undef = int(len(arr) - n_valid)
    if n_valid == 0:
        return {
            "mean": None,
            "std": None,
            "ci_low": None,
            "ci_high": None,
            "n_valid_resamples": 0,
            "n_undefined_resamples": n_undef,
            "undefined_reason": undefined_reason_default,
        }
    valid = arr[finite_mask]
    return {
        "mean": float(np.mean(valid)),
        "std": float(np.std(valid)),
        "ci_low": float(np.percentile(valid, low_q)),
        "ci_high": float(np.percentile(valid, high_q)),
        "n_valid_resamples": n_valid,
        "n_undefined_resamples": n_undef,
        "undefined_reason": undefined_reason_default if n_undef > 0 else None,
    }


_QWK_WEIGHT_MATRIX = (
    (np.arange(5, dtype=np.float64)[:, None] - np.arange(5, dtype=np.float64)[None, :]) ** 2
) / 16.0


def _fast_exact_referable_metrics(
    y_ref: np.ndarray,
    p_ref: np.ndarray,
    decision_threshold: float,
) -> tuple[float, float, float, float, float]:
    """Exact NumPy referable metrics matching metrics.evaluation.compute_referable_metrics."""
    n_pos = int(np.sum(y_ref))
    n_neg = int(len(y_ref) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return (float("nan"),) * 5

    y_pred = p_ref >= decision_threshold
    tp = int(np.sum(y_pred & (y_ref == 1)))
    tn = int(np.sum((~y_pred) & (y_ref == 0)))
    sens = float(tp / n_pos)
    spec = float(tn / n_neg)

    desc = np.argsort(-p_ref, kind="mergesort")
    y_s = y_ref[desc]
    p_s = p_ref[desc]
    tie_ends = np.flatnonzero(np.r_[p_s[1:] != p_s[:-1], True])
    tps = np.cumsum(y_s)[tie_ends].astype(np.float64)
    fps = (tie_ends + 1 - tps).astype(np.float64)

    tps_full = np.r_[0.0, tps]
    fps_full = np.r_[0.0, fps]
    tpr_full = tps_full / float(n_pos)
    fpr_full = fps_full / float(n_neg)
    auroc = float(np.trapezoid(tpr_full, fpr_full))

    recalls = tps / float(n_pos)
    precisions = tps / (tie_ends + 1).astype(np.float64)
    auprc = float(np.sum(np.diff(np.r_[0.0, recalls]) * precisions))

    spec_curve = 1.0 - fpr_full
    valid = spec_curve >= 0.90
    sens90 = float(tpr_full[np.flatnonzero(valid)[-1]]) if np.any(valid) else 0.0
    return auroc, auprc, sens, spec, sens90


def _fast_exact_multiclass_metrics(
    y_t: np.ndarray, y_pred: np.ndarray
) -> tuple[float, float, float]:
    """Exact NumPy multiclass accuracy, macro-F1, QWK matching metrics.evaluation."""
    cm = np.bincount(y_t * 5 + y_pred, minlength=25).reshape(5, 5).astype(np.float64)
    n = float(len(y_t))
    acc = float(np.trace(cm) / n)
    tp = np.diag(cm)
    row_sum = cm.sum(axis=1)
    col_sum = cm.sum(axis=0)
    denom_f1 = row_sum + col_sum
    f1 = np.where(denom_f1 > 0.0, (2.0 * tp) / np.where(denom_f1 > 0.0, denom_f1, 1.0), 0.0)
    macro_f1 = float(np.mean(f1))

    expected = np.outer(row_sum, col_sum) / n
    denom_qwk = float(np.sum(_QWK_WEIGHT_MATRIX * expected))
    if denom_qwk == 0.0:
        qwk = float("nan")
    else:
        qwk = float(1.0 - (np.sum(_QWK_WEIGHT_MATRIX * cm) / denom_qwk))
    return acc, macro_f1, qwk


def _fast_exact_ece(confidences: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> float:
    """Exact NumPy equal-mass ECE matching calibration.temperature.compute_ece_equal_mass."""
    n = float(len(confidences))
    order = np.argsort(confidences, kind="mergesort")
    ece = 0.0
    for idxs in np.array_split(order, n_bins):
        if len(idxs) == 0:
            continue
        mean_o = float(np.mean(outcomes[idxs]))
        mean_c = float(np.mean(confidences[idxs]))
        ece += (len(idxs) / n) * abs(mean_o - mean_c)
    return float(ece)


def _compute_single_view_bootstrap_metrics(
    yt_b: np.ndarray,
    logits_b: np.ndarray,
    probs_b: np.ndarray,
    temp_b: np.ndarray,
    decision_threshold: float,
    ece_n_bins: int,
    proposed_uncertainty_threshold: float,
) -> dict[str, float]:
    y_ref = (yt_b >= 2).astype(int)
    p_ref = np.clip(np.sum(probs_b[:, 2:], axis=1), 0.0, 1.0)
    y_pred = np.argmax(probs_b, axis=1)

    auroc, auprc, sens, spec, sens90 = _fast_exact_referable_metrics(
        y_ref, p_ref, decision_threshold
    )
    acc, macro_f1, qwk = _fast_exact_multiclass_metrics(yt_b, y_pred)

    scaled = logits_b / temp_b[:, np.newaxis]
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    nll = float(-np.mean(log_probs[np.arange(len(yt_b)), yt_b]))

    one_hot = np.zeros_like(probs_b, dtype=np.float64)
    one_hot[np.arange(len(yt_b)), yt_b] = 1.0
    brier_mc = float(np.mean(np.sum((probs_b - one_hot) ** 2, axis=1)))
    brier_ref = float(np.mean((p_ref - y_ref) ** 2))

    top_conf = np.max(probs_b, axis=1)
    top_acc = (y_pred == yt_b).astype(np.float64)
    ece_top = _fast_exact_ece(top_conf, top_acc, n_bins=ece_n_bins)
    ece_ref = _fast_exact_ece(p_ref, y_ref.astype(np.float64), n_bins=ece_n_bins)

    unc = 1.0 - np.abs(2.0 * p_ref - 1.0)
    answered_mask = unc <= proposed_uncertainty_threshold
    n_ans = int(np.sum(answered_mask))
    cov = float(n_ans / len(yt_b)) if len(yt_b) > 0 else 0.0
    if n_ans == 0:
        sel_risk = float("nan")
    else:
        pred_ans = (p_ref[answered_mask] >= decision_threshold).astype(int)
        sel_risk = float(np.mean(pred_ans != y_ref[answered_mask]))

    return {
        "referable_auroc": auroc,
        "referable_auprc": auprc,
        "referable_sensitivity": sens,
        "referable_specificity": spec,
        "referable_sensitivity_at_spec90": sens90,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "qwk": qwk,
        "nll_multiclass": nll,
        "brier_multiclass": brier_mc,
        "brier_referable": brier_ref,
        "ece_top_class": ece_top,
        "ece_referable": ece_ref,
        "exploratory_coverage": cov,
        "exploratory_selective_risk": sel_risk,
        "aurc": _fast_exact_aurc(yt_b, p_ref, decision_threshold=decision_threshold),
    }


def paired_stratified_bootstrap_ci(
    df_all: pd.DataFrame,
    n_resamples: int = 2000,
    seed: int = 2026,
    decision_threshold: float = 0.5,
    ece_n_bins: int = 10,
    proposed_uncertainty_threshold: float = 0.2583426937421007,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired, grade-stratified image-level bootstrap across all 51 evaluated conditions.

    Draws `n_resamples` index sets once stratified by `dr_grade` (0-4) over sorted canonical
    image IDs (`seed=2026`), and applies those exact resampled IDs identically across all
    51 conditions for both `raw` and `nested_calibrated` (`T_f`) metrics plus paired deltas.
    """
    clean_df = (
        df_all[df_all["condition"] == "clean"]
        .sort_values("canonical_id")
        .reset_index(drop=True)
    )
    canonical_ids = clean_df["canonical_id"].tolist()
    y_ref_grade = clean_df["true_dr_grade"].to_numpy(dtype=int)
    n_images = len(canonical_ids)

    rng = np.random.default_rng(seed)
    strata = [np.where(y_ref_grade == g)[0] for g in range(5)]
    resample_indices = [
        np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata if len(s) > 0])
        for _ in range(n_resamples)
    ]

    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)

    metric_names = (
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
    )

    condition_keys = [("clean", 0)] + [
        (fam, sev) for fam in CORRUPTION_FAMILIES for sev in SEVERITY_LEVELS
    ]
    results_by_condition: dict[str, Any] = {}
    paired_clean_deltas: dict[str, Any] = {}
    clean_raw_samples: dict[str, np.ndarray] | None = None
    clean_cal_samples: dict[str, np.ndarray] | None = None

    logit_cols = ["logit_0", "logit_1", "logit_2", "logit_3", "logit_4"]
    raw_prob_cols = [f"raw_prob_{i}" for i in range(5)]
    cal_prob_cols = [f"cal_nested_prob_{i}" for i in range(5)]

    for fam, sev in condition_keys:
        sub = (
            df_all[(df_all["corruption_family"] == fam) & (df_all["severity"] == sev)]
            .set_index("canonical_id")
            .loc[canonical_ids]
        )
        if len(sub) != n_images:
            raise AssertionError(f"Expected {n_images} rows for ({fam}, {sev}), got {len(sub)}")

        y_t = sub["true_dr_grade"].to_numpy(dtype=int)
        logits = sub[logit_cols].to_numpy(dtype=np.float64)
        raw_probs = sub[raw_prob_cols].to_numpy(dtype=np.float64)
        cal_probs = sub[cal_prob_cols].to_numpy(dtype=np.float64)
        nested_temps = sub["nested_temperature"].to_numpy(dtype=np.float64)
        ones_temps = np.ones(n_images, dtype=np.float64)

        raw_lists: dict[str, list[float]] = {m: [] for m in metric_names}
        cal_lists: dict[str, list[float]] = {m: [] for m in metric_names}

        for idx in resample_indices:
            yt_b = y_t[idx]
            logits_b = logits[idx]
            raw_res = _compute_single_view_bootstrap_metrics(
                yt_b,
                logits_b,
                raw_probs[idx],
                ones_temps[idx],
                decision_threshold,
                ece_n_bins,
                proposed_uncertainty_threshold,
            )
            cal_res = _compute_single_view_bootstrap_metrics(
                yt_b,
                logits_b,
                cal_probs[idx],
                nested_temps[idx],
                decision_threshold,
                ece_n_bins,
                proposed_uncertainty_threshold,
            )
            for m in metric_names:
                raw_lists[m].append(raw_res[m])
                cal_lists[m].append(cal_res[m])

        raw_arrays = {m: np.asarray(raw_lists[m], dtype=np.float64) for m in metric_names}
        cal_arrays = {m: np.asarray(cal_lists[m], dtype=np.float64) for m in metric_names}

        key_name = "clean" if fam == "clean" else f"{fam}_s{sev}"
        results_by_condition[key_name] = {
            "raw_primary": {
                m: _summarize_bootstrap_array(
                    raw_arrays[m],
                    low_q,
                    high_q,
                    "undefined_in_bootstrap_resample_eg_zero_coverage_or_single_class",
                )
                for m in metric_names
            },
            "calibrated_nested_primary": {
                m: _summarize_bootstrap_array(
                    cal_arrays[m],
                    low_q,
                    high_q,
                    "undefined_in_bootstrap_resample_eg_zero_coverage_or_single_class",
                )
                for m in metric_names
            },
        }

        if fam == "clean":
            clean_raw_samples = raw_arrays
            clean_cal_samples = cal_arrays
        elif clean_raw_samples is not None and clean_cal_samples is not None:
            paired_clean_deltas[key_name] = {
                "raw_primary": {
                    m: _summarize_bootstrap_array(
                        raw_arrays[m] - clean_raw_samples[m],
                        low_q,
                        high_q,
                        "undefined_delta_due_to_undefined_resample_metric",
                    )
                    for m in metric_names
                },
                "calibrated_nested_primary": {
                    m: _summarize_bootstrap_array(
                        cal_arrays[m] - clean_cal_samples[m],
                        low_q,
                        high_q,
                        "undefined_delta_due_to_undefined_resample_metric",
                    )
                    for m in metric_names
                },
            }

    return {
        "method": "paired_stratified_percentile_bootstrap",
        "resampling_unit": "canonical_id",
        "stratified_by": "dr_grade_0_4",
        "stratification_note": (
            "Each resample draws with replacement from the 5 ICDR grade strata [0..4] matching "
            "the exact cohort class counts; the identical resample index sets are applied to all "
            "51 conditions to preserve paired image-level comparisons and delta intervals."
        ),
        "n_images": n_images,
        "n_resamples": n_resamples,
        "seed": seed,
        "confidence_level": 1.0 - alpha,
        "conditions": results_by_condition,
        "paired_delta_vs_clean": paired_clean_deltas,
    }


def _fail_closed(
    error_path: Path,
    mode: str,
    reasons: list[str],
    failed_images: list[dict[str, str]],
    provenance: dict[str, Any],
    partial_counts: dict[str, Any] | None = None,
) -> None:
    report = {
        "status": "failed",
        "mode": f"{mode}_failed",
        "error_reasons": reasons,
        "failed_or_skipped": failed_images,
        "partial_counts": partial_counts or {},
        "provenance": provenance,
        "registered_in_results_manifest": False,
    }
    _write_json_atomic(error_path, report)
    raise M5EvaluationError("; ".join(reasons), error_report=report)


def run_m5_evaluation(
    repo_root: Path,
    mode: str = "smoke",
    batch_size: int = 4,
    smoke_canonical_id: str | None = None,
    skip_bootstrap: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute fail-closed M5 controlled-corruption evaluation in 'smoke' or 'full' mode.

    Notice: Does NOT call `IDRiDAdapter.load_test_identifiers_only()` or touch test splits.
    """
    if mode not in {"smoke", "full"}:
        raise ValueError(f"mode must be 'smoke' or 'full', got {mode!r}")

    if mode == "full":
        _require_clean_git_for_full(repo_root, resume=resume)

    cfg = M5EvalConfig(batch_size=int(batch_size))
    free_gib = shutil.disk_usage(repo_root).free / (1024**3)
    req_gib = cfg.smoke_required_disk_gib if mode == "smoke" else cfg.full_required_disk_gib
    if (free_gib - req_gib) < cfg.min_free_disk_gib:
        raise RuntimeError(
            f"Insufficient projected free disk space: {free_gib - req_gib:.2f} GiB "
            f"< {cfg.min_free_disk_gib:.2f} GiB"
        )
    if tracemalloc.is_tracing():
        tracemalloc.stop()
    tracemalloc.start()
    try:
        return _run_m5_evaluation_impl(
            repo_root=repo_root,
            mode=mode,
            cfg=cfg,
            smoke_canonical_id=smoke_canonical_id,
            skip_bootstrap=skip_bootstrap,
            resume=resume,
        )
    finally:
        if tracemalloc.is_tracing():
            tracemalloc.stop()


def _run_m5_evaluation_impl(
    repo_root: Path,
    mode: str,
    cfg: M5EvalConfig,
    smoke_canonical_id: str | None,
    skip_bootstrap: bool,
    resume: bool,
) -> dict[str, Any]:
    t_total_start = time.perf_counter()

    # Load strictly authorized development artifacts and configs
    idrid_root = repo_root / "data" / "raw" / "idrid"
    exclusion_path = repo_root / "configs" / "idrid_exclusion_manifest.json"
    spec_path = repo_root / "configs" / "preprocess_spec.json"
    cache_manifest_path = repo_root / "cache" / "idrid_512" / "cache_manifest.json"
    folds_path = repo_root / "configs" / "cv_folds_403_seed2026.json"
    m3_cfg_path = repo_root / "configs" / "m3_exp_b_finetune.json"
    m3_rep_path = repo_root / "results" / "m3_exp_b_report.json"
    m3_oof_path = repo_root / "results" / "m3_exp_b_oof.csv"
    m4_cal_path = repo_root / "results" / "m4_calibration_selective_report.json"
    m4_policy_path = repo_root / "configs" / "m4_frozen_dev_policy.json"

    adapter = IDRiDAdapter(dataset_root=idrid_root, exclusion_manifest_path=exclusion_path)
    train_records = adapter.load_partition("effective_train")
    verify_dev_records_clean(train_records, adapter.manifest)

    folds_manifest = json.loads(folds_path.read_text(encoding="utf-8"))
    verify_cv_folds(
        folds_manifest,
        train_records,
        exclusion_manifest_path=exclusion_path,
        blocked_test_identifiers=None,
    )

    entries_by_id = load_cache_entries(
        cache_manifest_path, allowed_ids={r.canonical_id for r in train_records}
    )
    preprocess_spec = load_preprocess_spec(spec_path)
    m3_report = json.loads(m3_rep_path.read_text(encoding="utf-8"))
    m4_report = json.loads(m4_cal_path.read_text(encoding="utf-8"))
    m4_policy = json.loads(m4_policy_path.read_text(encoding="utf-8"))

    nested_temps = [
        float(t)
        for t in m4_report["exp_b"]["temperature_scaling"]["nested_oof_temperatures_per_fold"]
    ]
    if len(nested_temps) != 5:
        raise AssertionError(f"Expected 5 nested temperatures, got {len(nested_temps)}")
    pooled_temp = float(m4_policy["exp_b"]["temperature"])
    proposed_threshold = float(m4_policy["exp_b"]["proposed_uncertainty_threshold"])

    fold_ckpt_meta_expected = {int(f["fold"]): f for f in m3_report["fold_metrics"]}
    expected_fold_by_id = {
        str(cid): int(f["fold"]) for f in folds_manifest["folds"] for cid in f["val_ids"]
    }
    expected_ckpt_sha_by_fold = {
        int(f["fold"]): str(f["checkpoint_sha256"]) for f in m3_report["fold_metrics"]
    }

    if mode == "smoke":
        target_id = (
            sorted(folds_manifest["folds"][0]["val_ids"])[0]
            if smoke_canonical_id is None
            else smoke_canonical_id
        )
        if target_id not in entries_by_id:
            raise ValueError(f"Requested smoke_canonical_id not in effective_train: {target_id}")
        selected_ids = {target_id}
    else:
        selected_ids = set(entries_by_id.keys())

    spec_hashes = {
        "data_manifest_hash": sha256_file(cache_manifest_path),
        "fold_config_hash": sha256_file(folds_path),
        "exclusion_manifest_hash": sha256_file(exclusion_path),
        "preprocess_spec_sha256": sha256_file(spec_path),
        "m3_config_sha256": sha256_file(m3_cfg_path),
        "m4_calibration_report_sha256": sha256_file(m4_cal_path),
        "m4_policy_sha256": sha256_file(m4_policy_path),
        "corruption_spec_sha256": corruption_spec_sha256(),
    }

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = repo_root / "results" / "m5"
    out_dir.mkdir(parents=True, exist_ok=True)
    error_report_path = out_dir / "m5_error_report.json"

    smoke_rows: list[dict[str, Any]] = []
    failed_images: list[dict[str, str]] = []
    checkpoint_provenance: dict[str, Any] = {}
    fold_runtimes: dict[str, float] = {}
    resumed_folds: list[int] = []
    smoke_tensor_diagnostics: dict[str, Any] | None = None
    mps_peak_check: dict[str, int] | None = None
    completed_fold_paths: list[Path] = []

    for fold_info in folds_manifest["folds"]:
        fold_id = int(fold_info["fold"])
        val_ids = [cid for cid in fold_info["val_ids"] if cid in selected_ids]
        if not val_ids:
            continue

        expected_meta = fold_ckpt_meta_expected[fold_id]
        ckpt_rel = str(expected_meta["checkpoint_path"])
        ckpt_path = repo_root / ckpt_rel
        expected_sha = str(expected_meta["checkpoint_sha256"])

        val_set = set(val_ids)
        if val_set & set(fold_info["train_ids"]):
            raise AssertionError(f"Train/val overlap detected in fold {fold_id}")

        pred_fold_path, meta_fold_path = _fold_artifact_paths(repo_root, fold_id)
        expected_fold_prov = _expected_fold_provenance_token(
            fold_id=fold_id,
            expected_val_ids=val_ids,
            expected_ckpt_sha=expected_sha,
            nested_temperature=nested_temps[fold_id],
            pooled_temperature=pooled_temp,
            cfg=cfg,
            spec_hashes=spec_hashes,
        )

        if mode == "full" and resume and (pred_fold_path.exists() or meta_fold_path.exists()):
            # Strictly validate fold artifacts before reusing; stale artifacts fail closed.
            t_fold_start = time.perf_counter()
            _ = _try_load_verified_fold_artifact(pred_fold_path, meta_fold_path, expected_fold_prov)
            completed_fold_paths.append(pred_fold_path)
            resumed_folds.append(fold_id)
            meta_loaded = json.loads(meta_fold_path.read_text(encoding="utf-8"))
            checkpoint_provenance[f"fold_{fold_id}"] = {
                "checkpoint_path": ckpt_rel,
                "fold": fold_id,
                "best_epoch": meta_loaded.get("best_epoch"),
                "best_val_ce_loss": meta_loaded.get("best_val_ce_loss"),
                "checkpoint_sha256": expected_sha,
                "val_n_evaluated": len(val_ids),
                "resumed_from_verified_artifact": True,
            }
            fold_runtimes[f"fold_{fold_id}"] = round(time.perf_counter() - t_fold_start, 3)
            continue

        t_fold_start = time.perf_counter()
        model, actual_sha, ckpt_meta = load_verified_fold_checkpoint(
            ckpt_path=ckpt_path,
            expected_fold=fold_id,
            expected_sha256=expected_sha,
            device=device,
        )
        checkpoint_provenance[f"fold_{fold_id}"] = {
            "checkpoint_path": ckpt_rel,
            **ckpt_meta,
            "val_n_evaluated": len(val_ids),
            "resumed_from_verified_artifact": False,
        }

        fold_rows: list[dict[str, Any]] = []
        fold_failed = False
        for cid in val_ids:
            try:
                rows, diag = evaluate_single_image_conditions(
                    canonical_id=cid,
                    entry=entries_by_id[cid],
                    repo_root=repo_root,
                    fold_id=fold_id,
                    checkpoint_id=ckpt_path.name,
                    checkpoint_sha256=actual_sha,
                    model=model,
                    preprocess_spec=preprocess_spec,
                    device=device,
                    nested_temperature=nested_temps[fold_id],
                    pooled_temperature=pooled_temp,
                    cfg=cfg,
                    proposed_uncertainty_threshold=proposed_threshold,
                )
                fold_rows.extend(rows)
                if smoke_tensor_diagnostics is None:
                    smoke_tensor_diagnostics = diag
                cur_mps = _current_mps_memory_bytes(device)
                if cur_mps is not None:
                    mps_peak_check = cur_mps
            except Exception as exc:  # noqa: BLE001
                fold_failed = True
                failed_images.append({"canonical_id": cid, "error": f"{type(exc).__name__}: {exc}"})

        fold_runtimes[f"fold_{fold_id}"] = round(time.perf_counter() - t_fold_start, 3)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

        if mode == "smoke":
            smoke_rows.extend(fold_rows)
        elif not fold_failed:
            df_fold = (
                pd.DataFrame(fold_rows)
                .sort_values(["canonical_id", "condition", "corruption_family", "severity"])
                .reset_index(drop=True)
            )
            validate_predictions_df(
                df_fold,
                expected_ids=val_set,
                expected_fold_by_id={cid: fold_id for cid in val_ids},
                expected_ckpt_sha_by_fold={fold_id: actual_sha},
            )
            _write_csv_gz_atomic(pred_fold_path, df_fold)
            fold_meta_payload = {
                **expected_fold_prov,
                "best_epoch": ckpt_meta["best_epoch"],
                "best_val_ce_loss": ckpt_meta["best_val_ce_loss"],
                "device": str(device),
                "predictions_path": str(pred_fold_path.relative_to(repo_root)),
                "predictions_sha256": sha256_file(pred_fold_path),
            }
            _write_json_atomic(meta_fold_path, fold_meta_payload)
            completed_fold_paths.append(pred_fold_path)
            del df_fold, fold_rows

    total_elapsed = round(time.perf_counter() - t_total_start, 3)
    current_heap_bytes, peak_heap_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    ru_maxrss_mib = round(rss_raw / (1024 * 1024), 2)

    base_provenance = {
        "git_sha": current_git_sha(repo_root),
        "git_working_tree_dirty": _is_git_dirty(repo_root),
        "runner_config": asdict(cfg),
        "runner_config_hash": cfg.sha256(),
        **spec_hashes,
        "base_seed": cfg.base_seed,
        "package_versions": package_versions(),
        "model_spec": MODEL_SPEC.to_dict(),
        "protocol_discrepancy": asdict(ProtocolDiscrepancyNote()),
        "fellow_eye_caveat": folds_manifest["fellow_eye_caveat"],
        "synthetic_512px_limitation": SYNTHETIC_512_LIMITATION_NOTE,
        "calibration_and_policy": {
            "primary_calibrated_method": "nested_leave_one_fold_out_temperature_T_f",
            "nested_oof_temperatures_per_fold": nested_temps,
            "secondary_pooled_temperature": pooled_temp,
            "secondary_pooled_provenance": "fit_across_all_403_clean_m3_exp_b_oof_logits",
            "exploratory_uncertainty_threshold": proposed_threshold,
            "exploratory_threshold_status": str(m4_policy["status"]),
        },
        "device": str(device),
        "checkpoints": checkpoint_provenance,
        "test_partition_accessed": False,
        "loaded_test_identifiers_only": False,
    }

    if mode == "smoke":
        reasons: list[str] = []
        if failed_images:
            reasons.append(f"failed_images_count={len(failed_images)}")
        if len(smoke_rows) != 51:
            reasons.append(f"expected_51_smoke_rows_got_{len(smoke_rows)}")

        if smoke_rows and not reasons:
            df_smoke = pd.DataFrame(smoke_rows)
            try:
                validate_predictions_df(
                    df_smoke,
                    expected_ids=selected_ids,
                    expected_fold_by_id={
                        cid: expected_fold_by_id[cid] for cid in selected_ids
                    },
                    expected_ckpt_sha_by_fold=expected_ckpt_sha_by_fold,
                )
            except AssertionError as exc:
                reasons.append(f"smoke_validation_failed:{exc}")

        clean_rows = [r for r in smoke_rows if r["condition"] == "clean"]
        clean_parity = measure_clean_oof_parity(
            clean_rows, m3_oof_path, backend=str(device), expected_n=1
        )
        if not clean_parity["passed"]:
            reasons.append(f"clean_parity_failed:{clean_parity.get('failure_reason')}")

        if reasons:
            _fail_closed(
                error_path=error_report_path,
                mode="smoke",
                reasons=reasons,
                failed_images=failed_images,
                provenance=base_provenance,
                partial_counts={
                    "smoke_rows": len(smoke_rows),
                    "clean_parity": clean_parity,
                },
            )

        per_condition_counts: dict[str, int] = {}
        for r in smoke_rows:
            cond_key = (
                "clean"
                if r["condition"] == "clean"
                else f"{r['corruption_family']}_s{r['severity']}"
            )
            per_condition_counts[cond_key] = per_condition_counts.get(cond_key, 0) + 1

        smoke_report = {
            "mode": "smoke_single_image_only",
            "experiment": "m5_exp_b_5class_weighted_ce_robustness",
            "evaluated_model": (
                "M3 Exp B: EfficientNet-B0 5-class weighted cross-entropy (not CORAL)"
            ),
            "coral_evaluated": False,
            "status": "passed",
            "provenance": base_provenance,
            "smoke_image_id": sorted(selected_ids)[0],
            "image_count_evaluated": 1,
            "total_condition_rows": len(smoke_rows),
            "expected_condition_rows": 51,
            "per_condition_counts": per_condition_counts,
            "tensor_and_logit_contracts": smoke_tensor_diagnostics,
            "clean_m3_oof_parity": clean_parity,
            "bootstrap_status": "not_applicable_single_image_smoke",
            "quality_diagnostics_is_learned": False,
            "joint_quality_uncertainty_status": "deferred_no_frozen_selection_rule",
            "failed_or_skipped": failed_images,
            "runtime_seconds": {
                "total": total_elapsed,
                "per_fold": fold_runtimes,
                "projected_403_images_minutes_linear": round((total_elapsed * 403.0) / 60.0, 2),
            },
            "memory_stats": {
                "python_tracemalloc_current_mib": round(current_heap_bytes / (1024 * 1024), 3),
                "python_tracemalloc_peak_mib": round(peak_heap_bytes / (1024 * 1024), 3),
                "process_ru_maxrss_mib": ru_maxrss_mib,
                "mps": mps_peak_check,
            },
        }
        smoke_path = out_dir / "m5_smoke_report.json"
        _write_json_atomic(smoke_path, smoke_report)
        return smoke_report

    # Full mode: fail closed unless all 5 folds and 403x51=20,553 rows pass validation.
    full_reasons: list[str] = []
    if failed_images:
        full_reasons.append(f"failed_images_count={len(failed_images)}")
    if len(completed_fold_paths) != 5:
        full_reasons.append(f"expected_5_completed_folds_got_{len(completed_fold_paths)}")

    df_all: pd.DataFrame | None = None
    clean_parity: dict[str, Any] | None = None

    if not full_reasons:
        fold_frames: list[pd.DataFrame] = []
        for fold_info in folds_manifest["folds"]:
            fid = int(fold_info["fold"])
            pred_p, meta_p = _fold_artifact_paths(repo_root, fid)
            exp_prov = _expected_fold_provenance_token(
                fold_id=fid,
                expected_val_ids=list(fold_info["val_ids"]),
                expected_ckpt_sha=expected_ckpt_sha_by_fold[fid],
                nested_temperature=nested_temps[fid],
                pooled_temperature=pooled_temp,
                cfg=cfg,
                spec_hashes=spec_hashes,
            )
            fold_frames.append(_try_load_verified_fold_artifact(pred_p, meta_p, exp_prov))

        df_all = (
            pd.concat(fold_frames, ignore_index=True)
            .sort_values(["canonical_id", "condition", "corruption_family", "severity"])
            .reset_index(drop=True)
        )
        del fold_frames

        try:
            validate_predictions_df(
                df_all,
                expected_ids=selected_ids,
                expected_fold_by_id=expected_fold_by_id,
                expected_ckpt_sha_by_fold=expected_ckpt_sha_by_fold,
            )
        except AssertionError as exc:
            full_reasons.append(f"combined_validation_failed:{exc}")

        if not full_reasons:
            clean_sub = df_all[df_all["condition"] == "clean"]
            clean_records = clean_sub.to_dict(orient="records")
            clean_parity = measure_clean_oof_parity(
                clean_records,
                m3_oof_path,
                backend=str(device),
                expected_n=len(selected_ids),
            )
            if not clean_parity["passed"]:
                full_reasons.append(f"clean_parity_failed:{clean_parity.get('failure_reason')}")

    if full_reasons or df_all is None or clean_parity is None:
        _fail_closed(
            error_path=error_report_path,
            mode="full",
            reasons=full_reasons or ["unknown_full_evaluation_failure"],
            failed_images=failed_images,
            provenance=base_provenance,
            partial_counts={
                "completed_folds_count": len(completed_fold_paths),
                "resumed_folds": resumed_folds,
                "clean_parity": clean_parity,
            },
        )

    pred_path = out_dir / "m5_predictions_oof.csv.gz"
    _write_csv_gz_atomic(pred_path, df_all)

    per_condition_counts = {
        (
            "clean"
            if str(cond) == "clean"
            else f"{str(fam)}_s{int(sev)}"
        ): int(cnt)
        for (cond, fam, sev), cnt in df_all.groupby(
            ["condition", "corruption_family", "severity"]
        ).size().items()
    }

    pooled_metrics: dict[str, Any] = {}
    per_fold_metrics: dict[str, Any] = {}
    condition_keys = [("clean", 0)] + [
        (fam, sev) for fam in CORRUPTION_FAMILIES for sev in SEVERITY_LEVELS
    ]
    for fam, sev in condition_keys:
        key_name = "clean" if fam == "clean" else f"{fam}_s{sev}"
        sub = df_all[(df_all["corruption_family"] == fam) & (df_all["severity"] == sev)]
        pooled_metrics[key_name] = compute_condition_metrics(
            sub,
            decision_threshold=cfg.referable_decision_threshold,
            ece_n_bins=cfg.ece_n_bins,
            proposed_uncertainty_threshold=proposed_threshold,
        )
        per_fold_metrics[key_name] = {
            f"fold_{f}": compute_condition_metrics(
                sub[sub["fold"] == f],
                decision_threshold=cfg.referable_decision_threshold,
                ece_n_bins=cfg.ece_n_bins,
                proposed_uncertainty_threshold=proposed_threshold,
            )
            for f in range(5)
        }

    if skip_bootstrap:
        bootstrap_summary: dict[str, Any] = {
            "status": "intentionally_skipped_via_cli_flag",
            "reason": "--skip-bootstrap specified",
            "n_resamples": 0,
        }
    else:
        bootstrap_summary = paired_stratified_bootstrap_ci(
            df_all,
            n_resamples=cfg.bootstrap_resamples,
            seed=cfg.base_seed,
            decision_threshold=cfg.referable_decision_threshold,
            ece_n_bins=cfg.ece_n_bins,
            proposed_uncertainty_threshold=proposed_threshold,
        )

    full_report = {
        "mode": "full_oof_403_x_51",
        "experiment": "m5_exp_b_5class_weighted_ce_robustness",
        "evaluated_model": "M3 Exp B: EfficientNet-B0 5-class weighted cross-entropy (not CORAL)",
        "coral_evaluated": False,
        "status": "passed",
        "provenance": base_provenance,
        "resumed_folds": resumed_folds,
        "image_count_evaluated": int(df_all["canonical_id"].nunique()),
        "total_condition_rows": int(len(df_all)),
        "per_condition_counts": per_condition_counts,
        "clean_m3_oof_parity": clean_parity,
        "quality_diagnostics_is_learned": False,
        "joint_quality_uncertainty_status": "deferred_no_frozen_selection_rule",
        "pooled_metrics_by_condition": pooled_metrics,
        "per_fold_metrics_by_condition": per_fold_metrics,
        "paired_bootstrap_ci": bootstrap_summary,
        "failed_or_skipped": failed_images,
        "runtime_seconds": {"total": total_elapsed, "per_fold": fold_runtimes},
        "memory_stats": {
            "python_tracemalloc_peak_mib": round(peak_heap_bytes / (1024 * 1024), 3),
            "process_ru_maxrss_mib": ru_maxrss_mib,
            "mps": mps_peak_check,
        },
    }
    report_path = out_dir / "m5_robustness_report.json"
    _write_json_atomic(report_path, full_report)

    update_results_manifest(
        manifest_path=repo_root / "results" / "results_manifest.json",
        run_id="m5_controlled_corruptions_exp_b",
        repo_root=repo_root,
        config_hash=cfg.sha256(),
        data_manifest_hash=sha256_file(cache_manifest_path),
        seeds=[cfg.base_seed],
        artifacts=[
            {"path": "results/m5/m5_robustness_report.json", "sha256": sha256_file(report_path)},
            {"path": "results/m5/m5_predictions_oof.csv.gz", "sha256": sha256_file(pred_path)},
        ],
        notes="M5 controlled-corruption OOF robustness evaluation on M3 Exp B checkpoints.",
    )
    return full_report
