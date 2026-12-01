"""Exact Class Activation Map (CAM) rendering and parameter-randomisation sanity checks."""

from __future__ import annotations

import copy
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

from retinagate.models import EfficientNetB0WithCAM


def compute_cam_overlay_rgb(
    rgb_uint8: np.ndarray,
    cam_16x16: np.ndarray,
    fov_threshold: int = 8,
    alpha: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Upsample a [16, 16] CAM to 512x512 inside FOV and render an attention overlay.

    Returns (normalized_heatmap_float01, blended_rgb_uint8).
    """
    if rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB uint8 image, got {rgb_uint8.shape}")
    h, w, _ = rgb_uint8.shape

    pos_cam = np.maximum(np.asarray(cam_16x16, dtype=np.float32), 0.0)
    up = cv2.resize(pos_cam, (w, h), interpolation=cv2.INTER_LINEAR)

    fov_mask = np.max(rgb_uint8, axis=2) > fov_threshold
    if not np.any(fov_mask):
        norm_map = np.zeros((h, w), dtype=np.float32)
        return norm_map, rgb_uint8.copy()

    vals = up[fov_mask]
    lo, hi = float(np.min(vals)), float(np.max(vals))
    if hi - lo > 1e-8:
        norm_map = np.clip((up - lo) / (hi - lo), 0.0, 1.0)
    else:
        norm_map = np.zeros((h, w), dtype=np.float32)
    norm_map = np.where(fov_mask, norm_map, 0.0).astype(np.float32)

    u8_map = np.clip(np.round(norm_map * 255.0), 0, 255).astype(np.uint8)
    bgr_heat = cv2.applyColorMap(u8_map, cv2.COLORMAP_INFERNO)
    rgb_heat = cv2.cvtColor(bgr_heat, cv2.COLOR_BGR2RGB).astype(np.float32)

    base = rgb_uint8.astype(np.float32)
    blended = np.where(
        fov_mask[:, :, None],
        (1.0 - alpha) * base + alpha * rgb_heat,
        base,
    )
    return norm_map, np.clip(np.round(blended), 0, 255).astype(np.uint8)


def _compare_cam_pair(
    cam_a: np.ndarray, cam_b: np.ndarray, top_frac: float = 0.20
) -> dict[str, float]:
    a = cam_a.ravel().astype(np.float64)
    b = cam_b.ravel().astype(np.float64)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        pearson = 0.0
        spearman = 0.0
    else:
        pearson = float(np.corrcoef(a, b)[0, 1])
        sp_val = float(spearmanr(a, b).statistic)
        spearman = 0.0 if np.isnan(sp_val) else sp_val

    k = max(1, int(round(top_frac * len(a))))
    top_a = set(np.argsort(a)[-k:].tolist())
    top_b = set(np.argsort(b)[-k:].tolist())
    iou = float(len(top_a & top_b) / len(top_a | top_b))
    return {"pearson_r": pearson, "spearman_rho": spearman, "top20_iou": iou}


def _reinit_module_weights(module: nn.Module, seed: int) -> None:
    torch.manual_seed(seed)
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            if m.weight is not None:
                nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def run_parameter_randomisation_sanity_check(
    base_model: nn.Module,
    input_tensors: list[torch.Tensor],
    seed: int = 2026,
) -> dict[str, Any]:
    """Compare trained CAMs against classifier-head and full-network randomisation."""
    trained_cam_model = EfficientNetB0WithCAM(base_model).eval()

    head_rand_base = copy.deepcopy(base_model).eval()
    _reinit_module_weights(head_rand_base.classifier, seed=seed)
    head_rand_cam = EfficientNetB0WithCAM(head_rand_base).eval()

    full_rand_base = copy.deepcopy(base_model).eval()
    _reinit_module_weights(full_rand_base, seed=seed + 1)
    full_rand_cam = EfficientNetB0WithCAM(full_rand_base).eval()

    head_stats: list[dict[str, float]] = []
    full_stats: list[dict[str, float]] = []

    with torch.no_grad():
        for x in input_tensors:
            tr_logits, tr_cams = trained_cam_model(x)
            pred_c = int(torch.argmax(tr_logits[0]).item())
            ref_map = np.maximum(tr_cams[0, pred_c].cpu().numpy(), 0.0)

            _, h_cams = head_rand_cam(x)
            h_map = np.maximum(h_cams[0, pred_c].cpu().numpy(), 0.0)
            head_stats.append(_compare_cam_pair(ref_map, h_map))

            _, f_cams = full_rand_cam(x)
            f_map = np.maximum(f_cams[0, pred_c].cpu().numpy(), 0.0)
            full_stats.append(_compare_cam_pair(ref_map, f_map))

    def _agg(rows: list[dict[str, float]]) -> dict[str, float]:
        return {
            "n_images": len(rows),
            "mean_abs_pearson_r": float(np.mean([abs(r["pearson_r"]) for r in rows])),
            "max_abs_pearson_r": float(np.max([abs(r["pearson_r"]) for r in rows])),
            "mean_abs_spearman_rho": float(np.mean([abs(r["spearman_rho"]) for r in rows])),
            "mean_top20_iou": float(np.mean([r["top20_iou"] for r in rows])),
        }

    head_agg = _agg(head_stats)
    full_agg = _agg(full_stats)
    # Randomised top-20% overlap & correlation must drop sharply vs trained identity (1.0)
    degraded = (
        head_agg["mean_abs_pearson_r"] < 0.65
        and full_agg["mean_abs_pearson_r"] < 0.65
        and full_agg["mean_top20_iou"] < 0.50
    )
    return {
        "method": "Exact CAM (attention map, not lesion localisation)",
        "sanity_check_passed": bool(degraded),
        "classifier_head_randomised": head_agg,
        "full_network_randomised": full_agg,
        "per_image_head_randomised": head_stats,
        "per_image_full_randomised": full_stats,
    }
