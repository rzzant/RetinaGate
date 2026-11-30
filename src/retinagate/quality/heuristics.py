"""Transparent non-learned retinal image-quality signal heuristics (NOT clinical gradability)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def compute_quality_diagnostics(
    rgb_uint8: np.ndarray,
    fov_threshold: int = 8,
    erode_px: int = 8,
) -> dict[str, Any]:
    """Compute transparent blur, exposure, glare, and framing diagnostics on 512x512 RGB."""
    if rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB uint8 image, got {rgb_uint8.shape}")

    h, w, _ = rgb_uint8.shape
    max_ch = np.max(rgb_uint8, axis=2)
    fov_mask = (max_ch > fov_threshold).astype(np.uint8)
    fov_area_ratio = float(np.mean(fov_mask))

    # Border touch: fraction of image boundary pixels that are bright (> fov_threshold)
    top_b = fov_mask[0, :]
    bot_b = fov_mask[-1, :]
    left_b = fov_mask[:, 0]
    right_b = fov_mask[:, -1]
    border_pixels = np.concatenate([top_b, bot_b, left_b, right_b])
    framing_border_touch = float(np.mean(border_pixels))

    # Erode FOV mask to avoid artificial high gradients at the dark circular boundary
    if erode_px > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1)
        )
        inner_mask = cv2.erode(fov_mask, kernel) > 0
    else:
        inner_mask = fov_mask > 0

    if not np.any(inner_mask):
        inner_mask = np.ones((h, w), dtype=bool)

    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
    green = rgb_uint8[:, :, 1]

    # Blur metrics on green channel (vessel contrast) inside eroded FOV
    lap = cv2.Laplacian(green, cv2.CV_64F, ksize=3)
    blur_laplacian_var = float(np.var(lap[inner_mask]))

    gx = cv2.Sobel(green, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(green, cv2.CV_64F, 0, 1, ksize=3)
    grad_sq = gx * gx + gy * gy
    blur_tenengrad = float(np.mean(grad_sq[inner_mask]))

    # Exposure & contrast inside eroded FOV
    luma_vals = gray[inner_mask].astype(np.float64)
    mean_luma = float(np.mean(luma_vals))
    std_luma = float(np.std(luma_vals))
    p05_luma = float(np.percentile(luma_vals, 5))
    p95_luma = float(np.percentile(luma_vals, 95))
    underexposed_frac = float(np.mean(luma_vals < 20.0))
    overexposed_frac = float(np.mean(luma_vals > 240.0))

    # Glare / highlight saturation across RGB channels inside eroded FOV
    glare_frac = float(np.mean(max_ch[inner_mask] >= 250))

    return {
        "is_learned_gradability_model": False,
        "blur_laplacian_var": blur_laplacian_var,
        "blur_tenengrad": blur_tenengrad,
        "exposure_mean_luma": mean_luma,
        "exposure_std_luma": std_luma,
        "exposure_p05_luma": p05_luma,
        "exposure_p95_luma": p95_luma,
        "underexposed_fraction": underexposed_frac,
        "overexposed_fraction": overexposed_frac,
        "glare_saturated_fraction": glare_frac,
        "framing_fov_area_ratio": fov_area_ratio,
        "framing_border_touch_fraction": framing_border_touch,
    }
