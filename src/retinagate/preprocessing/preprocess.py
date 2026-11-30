"""Deterministic retinal image preprocessing matching preprocess_spec.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

DEFAULT_PREPROCESS_SPEC = (
    Path(__file__).resolve().parents[3] / "configs" / "preprocess_spec.json"
)


def load_preprocess_spec(path: Path = DEFAULT_PREPROCESS_SPEC) -> dict[str, Any]:
    """Load the versioned JSON preprocessing specification."""
    return json.loads(path.read_text(encoding="utf-8"))


def crop_fov_and_pad_square(
    rgb_uint8: np.ndarray,
    luminance_threshold: int = 8,
    min_fg_fraction: float = 0.05,
    pad_value: int = 0,
) -> np.ndarray:
    """Crop outer black margins around the circular fundus FOV and pad to square."""
    if rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB uint8 image, got {rgb_uint8.shape}")

    gray = rgb_uint8.max(axis=2)
    mask = gray > luminance_threshold
    fg_fraction = float(mask.mean())
    if fg_fraction >= min_fg_fraction:
        ys, xs = np.where(mask)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        cropped = rgb_uint8[y0:y1, x0:x1]
    else:
        cropped = rgb_uint8

    h, w, _ = cropped.shape
    side = max(h, w)
    if h == side and w == side:
        return cropped

    canvas = np.full((side, side, 3), pad_value, dtype=np.uint8)
    top = (side - h) // 2
    left = (side - w) // 2
    canvas[top : top + h, left : left + w] = cropped
    return canvas


def normalize_rgb_uint8(rgb_uint8: np.ndarray, spec: dict[str, Any]) -> torch.Tensor:
    """Convert already-resized RGB uint8 HxWx3 image to normalized CHW float32 tensor."""
    arr = rgb_uint8.astype(np.float32)
    if spec.get("scale_to_unit_interval", True):
        arr = arr / 255.0

    mean = np.asarray(spec["normalize"]["mean"], dtype=np.float32)
    std = np.asarray(spec["normalize"]["std"], dtype=np.float32)
    arr = (arr - mean) / std
    chw = np.ascontiguousarray(np.transpose(arr, (2, 0, 1)), dtype=np.float32)
    return torch.from_numpy(chw)


def preprocess_rgb_uint8(
    rgb_uint8: np.ndarray,
    spec: dict[str, Any],
) -> torch.Tensor:
    """Apply FOV square crop, resize, scaling, and ImageNet normalization to NCHW CHW tensor."""
    fov_cfg = spec["fov_crop"]
    if fov_cfg.get("enabled", True):
        img = crop_fov_and_pad_square(
            rgb_uint8,
            luminance_threshold=int(fov_cfg["luminance_threshold"]),
            min_fg_fraction=float(fov_cfg["min_fg_fraction"]),
            pad_value=int(fov_cfg.get("pad_value", 0)),
        )
    else:
        img = rgb_uint8

    target_size = int(spec["target_size"])
    resized = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    return normalize_rgb_uint8(resized, spec)


def load_and_preprocess_image(image_path: Path, spec: dict[str, Any]) -> torch.Tensor:
    """Read an image from disk as RGB uint8 and preprocess it according to spec."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to load image: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return preprocess_rgb_uint8(rgb, spec)
