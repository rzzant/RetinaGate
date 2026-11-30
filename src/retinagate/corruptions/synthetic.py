"""Deterministic M5 synthetic corruptions at the 512x512 RGB uint8 preprocessing stage."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Final

import cv2
import numpy as np
import numpy.typing as npt

RGBImage = npt.NDArray[np.uint8]

EXPECTED_IMAGE_SIZE: Final[int] = 512
EXPECTED_IMAGE_SHAPE: Final[tuple[int, int, int]] = (
    EXPECTED_IMAGE_SIZE,
    EXPECTED_IMAGE_SIZE,
    3,
)
FOV_LUMINANCE_THRESHOLD: Final[int] = 8

CORRUPTION_FAMILIES: Final[tuple[str, ...]] = (
    "gaussian_blur",
    "motion_blur",
    "defocus",
    "under_exposure",
    "over_exposure",
    "low_contrast",
    "synthetic_glare",
    "additive_noise",
    "jpeg_compression",
    "partial_occlusion",
)

SEVERITY_LEVELS: Final[tuple[int, ...]] = (1, 2, 3, 4, 5)

# Fixed pre-registered corruption parameters anchored to the 512 px standardized stage.
PARAMETERS: Final[dict[str, tuple[float, ...]]] = {
    "gaussian_blur": (0.5, 1.0, 1.5, 2.0, 2.5),
    "motion_blur": (3, 7, 11, 15, 19),
    "defocus": (1, 2, 3, 4, 5),
    "under_exposure": (0.85, 0.70, 0.55, 0.40, 0.25),
    "over_exposure": (1.15, 1.30, 1.50, 1.75, 2.00),
    "low_contrast": (0.85, 0.70, 0.55, 0.40, 0.25),
    "synthetic_glare": (0.25, 0.45, 0.65, 0.85, 1.05),
    "additive_noise": (5, 10, 15, 20, 25),
    "jpeg_compression": (70, 50, 35, 20, 10),
    "partial_occlusion": (0.05, 0.10, 0.15, 0.20, 0.25),
}

CORRUPTION_METADATA: Final[dict[str, dict[str, str]]] = {
    "gaussian_blur": {
        "parameter_name": "sigma_px",
        "width_relative_note": "sigma / 512 of image width",
        "description": "Isotropic Gaussian blur applied after RGB conversion.",
    },
    "motion_blur": {
        "parameter_name": "kernel_length_px",
        "width_relative_note": "kernel_length / 512 of image width",
        "description": "Directional linear motion blur kernel at seeded orientation.",
    },
    "defocus": {
        "parameter_name": "disk_radius_px",
        "width_relative_note": "disk_radius / 512 of image width",
        "description": "Circular pillbox out-of-focus blur kernel.",
    },
    "under_exposure": {
        "parameter_name": "gain_factor",
        "width_relative_note": "scale-invariant luminance multiplier",
        "description": "Multiplicative darkening simulating under-exposed capture.",
    },
    "over_exposure": {
        "parameter_name": "gain_factor",
        "width_relative_note": "scale-invariant luminance multiplier",
        "description": "Multiplicative brightening with highlight clipping at 255.",
    },
    "low_contrast": {
        "parameter_name": "contrast_factor",
        "width_relative_note": "scale-invariant foreground contrast contraction",
        "description": "Linear contrast contraction toward foreground channel mean inside FOV.",
    },
    "synthetic_glare": {
        "parameter_name": "glare_strength",
        "width_relative_note": "Gaussian halo radius = 0.14 * 512 inside FOV",
        "description": (
            "Additive achromatic Gaussian veil glare centered deterministically inside FOV."
        ),
    },
    "additive_noise": {
        "parameter_name": "noise_sigma_uint8",
        "width_relative_note": "pixel-wise zero-mean Gaussian sensor noise",
        "description": "Independent zero-mean Gaussian noise across RGB channels.",
    },
    "jpeg_compression": {
        "parameter_name": "jpeg_quality",
        "width_relative_note": "standard 8x8 DCT quantization quality",
        "description": "In-memory JPEG encode/decode round-trip preserving RGB order.",
    },
    "partial_occlusion": {
        "parameter_name": "occlusion_height_fraction",
        "width_relative_note": "fraction of active foreground FOV vertical span",
        "description": (
            "Horizontal zeroed occlusion band placed deterministically inside active FOV."
        ),
    },
}


def get_corruption_spec() -> dict[str, Any]:
    """Return a JSON-serializable, hashable specification of M5 corruptions."""
    return {
        "schema_version": 1,
        "expected_image_shape": list(EXPECTED_IMAGE_SHAPE),
        "families": list(CORRUPTION_FAMILIES),
        "severity_levels": list(SEVERITY_LEVELS),
        "parameters": {k: list(v) for k, v in PARAMETERS.items()},
        "metadata": CORRUPTION_METADATA,
    }


def corruption_spec_sha256() -> str:
    """Compute canonical SHA-256 digest of the M5 corruption specification."""
    payload = json.dumps(get_corruption_spec(), sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def _validate_family(family: str) -> None:
    if not isinstance(family, str) or family not in CORRUPTION_FAMILIES:
        raise ValueError(f"Unknown corruption family: {family!r}")


def _validate_severity(severity: int) -> None:
    if (
        isinstance(severity, bool)
        or not isinstance(severity, (int, np.integer))
        or int(severity) not in SEVERITY_LEVELS
    ):
        raise ValueError(f"severity must be an integer in {SEVERITY_LEVELS}, got {severity!r}")


def _validate_family_and_severity(family: str, severity: int) -> None:
    _validate_family(family)
    _validate_severity(severity)


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
    seed_int = int(seed)
    if seed_int < 0:
        raise ValueError(f"seed must be non-negative, got {seed_int}")
    return seed_int


def _validate_image(image: RGBImage) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.dtype != np.uint8:
        raise TypeError(f"image must have dtype uint8, got {image.dtype}")
    if image.shape != EXPECTED_IMAGE_SHAPE:
        raise ValueError(
            f"image must have shape {EXPECTED_IMAGE_SHAPE} in RGB order, got {image.shape}"
        )


def derive_corruption_seed(
    image_id: str,
    family: str,
    base_seed: int = 2026,
) -> int:
    """Derive a cross-process deterministic non-negative paired seed for (image_id, family).

    Severity is intentionally excluded so severity sweeps share the same spatial
    realization for a given image and corruption family.
    """
    if not isinstance(image_id, str) or not image_id.strip():
        raise ValueError("image_id must be a non-empty string")
    _validate_family(family)
    base_int = _validate_seed(base_seed)
    token = f"retinagate-m5|{base_int}|{image_id}|{family}".encode("utf-8")
    digest = hashlib.sha256(token).digest()
    return int.from_bytes(digest[:8], "big")


def _foreground_mask(image: RGBImage) -> np.ndarray:
    """Compute foreground FOV mask matching preprocessing.crop_fov_and_pad_square semantics.

    Uses `image.max(axis=2) > FOV_LUMINANCE_THRESHOLD` (threshold 8 from preprocess_spec.json)
    without falling back to all-True when the mask is empty.
    """
    return image.max(axis=2) > FOV_LUMINANCE_THRESHOLD


def _disk_kernel(radius: int) -> np.ndarray:
    size = 2 * radius + 1
    kernel = np.zeros((size, size), dtype=np.float32)
    cv2.circle(kernel, (radius, radius), radius, 1.0, -1)
    total = float(kernel.sum())
    if total <= 0.0:
        raise ValueError("Invalid defocus kernel")
    return kernel / total


def _motion_kernel(length: int, angle_rad: float) -> np.ndarray:
    scale = 4
    hi_size = length * scale
    hi_kernel = np.zeros((hi_size, hi_size), dtype=np.float32)
    center = (hi_size - 1) / 2.0
    half_len = ((length - 1) * scale) / 2.0
    dx = half_len * float(np.cos(angle_rad))
    dy = half_len * float(np.sin(angle_rad))
    pt1 = (int(round(center - dx)), int(round(center - dy)))
    pt2 = (int(round(center + dx)), int(round(center + dy)))
    cv2.line(hi_kernel, pt1, pt2, 1.0, thickness=scale // 2, lineType=cv2.LINE_AA)
    kernel = cv2.resize(hi_kernel, (length, length), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    total = float(kernel.sum())
    if total <= 0.0:
        kernel[length // 2, :] = 1.0
        total = float(kernel.sum())
    return kernel / total


def apply_corruption(
    image: RGBImage,
    family: str,
    severity: int,
    seed: int = 0,
) -> RGBImage:
    """Apply one deterministic synthetic corruption to a 512x512 RGB uint8 image.

    Applied after RGB conversion and before ImageNet normalization.
    The source array is never mutated; a fresh C-contiguous uint8 (512, 512, 3) RGB array
    is returned.
    """
    _validate_image(image)
    _validate_family_and_severity(family, severity)
    seed_int = _validate_seed(seed)

    level = int(severity) - 1
    parameter = PARAMETERS[family][level]
    height, width = image.shape[:2]
    src = np.ascontiguousarray(image)
    rng = np.random.default_rng(seed_int)

    if family == "gaussian_blur":
        sigma = float(parameter)
        result = cv2.GaussianBlur(src, (0, 0), sigmaX=sigma, sigmaY=sigma)

    elif family == "motion_blur":
        length = int(parameter)
        angle_rad = float(rng.uniform(0.0, np.pi))
        kernel = _motion_kernel(length, angle_rad)
        result = cv2.filter2D(src, -1, kernel)

    elif family == "defocus":
        radius = int(parameter)
        kernel = _disk_kernel(radius)
        result = cv2.filter2D(src, -1, kernel)

    elif family == "under_exposure":
        result = src.astype(np.float32) * float(parameter)

    elif family == "over_exposure":
        result = src.astype(np.float32) * float(parameter)

    elif family == "low_contrast":
        factor = float(parameter)
        fg_mask = _foreground_mask(src)
        if not np.any(fg_mask):
            return np.ascontiguousarray(src.copy())
        img_f = src.astype(np.float32)
        fg_mean = img_f[fg_mask].mean(axis=0, keepdims=True)
        result = img_f.copy()
        result[fg_mask] = (img_f[fg_mask] - fg_mean) * factor + fg_mean

    elif family == "synthetic_glare":
        strength = float(parameter)
        fg_mask = _foreground_mask(src)
        if not np.any(fg_mask):
            return np.ascontiguousarray(src.copy())
        ys_fg, xs_fg = np.where(fg_mask)
        y_min, y_max = int(ys_fg.min()), int(ys_fg.max())
        x_min, x_max = int(xs_fg.min()), int(xs_fg.max())
        cy_mid = 0.5 * (y_min + y_max)
        cx_mid = 0.5 * (x_min + x_max)
        span_y = max(1.0, 0.25 * (y_max - y_min))
        span_x = max(1.0, 0.25 * (x_max - x_min))
        cy = float(np.clip(cy_mid + rng.uniform(-span_y, span_y), y_min, y_max))
        cx = float(np.clip(cx_mid + rng.uniform(-span_x, span_x), x_min, x_max))

        yy, xx = np.mgrid[0:height, 0:width]
        radius = max(1.0, min(height, width) * 0.14)
        distance_sq = (xx - cx) ** 2 + (yy - cy) ** 2
        glow = np.exp(-distance_sq / (2.0 * radius**2)).astype(np.float32)
        if not np.all(fg_mask):
            glow = glow * fg_mask.astype(np.float32)
        result = src.astype(np.float32) + 255.0 * strength * glow[..., np.newaxis]

    elif family == "additive_noise":
        sigma = float(parameter)
        fg_mask = _foreground_mask(src)
        if not np.any(fg_mask):
            return np.ascontiguousarray(src.copy())
        noise = rng.normal(0.0, sigma, size=src.shape).astype(np.float32)
        if not np.all(fg_mask):
            noise = noise * fg_mask[..., np.newaxis].astype(np.float32)
        result = src.astype(np.float32) + noise

    elif family == "jpeg_compression":
        quality = int(parameter)
        bgr = cv2.cvtColor(src, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError("JPEG decoding failed")
        result = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)

    elif family == "partial_occlusion":
        fraction = float(parameter)
        fg_mask = _foreground_mask(src)
        if not np.any(fg_mask):
            return np.ascontiguousarray(src.copy())
        ys_fg = np.where(fg_mask)[0]
        y_min, y_max = int(ys_fg.min()), int(ys_fg.max())
        active_h = max(1, y_max - y_min + 1)
        band_height = min(active_h, max(1, int(round(active_h * fraction))))
        anchor_u = float(rng.random())
        max_offset = max(0, active_h - band_height)
        start = y_min + int(round(anchor_u * max_offset))
        band_mask = np.zeros_like(fg_mask)
        band_mask[start : start + band_height, :] = True
        result = src.copy()
        result[band_mask & fg_mask] = 0

    else:
        raise AssertionError(f"Unhandled corruption family: {family}")

    if result.dtype != np.uint8:
        out = np.rint(np.clip(result, 0.0, 255.0)).astype(np.uint8)
    else:
        out = result.copy() if out_needs_copy(result, image) else result
    return np.ascontiguousarray(out)


def out_needs_copy(result: np.ndarray, source: np.ndarray) -> bool:
    """Return True if result shares memory with source."""
    return result is source or np.shares_memory(result, source)
