"""Deterministic synthetic corruptions for RetinaGate M5."""

from retinagate.corruptions.synthetic import (
    CORRUPTION_FAMILIES,
    CORRUPTION_METADATA,
    EXPECTED_IMAGE_SHAPE,
    EXPECTED_IMAGE_SIZE,
    FOV_LUMINANCE_THRESHOLD,
    PARAMETERS,
    SEVERITY_LEVELS,
    RGBImage,
    apply_corruption,
    corruption_spec_sha256,
    derive_corruption_seed,
    get_corruption_spec,
)

__all__ = [
    "CORRUPTION_FAMILIES",
    "CORRUPTION_METADATA",
    "EXPECTED_IMAGE_SHAPE",
    "EXPECTED_IMAGE_SIZE",
    "FOV_LUMINANCE_THRESHOLD",
    "PARAMETERS",
    "SEVERITY_LEVELS",
    "RGBImage",
    "apply_corruption",
    "corruption_spec_sha256",
    "derive_corruption_seed",
    "get_corruption_spec",
]
