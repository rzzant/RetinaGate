"""RetinaGate explainability (exact CAM & parameter-randomisation sanity checks)."""

from retinagate.explainability.cam import (
    compute_cam_overlay_rgb,
    run_parameter_randomisation_sanity_check,
)

__all__ = [
    "compute_cam_overlay_rgb",
    "run_parameter_randomisation_sanity_check",
]
