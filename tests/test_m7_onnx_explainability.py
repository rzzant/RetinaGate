"""Unit and artifact verification tests for M7 FP32 ONNX export and exact CAM sanity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from retinagate.explainability import (
    compute_cam_overlay_rgb,
    run_parameter_randomisation_sanity_check,
)
from retinagate.export import export_cam_model_to_onnx, verify_cam_onnx_parity
from retinagate.models import EfficientNetB0WithCAM, build_efficientnet_b0
from retinagate.results import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cam_identity_and_onnx_parity_synthetic(tmp_path: Path) -> None:
    torch.manual_seed(11)
    base = build_efficientnet_b0(num_classes=5, pretrained=False).eval()
    cam_m = EfficientNetB0WithCAM(base).eval()
    x = torch.randn((1, 3, 512, 512), dtype=torch.float32)

    onnx_path = export_cam_model_to_onnx(cam_m, x, tmp_path / "cam_test.onnx")
    parity = verify_cam_onnx_parity(cam_m, onnx_path, x, max_abs_tolerance=1e-4)
    assert parity["passed"] is True
    assert parity["logits_shape"] == [1, 5]
    assert parity["cam_shape"] == [1, 5, 16, 16]
    assert parity["max_abs_cam_identity_diff"] < 1e-5


def test_cam_overlay_preserves_black_margin_and_randomisation_degrades() -> None:
    rgb = np.zeros((512, 512, 3), dtype=np.uint8)
    rgb[100:412, 100:412] = 120
    cam_16 = np.arange(256, dtype=np.float32).reshape(16, 16)

    norm_map, overlay = compute_cam_overlay_rgb(rgb, cam_16)
    assert norm_map.shape == (512, 512)
    assert overlay.shape == (512, 512, 3)
    assert overlay.dtype == np.uint8
    assert np.all(overlay[:50, :50] == 0)

    base = build_efficientnet_b0(num_classes=5, pretrained=False).eval()
    xs = [torch.randn((1, 3, 512, 512), dtype=torch.float32) for _ in range(2)]
    res = run_parameter_randomisation_sanity_check(base, xs, seed=99)
    assert "classifier_head_randomised" in res
    assert "full_network_randomised" in res
    assert res["full_network_randomised"]["mean_abs_pearson_r"] < 0.99


def test_m7_final_onnx_and_explainability_reports_valid() -> None:
    onnx_rep_path = REPO_ROOT / "results" / "m7_onnx_report.json"
    exp_rep_path = REPO_ROOT / "results" / "m7_explainability_report.json"
    if not onnx_rep_path.exists() or not exp_rep_path.exists():
        pytest.skip("M7 ONNX/explainability reports not generated yet.")

    onnx_rep = json.loads(onnx_rep_path.read_text(encoding="utf-8"))
    exp_rep = json.loads(exp_rep_path.read_text(encoding="utf-8"))

    assert onnx_rep["artifact"]["fits_25mib_limit"] is True
    assert onnx_rep["negative_control"]["exceeds_browser_tolerance"] is True
    assert onnx_rep["test_partition_accessed"] is False

    for probe in onnx_rep["python_parity_probes"].values():
        assert probe["passed"] is True

    assert exp_rep["parameter_randomisation_sanity_check"]["sanity_check_passed"] is True
    assert len(exp_rep["development_gallery"]) == 8
    assert exp_rep["test_partition_accessed"] is False
    for rec in exp_rep["development_gallery"]:
        assert rec["canonical_id"].startswith("train/")

    e2e_rep_path = REPO_ROOT / "results" / "m7_browser_e2e_report.json"
    if not e2e_rep_path.exists():
        pytest.skip("M7 browser E2E report not generated yet.")
    e2e_rep = json.loads(e2e_rep_path.read_text(encoding="utf-8"))
    assert e2e_rep["e2e_passed"] is True
    assert e2e_rep["privacy_and_security"]["external_requests"] == 0
    assert e2e_rep["privacy_and_security"]["non_get_requests"] == 0
    assert e2e_rep["privacy_and_security"]["storage_persistence"] == {
        "localStorageLength": 0,
        "sessionStorageLength": 0,
        "indexedDbCount": 0,
    }
    assert e2e_rep["offline_reload"]["passed"] is True
    assert e2e_rep["browser_python_parity_audit"]["allProbesPassed"] is True
    for probe in e2e_rep["browser_python_parity_audit"]["probes"].values():
        assert probe["strictLogit1e4Passed"] is True
    neg_ctrl = e2e_rep["browser_python_parity_audit"]["negativeControl"]
    assert neg_ctrl["negativeControlFailedParity"] is True

    m8_pre_path = REPO_ROOT / "results" / "m8_preflight_report.json"
    if not m8_pre_path.exists():
        pytest.skip("M8 preflight report not generated yet.")
    m8_pre = json.loads(m8_pre_path.read_text(encoding="utf-8"))
    assert m8_pre["test_partition_accessed"] is False
    assert m8_pre["approval_status"] == "LOCKED_AWAITING_USER_EXPLICIT_APPROVAL"
    assert m8_pre["required_unlock_phrase"] == "APPROVE M8 TEST UNLOCK"
    assert all(m8_pre["gate_verification"].values())

    onnx_file = REPO_ROOT / onnx_rep["artifact"]["onnx_path"]
    missing_assets: list[str] = []
    if not onnx_file.exists():
        missing_assets.append(onnx_rep["artifact"]["onnx_path"])
    for rec in exp_rep["development_gallery"]:
        for key in ("orig_image_path", "cam_image_path"):
            rel_path = rec[key]
            if not (REPO_ROOT / rel_path).exists():
                missing_assets.append(rel_path)
    if missing_assets:
        pytest.skip(
            "Local M7 ONNX/gallery assets not present: " + ", ".join(missing_assets)
        )

    assert onnx_file.exists()
    assert onnx_rep["artifact"]["onnx_sha256"] == sha256_file(onnx_file)
    for rec in exp_rep["development_gallery"]:
        assert (REPO_ROOT / rec["orig_image_path"]).exists()
        assert (REPO_ROOT / rec["cam_image_path"]).exists()
