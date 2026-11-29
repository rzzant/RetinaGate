"""M2 tests: EfficientNet-B0 factory, ONNX export/parity, preprocessing, and browser report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch

from retinagate.data import DatasetRecord
from retinagate.export import export_model_to_onnx, verify_onnx_parity
from retinagate.models import DR_CLASS_ORDER, MODEL_SPEC, build_efficientnet_b0
from retinagate.preprocessing import load_preprocess_spec, preprocess_rgb_uint8
from retinagate.training import RetinalTrainingDataset

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_build_efficientnet_b0_random_outputs_shape_and_finite() -> None:
    assert DR_CLASS_ORDER == (0, 1, 2, 3, 4)
    assert MODEL_SPEC.num_classes == 5
    assert MODEL_SPEC.input_shape == (1, 3, 512, 512)

    torch.manual_seed(2026)
    model = build_efficientnet_b0(num_classes=5, pretrained=False)
    model.eval()
    x = torch.randn(1, 3, 512, 512, dtype=torch.float32)
    with torch.no_grad():
        y = model(x)
    assert list(y.shape) == [1, 5]
    assert torch.all(torch.isfinite(y))


def test_onnx_export_checker_ort_and_parity_512(tmp_path: Path) -> None:
    torch.manual_seed(123)
    model = build_efficientnet_b0(num_classes=5, pretrained=False)
    model.eval()
    x = torch.randn(1, 3, 512, 512, dtype=torch.float32)

    onnx_path = tmp_path / "efnb0_smoke.onnx"
    export_model_to_onnx(model, x, onnx_path, opset_version=18)
    onnx.checker.check_model(str(onnx_path))

    parity = verify_onnx_parity(model, onnx_path, x, max_abs_tolerance=1e-4)
    assert parity.pytorch_shape == [1, 5]
    assert parity.onnx_shape == [1, 5]
    assert parity.all_finite is True
    assert parity.passed is True
    assert parity.max_abs_diff <= 1e-4


def test_preprocess_rgb_uint8_deterministic_512() -> None:
    spec = load_preprocess_spec(REPO_ROOT / "configs" / "preprocess_spec.json")
    img = np.zeros((100, 140, 3), dtype=np.uint8)
    img[15:85, 30:110, :] = 180
    t1 = preprocess_rgb_uint8(img, spec)
    t2 = preprocess_rgb_uint8(img, spec)
    assert list(t1.shape) == [3, 512, 512]
    assert t1.dtype == torch.float32
    assert torch.all(torch.isfinite(t1))
    assert torch.equal(t1, t2)


def test_training_dataset_refuses_test_records(tmp_path: Path) -> None:
    spec = load_preprocess_spec(REPO_ROOT / "configs" / "preprocess_spec.json")
    rec = DatasetRecord(
        canonical_id="test/IDRiD_001",
        split="test",
        image_path=tmp_path / "missing.jpg",
        sha256="abc",
        dr_grade=0,
        referable_dr=False,
    )
    with pytest.raises(ValueError, match="Refusing non-train"):
        RetinalTrainingDataset([rec], spec)


def test_browser_smoke_report_and_privacy() -> None:
    report_path = REPO_ROOT / "results" / "m2_browser_smoke_report.json"
    assert report_path.exists()
    rep = json.loads(report_path.read_text(encoding="utf-8"))

    assert rep["runtime_versions"]["onnxruntime_web"] == "1.31.1"
    assert rep["runtime_versions"]["onnxruntime_web_published_utc"] == "2026-10-26T20:01:38.254Z"
    assert rep["network_audit"]["same_origin_only"] is True
    assert rep["network_audit"]["external_requests"] == []
    assert rep["network_audit"]["non_get_requests"] == []
    assert rep["network_audit"]["failed_requests"] == []
    assert rep["network_audit"]["http_errors"] == []
    assert rep["console_errors"] == []
    assert rep["page_errors"] == []
    assert rep["disclaimer_present"] is True

    smoke = rep["smoke_result"]
    assert smoke["ok"] is True
    assert smoke["modelLoaded"] is True
    assert smoke["runtimeProvider"] == "wasm"
    assert smoke["inputShape"] == [1, 3, 512, 512]
    assert smoke["outputShape"] == [1, 5]
    assert smoke["inferenceSuccessful"] is True
    assert smoke["allFinite"] is True
    assert smoke["parityPassed"] is True
    assert smoke["maxAbsDiffVsPyTorch"] <= 1e-4
    assert smoke["maxAbsDiffVsOrtPython"] <= 1e-4


def test_parity_audit_multi_input_features_and_negative_control() -> None:
    audit_path = REPO_ROOT / "results" / "m2_parity_audit.json"
    assert audit_path.exists()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    prov = audit["python_audit"]["provenance_check"]
    for item in prov.values():
        assert item["identical"] is True

    assert audit["browser_audit_network"]["same_origin_only"] is True
    assert audit["browser_audit_console_errors"] == []
    assert audit["browser_audit_page_errors"] == []

    ba = audit["browser_audit"]
    assert ba["ok"] is True
    assert ba["allInputsPassed"] is True
    for name in ("noise", "gradient", "synthetic_disc"):
        inp = ba["inputs"][name]
        assert inp["passed"] is True
        assert inp["logitsShape"] == [1, 5]
        assert inp["featuresShape"] == [1, 1280]
        assert inp["logitsVsPyTorch"]["maxAbsDiff"] <= 1e-4
        assert inp["featuresVsPyTorch"]["maxAbsDiff"] <= 1e-4
        # Confirm nonzero float32 rounding differences on O(1) features/logits
        assert inp["featuresVsPyTorch"]["maxAbsDiff"] > 0.0

    neg = ba["negativeControl"]
    assert neg["negativeControlFailedParity"] is True
    assert neg["perturbedVsCleanPyTorch"]["maxAbsDiff"] > 1e-4


@pytest.mark.skipif(
    not (REPO_ROOT / "artifacts" / "m2_onnx_smoke" / "efficientnet_b0_random.onnx").exists(),
    reason="Local M2 ONNX smoke artifact not present",
)
def test_m2_smoke_onnx_artifact_valid_and_under_25mib() -> None:
    onnx_path = REPO_ROOT / "artifacts" / "m2_onnx_smoke" / "efficientnet_b0_random.onnx"
    onnx.checker.check_model(str(onnx_path))
    assert onnx_path.stat().st_size < 25 * 1024 * 1024
