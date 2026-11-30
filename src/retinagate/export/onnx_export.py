"""Reusable ONNX export and PyTorch vs. ONNX Runtime parity verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn


@dataclass(frozen=True)
class ParityReport:
    """Numerical comparison between PyTorch and ONNX Runtime outputs."""

    pytorch_shape: list[int]
    onnx_shape: list[int]
    all_finite: bool
    max_abs_diff: float
    mean_abs_diff: float
    max_rel_diff: float
    pytorch_logits: list[float]
    onnx_logits: list[float]
    max_abs_tolerance: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def export_model_to_onnx(
    model: nn.Module,
    sample_input: torch.Tensor,
    onnx_path: Path,
    opset_version: int = 18,
    input_name: str = "input",
    output_name: str = "logits",
) -> Path:
    """Export an eval-mode PyTorch model to a single self-contained ONNX file."""
    model.eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    # Remove stale external-data file if present
    ext_data = Path(f"{onnx_path}.data")
    if ext_data.exists():
        ext_data.unlink()

    with torch.no_grad():
        torch.onnx.export(
            model,
            (sample_input,),
            str(onnx_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=[input_name],
            output_names=[output_name],
            external_data=False,
        )

    # Ensure no split external weights remain and validate graph
    if ext_data.exists():
        loaded = onnx.load(str(onnx_path), load_external_data=True)
        onnx.save_model(loaded, str(onnx_path), save_as_external_data=False)
        ext_data.unlink()

    onnx.checker.check_model(str(onnx_path))
    return onnx_path


def verify_onnx_parity(
    model: nn.Module,
    onnx_path: Path,
    sample_input: torch.Tensor,
    max_abs_tolerance: float = 1e-4,
) -> ParityReport:
    """Run PyTorch and Python ONNX Runtime on the same tensor and measure numerical parity."""
    model.eval()
    with torch.no_grad():
        pt_out = model(sample_input).detach().cpu().numpy().astype(np.float32)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    input_name = sess.get_inputs()[0].name
    ort_out = sess.run(None, {input_name: sample_input.detach().cpu().numpy().astype(np.float32)})[
        0
    ].astype(np.float32)

    abs_diff = np.abs(pt_out - ort_out)
    max_abs = float(np.max(abs_diff))
    mean_abs = float(np.mean(abs_diff))
    denom = np.maximum(np.abs(pt_out), 1e-8)
    max_rel = float(np.max(abs_diff / denom))
    all_finite = bool(np.all(np.isfinite(pt_out)) and np.all(np.isfinite(ort_out)))
    shape_ok = list(pt_out.shape) == list(ort_out.shape)
    passed = bool(all_finite and shape_ok and max_abs <= max_abs_tolerance)

    return ParityReport(
        pytorch_shape=list(pt_out.shape),
        onnx_shape=list(ort_out.shape),
        all_finite=all_finite,
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        max_rel_diff=max_rel,
        pytorch_logits=[float(x) for x in pt_out.ravel()],
        onnx_logits=[float(x) for x in ort_out.ravel()],
        max_abs_tolerance=max_abs_tolerance,
        passed=passed,
    )
