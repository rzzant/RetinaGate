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


def _split_spatial_reducemean_2d(model: onnx.ModelProto) -> onnx.ModelProto:
    """Decompose joint 2D spatial ReduceMean([2, 3]) into axis-2 then axis-3 1D reductions.

    Summing 256x256=65,536 float32 elements sequentially in WebAssembly SIMD loses ~4e-3
    precision at early Squeeze-and-Excitation pooling layers (~1e-3 final logit drift).
    Reducing H then W keeps each float32 sum <= 256 terms, preserving <= 2e-5 WASM parity.
    """
    init_map = {
        init.name: onnx.numpy_helper.to_array(init) for init in model.graph.initializer
    }
    ax_h_name = "retinagate_reduce_axis_h"
    ax_w_name = "retinagate_reduce_axis_w"
    new_nodes: list[onnx.NodeProto] = []
    modified = False

    for node in model.graph.node:
        if node.op_type == "ReduceMean" and len(node.input) == 2:
            axes_arr = init_map.get(node.input[1])
            keepdims_attr = next((a for a in node.attribute if a.name == "keepdims"), None)
            keepdims = int(keepdims_attr.i) if keepdims_attr is not None else 1
            if (
                keepdims == 1
                and axes_arr is not None
                and axes_arr.size == 2
                and set(int(v) for v in axes_arr.ravel().tolist()) in ({2, 3}, {-2, -1})
            ):
                mid_name = f"{node.output[0]}_hmid"
                n_h = onnx.helper.make_node(
                    "ReduceMean",
                    [node.input[0], ax_h_name],
                    [mid_name],
                    name=f"{node.name}_h",
                    keepdims=1,
                )
                n_w = onnx.helper.make_node(
                    "ReduceMean",
                    [mid_name, ax_w_name],
                    list(node.output),
                    name=f"{node.name}_w",
                    keepdims=1,
                )
                new_nodes.extend([n_h, n_w])
                modified = True
                continue
        new_nodes.append(node)

    if not modified:
        return model

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    used_inputs = {inp for n in model.graph.node for inp in n.input}
    kept_inits = [i for i in model.graph.initializer if i.name in used_inputs]
    ax_h = onnx.helper.make_tensor(ax_h_name, onnx.TensorProto.INT64, [1], [2])
    ax_w = onnx.helper.make_tensor(ax_w_name, onnx.TensorProto.INT64, [1], [3])
    del model.graph.initializer[:]
    model.graph.initializer.extend([*kept_inits, ax_h, ax_w])
    return model


def export_cam_model_to_onnx(
    cam_model: nn.Module,
    sample_input: torch.Tensor,
    onnx_path: Path,
    opset_version: int = 18,
) -> Path:
    """Export dual-output EfficientNetB0WithCAM ('logits', 'cam_maps') as single ONNX file."""
    cam_model.eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    ext_data = Path(f"{onnx_path}.data")
    if ext_data.exists():
        ext_data.unlink()

    with torch.no_grad():
        torch.onnx.export(
            cam_model,
            (sample_input,),
            str(onnx_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits", "cam_maps"],
            external_data=False,
        )

    loaded = onnx.load(str(onnx_path), load_external_data=ext_data.exists())
    if ext_data.exists():
        ext_data.unlink()
    loaded = _split_spatial_reducemean_2d(loaded)
    onnx.save_model(loaded, str(onnx_path), save_as_external_data=False)

    onnx.checker.check_model(str(onnx_path))
    return onnx_path


def verify_cam_onnx_parity(
    cam_model: nn.Module,
    onnx_path: Path,
    sample_input: torch.Tensor,
    max_abs_tolerance: float = 1e-4,
) -> dict[str, Any]:
    """Compare PyTorch vs ONNX Runtime Python on both logits and [1,5,16,16] CAM maps."""
    cam_model.eval()
    with torch.no_grad():
        pt_logits_t, pt_cam_t = cam_model(sample_input)
        pt_logits = pt_logits_t.detach().cpu().numpy().astype(np.float32)
        pt_cam = pt_cam_t.detach().cpu().numpy().astype(np.float32)
        bias = cam_model.base.classifier[1].bias.detach().cpu().numpy().astype(np.float32)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    input_name = sess.get_inputs()[0].name
    ort_logits_raw, ort_cam_raw = sess.run(
        None, {input_name: sample_input.detach().cpu().numpy().astype(np.float32)}
    )
    ort_logits = np.asarray(ort_logits_raw, dtype=np.float32)
    ort_cam = np.asarray(ort_cam_raw, dtype=np.float32)

    logits_diff = np.abs(pt_logits - ort_logits)
    cam_diff = np.abs(pt_cam - ort_cam)
    cam_identity_diff = np.abs((ort_cam.mean(axis=(2, 3)) + bias[None, :]) - ort_logits)

    all_finite = bool(
        np.all(np.isfinite(pt_logits))
        and np.all(np.isfinite(ort_logits))
        and np.all(np.isfinite(pt_cam))
        and np.all(np.isfinite(ort_cam))
    )
    max_logit_diff = float(np.max(logits_diff))
    max_cam_diff = float(np.max(cam_diff))
    mean_cam_diff = float(np.mean(cam_diff))
    cam_scale = max(float(np.max(np.abs(pt_cam))), 1.0)
    max_rel_cam_diff = float(max_cam_diff / cam_scale)
    max_identity_diff = float(np.max(cam_identity_diff))
    passed = bool(
        all_finite
        and list(pt_logits.shape) == list(ort_logits.shape) == [1, 5]
        and list(pt_cam.shape) == list(ort_cam.shape) == [1, 5, 16, 16]
        and max_logit_diff <= max_abs_tolerance
        and mean_cam_diff <= max_abs_tolerance
        and max_cam_diff <= max(max_abs_tolerance * 20.0, 1e-3)
        and max_identity_diff <= max_abs_tolerance
    )
    return {
        "all_finite": all_finite,
        "logits_shape": list(ort_logits.shape),
        "cam_shape": list(ort_cam.shape),
        "max_abs_logit_diff": max_logit_diff,
        "mean_abs_logit_diff": float(np.mean(logits_diff)),
        "max_abs_cam_diff": max_cam_diff,
        "mean_abs_cam_diff": mean_cam_diff,
        "max_rel_cam_diff": max_rel_cam_diff,
        "max_abs_cam_identity_diff": max_identity_diff,
        "max_abs_tolerance": float(max_abs_tolerance),
        "pytorch_logits": [float(x) for x in pt_logits.ravel()],
        "onnxruntime_python_logits": [float(x) for x in ort_logits.ravel()],
        "passed": passed,
    }
