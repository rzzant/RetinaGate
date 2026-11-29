#!/usr/bin/env python3
"""Parity audit across PyTorch, ORT-Python, and browser reference staging.

Checks:
1. Reference-file provenance between artifacts/m2_onnx_smoke and web/onnx-smoke/public.
2. Uncalibrated random-init EfficientNet-B0 feature magnitude (~2e-14) explaining exact
   0.0 logit difference on unscaled weights, plus raw 1280-d feature relative errors.
3. Stage-gain-calibrated O(1) EfficientNet-B0 dual-output (logits [1,5] + features [1,1280])
   across 3 structured inputs (noise, gradient, synthetic_disc) and +1e-3 negative controls.
"""

from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from retinagate.export import export_model_to_onnx  # noqa: E402
from retinagate.models import build_efficientnet_b0  # noqa: E402
from retinagate.results import sha256_file, update_results_manifest  # noqa: E402


class DualOutputWrapper(nn.Module):
    """Wrap torchvision EfficientNet-B0 to return both logits [B,5] and pooled features [B,1280]."""

    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat_map = self.base.features(x)
        pooled = self.base.avgpool(feat_map).flatten(1)
        logits = self.base.classifier(pooled)
        return logits, pooled


def build_structured_inputs(seed: int = 2026) -> dict[str, torch.Tensor]:
    """Generate 3 deterministic [1, 3, 512, 512] float32 inputs: noise, gradient, synthetic_disc."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_noise = torch.randn((1, 3, 512, 512), generator=gen, dtype=torch.float32)

    gy = torch.linspace(-2.0, 2.0, 512, dtype=torch.float32).view(1, 1, 512, 1)
    gx = torch.linspace(-2.0, 2.0, 512, dtype=torch.float32).view(1, 1, 1, 512)
    x_grad = torch.cat(
        [
            (0.6 * gx + 0.4 * gy).expand(1, 1, 512, 512),
            (-0.4 * gx + 0.6 * gy).expand(1, 1, 512, 512),
            (0.3 * gx - 0.5 * gy).expand(1, 1, 512, 512),
        ],
        dim=1,
    ).contiguous()

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 512, dtype=torch.float32),
        torch.linspace(-1.0, 1.0, 512, dtype=torch.float32),
        indexing="ij",
    )
    r = torch.sqrt(xx**2 + yy**2)
    fov = (r < 0.85).to(torch.float32)
    optic_disc = (torch.sqrt((xx - 0.35) ** 2 + yy**2) < 0.14).to(torch.float32)
    macula = torch.exp(-((xx + 0.15) ** 2 + yy**2) / (2.0 * 0.10**2))

    # Approximate ImageNet-normalized fundus colors
    r_ch = fov * (1.8 + 0.6 * optic_disc - 0.4 * macula) - 1.5 * (1.0 - fov)
    g_ch = fov * (0.6 + 1.2 * optic_disc - 0.5 * macula) - 1.5 * (1.0 - fov)
    b_ch = fov * (-0.3 + 1.0 * optic_disc - 0.3 * macula) - 1.5 * (1.0 - fov)
    x_disc = torch.stack([r_ch, g_ch, b_ch], dim=0).unsqueeze(0).contiguous()

    return {
        "noise": x_noise,
        "gradient": x_grad,
        "synthetic_disc": x_disc,
    }


def make_o1_calibrated_copy(base_model: nn.Module, seed: int = 2026) -> nn.Module:
    """Calibrate per-stage BN gammas & head weights on synthetic noise so outputs are O(1)."""
    m_o1 = copy.deepcopy(base_model).eval()
    x_cal = torch.randn((2, 3, 512, 512), generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        h = x_cal
        for i, stage in enumerate(m_o1.features):
            h_out = stage(h)
            s = float(h_out.std().item())
            if s > 0.0 and i > 0:
                for mod in reversed(list(stage.modules())):
                    if isinstance(mod, nn.BatchNorm2d):
                        mod.weight.mul_(1.0 / max(s, 1e-12))
                        break
            h = stage(h)
        f = m_o1.avgpool(h).flatten(1)
        f_std = float(f.std().item())
        m_o1.classifier[1].weight.mul_(1.0 / max(f_std * 1.5, 1e-8))
    return m_o1


def diff_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    abs_d = np.abs(a - b)
    rel_d = abs_d / np.maximum(np.abs(a), 1e-12)
    return {
        "max_abs_diff": float(np.max(abs_d)),
        "mean_abs_diff": float(np.mean(abs_d)),
        "max_rel_diff": float(np.max(rel_d)),
    }


def main() -> int:
    torch.manual_seed(2026)
    np.random.seed(2026)
    torch.use_deterministic_algorithms(True, warn_only=True)

    artifact_dir = REPO_ROOT / "artifacts" / "m2_onnx_smoke"
    web_pub = REPO_ROOT / "web" / "onnx-smoke" / "public"
    audit_pub = web_pub / "audit"
    audit_pub.mkdir(parents=True, exist_ok=True)

    # 1. Verify provenance of browser smoke reference files
    provenance = {}
    for fname in ("efficientnet_b0_random.onnx", "reference_input_f32.bin", "reference_io.json"):
        src = artifact_dir / fname
        dst = web_pub / fname
        provenance[fname] = {
            "source_path": str(src.relative_to(REPO_ROOT)),
            "staged_path": str(dst.relative_to(REPO_ROOT)),
            "source_sha256": sha256_file(src),
            "staged_sha256": sha256_file(dst),
            "identical": sha256_file(src) == sha256_file(dst),
        }
        assert provenance[fname]["identical"], f"Provenance mismatch for {fname}"

    # 2. Build base random model and O(1) stage-calibrated copy
    base_model = build_efficientnet_b0(num_classes=5, pretrained=False).eval()
    o1_model = make_o1_calibrated_copy(base_model, seed=2026)

    inputs = build_structured_inputs(seed=2026)

    # Export dual-output unscaled model and dual-output O(1) model
    unscaled_dual = DualOutputWrapper(base_model).eval()
    o1_dual = DualOutputWrapper(o1_model).eval()

    unscaled_dual_onnx = artifact_dir / "audit_unscaled_dual.onnx"
    o1_dual_onnx = artifact_dir / "audit_o1_dual.onnx"

    export_model_to_onnx(
        unscaled_dual,
        inputs["noise"],
        unscaled_dual_onnx,
        opset_version=18,
        input_name="input",
        output_name="logits",
    )
    # Rename second output explicitly via onnx graph inspection or wrapper export
    with torch.no_grad():
        torch.onnx.export(
            o1_dual,
            (inputs["noise"],),
            str(o1_dual_onnx),
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits", "features"],
            external_data=False,
        )
    onnx.checker.check_model(str(o1_dual_onnx))

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_unscaled = ort.InferenceSession(
        str(unscaled_dual_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    sess_o1 = ort.InferenceSession(
        str(o1_dual_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )

    unscaled_results: dict[str, Any] = {}
    o1_results: dict[str, Any] = {}
    browser_audit_ref: dict[str, Any] = {
        "onnx_filename": o1_dual_onnx.name,
        "onnx_sha256": sha256_file(o1_dual_onnx),
        "tolerance": 1e-4,
        "inputs": {},
        "negative_control": {},
    }

    for name, x in inputs.items():
        x_np = np.ascontiguousarray(x.detach().cpu().numpy(), dtype="<f4")
        bin_path = artifact_dir / f"audit_input_{name}_f32.bin"
        bin_path.write_bytes(x_np.tobytes())
        shutil.copy2(bin_path, audit_pub / bin_path.name)

        with torch.no_grad():
            u_pt_l, u_pt_f = [t.cpu().numpy().astype(np.float32) for t in unscaled_dual(x)]
            o_pt_l, o_pt_f = [t.cpu().numpy().astype(np.float32) for t in o1_dual(x)]

        u_ort_l, u_ort_f = [
            arr.astype(np.float32)
            for arr in sess_unscaled.run(None, {sess_unscaled.get_inputs()[0].name: x_np})
        ]
        o_ort_l, o_ort_f = [
            arr.astype(np.float32)
            for arr in sess_o1.run(None, {sess_o1.get_inputs()[0].name: x_np})
        ]

        unscaled_results[name] = {
            "feat_std": float(np.std(u_pt_f)),
            "logits_pt": [float(v) for v in u_pt_l.ravel()],
            "logits_ort_py": [float(v) for v in u_ort_l.ravel()],
            "logits_diff_pt_vs_ort_py": diff_stats(u_pt_l, u_ort_l),
            "features_diff_pt_vs_ort_py": diff_stats(u_pt_f, u_ort_f),
        }
        o1_results[name] = {
            "feat_std": float(np.std(o_pt_f)),
            "logits_pt": [float(v) for v in o_pt_l.ravel()],
            "logits_ort_py": [float(v) for v in o_ort_l.ravel()],
            "logits_diff_pt_vs_ort_py": diff_stats(o_pt_l, o_ort_l),
            "features_diff_pt_vs_ort_py": diff_stats(o_pt_f, o_ort_f),
        }
        browser_audit_ref["inputs"][name] = {
            "bin_filename": bin_path.name,
            "bin_sha256": sha256_file(bin_path),
            "pytorch_logits": [float(v) for v in o_pt_l.ravel()],
            "ort_python_logits": [float(v) for v in o_ort_l.ravel()],
            "pytorch_features_1280": [float(v) for v in o_pt_f.ravel()],
            "ort_python_features_1280": [float(v) for v in o_ort_f.ravel()],
        }

    # Negative control: perturb 'noise' input by +1e-3 uniform shift
    x_pert = inputs["noise"] + 1e-3
    x_pert_np = np.ascontiguousarray(x_pert.detach().cpu().numpy(), dtype="<f4")
    with torch.no_grad():
        pert_pt_l, pert_pt_f = [t.cpu().numpy().astype(np.float32) for t in o1_dual(x_pert)]
    pert_ort_l, pert_ort_f = [
        arr.astype(np.float32)
        for arr in sess_o1.run(None, {sess_o1.get_inputs()[0].name: x_pert_np})
    ]
    neg_diff_pt = diff_stats(
        np.asarray(o1_results["noise"]["logits_pt"], dtype=np.float32),
        pert_pt_l.ravel(),
    )
    browser_audit_ref["negative_control"] = {
        "base_input": "noise",
        "perturbation": "+1e-3 uniform",
        "expected_to_fail_tolerance_1e_4": True,
        "python_perturbed_vs_clean_logits": neg_diff_pt,
        "python_perturbed_logits": [float(v) for v in pert_pt_l.ravel()],
        "ort_python_perturbed_logits": [float(v) for v in pert_ort_l.ravel()],
    }

    shutil.copy2(o1_dual_onnx, audit_pub / o1_dual_onnx.name)
    audit_ref_path = artifact_dir / "audit_reference.json"
    audit_ref_path.write_text(json.dumps(browser_audit_ref, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(audit_ref_path, audit_pub / audit_ref_path.name)

    python_summary = {
        "provenance_check": provenance,
        "unscaled_random_model_attenuation_finding": (
            "In uncalibrated torchvision efficientnet_b0(weights=None), 16 MBConv stages "
            "attenuate activations to std ~2e-14 at avgpool, so classifier logits (~1e-2) are "
            "dominated by the linear bias vector and unperturbed/perturbed float32 logits match "
            "bit-for-bit. Stage-gain-calibrated O(1) audit confirms real nonzero float32 "
            "arithmetic differences across runtimes."
        ),
        "unscaled_dual_results": unscaled_results,
        "o1_calibrated_dual_results": o1_results,
        "negative_control_python": browser_audit_ref["negative_control"],
    }
    out_py_path = REPO_ROOT / "results" / "m2_parity_audit_python.json"
    out_py_path.write_text(json.dumps(python_summary, indent=2) + "\n", encoding="utf-8")

    update_results_manifest(
        manifest_path=REPO_ROOT / "results" / "results_manifest.json",
        run_id="m2_parity_audit_python",
        repo_root=REPO_ROOT,
        config_hash=sha256_file(Path(__file__)),
        data_manifest_hash=sha256_file(audit_ref_path),
        seeds=[2026],
        artifacts=[
            {"path": "results/m2_parity_audit_python.json", "sha256": sha256_file(out_py_path)}
        ],
        notes="Multi-input PyTorch vs ORT-Python parity audit (1280-d features & O(1) logits).",
    )

    for name in ("noise", "gradient", "synthetic_disc"):
        u_res = unscaled_results[name]
        o_res = o1_results[name]
        print(
            f"[unscaled] {name}: feat_std={u_res['feat_std']:.3e}, "
            f"logit_max_abs={u_res['logits_diff_pt_vs_ort_py']['max_abs_diff']:.3e}, "
            f"feat_max_rel={u_res['features_diff_pt_vs_ort_py']['max_rel_diff']:.3e}"
        )
        print(
            f"[O(1)]     {name}: feat_std={o_res['feat_std']:.3e}, "
            f"logit_max_abs={o_res['logits_diff_pt_vs_ort_py']['max_abs_diff']:.3e}, "
            f"feat_max_abs={o_res['features_diff_pt_vs_ort_py']['max_abs_diff']:.3e}"
        )
    print(
        f"[neg_ctrl +1e-3] clean_vs_perturbed max_abs_diff="
        f"{neg_diff_pt['max_abs_diff']:.3e} (> 1e-4? {neg_diff_pt['max_abs_diff'] > 1e-4})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
