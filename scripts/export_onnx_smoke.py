#!/usr/bin/env python3
"""M2 Phase C/D: Export randomly initialized EfficientNet-B0 to ONNX and verify parity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import check_disk  # noqa: E402
from retinagate.export import export_model_to_onnx, verify_onnx_parity  # noqa: E402
from retinagate.models import MODEL_SPEC, build_efficientnet_b0  # noqa: E402
from retinagate.results import sha256_file, update_results_manifest  # noqa: E402


def main() -> int:
    ok, stats = check_disk.check_disk(REPO_ROOT, required_gib=0.10)
    print(
        f"Disk check: free={stats['free_gib']:.2f} GiB, "
        f"projected={stats['projected_free_gib']:.2f} GiB"
    )
    if not ok:
        print("ABORT: Insufficient disk space.", file=sys.stderr)
        return 1

    cfg_path = REPO_ROOT / "configs" / "m2_onnx_smoke.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

    model = build_efficientnet_b0(
        num_classes=int(cfg["num_classes"]),
        pretrained=bool(cfg["pretrained"]),
    )
    model.eval()

    gen = torch.Generator(device="cpu").manual_seed(seed)
    input_shape = tuple(int(d) for d in cfg["input_shape"])
    sample_input = torch.randn(input_shape, generator=gen, dtype=torch.float32)

    artifact_dir = REPO_ROOT / "artifacts" / "m2_onnx_smoke"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = artifact_dir / "efficientnet_b0_random.onnx"
    ref_bin_path = artifact_dir / "reference_input_f32.bin"
    ref_meta_path = artifact_dir / "reference_io.json"

    export_model_to_onnx(
        model=model,
        sample_input=sample_input,
        onnx_path=onnx_path,
        opset_version=int(cfg["opset_version"]),
    )

    max_abs_tol = float(cfg["parity_tolerance"]["max_abs_diff"])
    parity = verify_onnx_parity(
        model=model,
        onnx_path=onnx_path,
        sample_input=sample_input,
        max_abs_tolerance=max_abs_tol,
    )

    # Persist exact float32 little-endian input bytes and reference outputs for browser parity test
    sample_np = np.ascontiguousarray(sample_input.detach().cpu().numpy(), dtype="<f4")
    ref_bin_path.write_bytes(sample_np.tobytes())

    onnx_size_bytes = onnx_path.stat().st_size
    onnx_size_mib = onnx_size_bytes / (1024 * 1024)
    onnx_sha256 = sha256_file(onnx_path)
    ref_bin_sha256 = sha256_file(ref_bin_path)

    ref_io = {
        "weights_provenance": cfg["weights_provenance"],
        "disclaimer": (
            "Randomly initialised model used only to verify deployment and numerical parity. "
            "Not trained and does not perform meaningful DR estimation."
        ),
        "seed": seed,
        "input_shape": list(input_shape),
        "input_dtype": "float32",
        "input_bin_sha256": ref_bin_sha256,
        "onnx_filename": onnx_path.name,
        "onnx_sha256": onnx_sha256,
        "onnx_size_bytes": onnx_size_bytes,
        "onnx_size_mib": round(onnx_size_mib, 4),
        "opset_version": int(cfg["opset_version"]),
        "max_abs_tolerance": max_abs_tol,
        "pytorch_logits": parity.pytorch_logits,
        "onnxruntime_python_logits": parity.onnx_logits,
    }
    ref_meta_path.write_text(json.dumps(ref_io, indent=2) + "\n", encoding="utf-8")

    report = {
        "config": cfg,
        "model_spec": MODEL_SPEC.to_dict(),
        "artifact": {
            "onnx_path": str(onnx_path.relative_to(REPO_ROOT)),
            "onnx_size_bytes": onnx_size_bytes,
            "onnx_size_mib": round(onnx_size_mib, 4),
            "onnx_sha256": onnx_sha256,
            "cloudflare_pages_25mib_limit_ok": onnx_size_bytes < 25 * 1024 * 1024,
            "target_12mb_ok": onnx_size_bytes < 12 * 1024 * 1024,
            "reference_input_bin": str(ref_bin_path.relative_to(REPO_ROOT)),
            "reference_input_sha256": ref_bin_sha256,
        },
        "parity": parity.to_dict(),
    }

    report_path = REPO_ROOT / "results" / "m2_onnx_smoke_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    update_results_manifest(
        manifest_path=REPO_ROOT / "results" / "results_manifest.json",
        run_id="m2_onnx_smoke_export",
        repo_root=REPO_ROOT,
        config_hash=sha256_file(cfg_path),
        data_manifest_hash=ref_bin_sha256,
        seeds=[seed],
        artifacts=[
            {"path": "results/m2_onnx_smoke_report.json", "sha256": sha256_file(report_path)},
        ],
        notes=(
            "Randomly initialized EfficientNet-B0 5-class ONNX export and "
            "PyTorch vs ONNX Runtime Python parity check (smoke test only)."
        ),
    )

    print(
        f"Exported {onnx_path.name}: {onnx_size_bytes} bytes ({onnx_size_mib:.2f} MiB), "
        f"sha256={onnx_sha256[:12]}"
    )
    print(
        f"Parity passed={parity.passed}: max_abs_diff={parity.max_abs_diff:.3e}, "
        f"mean_abs_diff={parity.mean_abs_diff:.3e}, max_rel_diff={parity.max_rel_diff:.3e}"
    )
    return 0 if parity.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
