#!/usr/bin/env python3
"""Stage ONNX smoke artifacts and same-origin ORT WASM binaries into web/onnx-smoke/public."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_disk  # noqa: E402


def main() -> int:
    ok, stats = check_disk.check_disk(REPO_ROOT, required_gib=0.06)
    print(
        f"Disk check: free={stats['free_gib']:.2f} GiB, "
        f"projected={stats['projected_free_gib']:.2f} GiB"
    )
    if not ok:
        print("ABORT: Insufficient disk space.", file=sys.stderr)
        return 1

    artifact_dir = REPO_ROOT / "artifacts" / "m2_onnx_smoke"
    public_dir = REPO_ROOT / "web" / "onnx-smoke" / "public"
    ort_public_dir = public_dir / "ort"
    ort_dist_dir = REPO_ROOT / "web" / "onnx-smoke" / "node_modules" / "onnxruntime-web" / "dist"

    public_dir.mkdir(parents=True, exist_ok=True)
    ort_public_dir.mkdir(parents=True, exist_ok=True)

    for fname in (
        "efficientnet_b0_random.onnx",
        "reference_input_f32.bin",
        "reference_io.json",
    ):
        src = artifact_dir / fname
        if not src.exists():
            raise FileNotFoundError(
                f"Missing {src}. Run scripts/export_onnx_smoke.py first."
            )
        shutil.copy2(src, public_dir / fname)

    for ort_file in (
        "ort-wasm-simd-threaded.mjs",
        "ort-wasm-simd-threaded.wasm",
    ):
        src = ort_dist_dir / ort_file
        if not src.exists():
            raise FileNotFoundError(f"Missing ORT WASM asset: {src}")
        shutil.copy2(src, ort_public_dir / ort_file)

    print(f"Staged ONNX smoke assets and ORT WASM runtime into {public_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
