#!/usr/bin/env python3
"""M2 Phase G: Run a minimal 8-image training pipeline smoke test (not an experiment)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import check_disk  # noqa: E402
from retinagate.results import sha256_file, update_results_manifest  # noqa: E402
from retinagate.training import SmokeTrainConfig, run_training_smoke  # noqa: E402


def main() -> int:
    ok, stats = check_disk.check_disk(REPO_ROOT, required_gib=0.10)
    print(
        f"Disk check: free={stats['free_gib']:.2f} GiB, "
        f"projected={stats['projected_free_gib']:.2f} GiB"
    )
    if not ok:
        print("ABORT: Insufficient disk space.", file=sys.stderr)
        return 1

    idrid_root = REPO_ROOT / "data" / "raw" / "idrid"
    manifest_path = REPO_ROOT / "configs" / "idrid_exclusion_manifest.json"
    spec_path = REPO_ROOT / "configs" / "preprocess_spec.json"
    ckpt_path = REPO_ROOT / "artifacts" / "m2_train_smoke" / "smoke_checkpoint.pt"

    cfg = SmokeTrainConfig()
    report = run_training_smoke(
        dataset_root=idrid_root,
        exclusion_manifest_path=manifest_path,
        preprocess_spec_path=spec_path,
        checkpoint_out=ckpt_path,
        config=cfg,
    )

    out_path = REPO_ROOT / "results" / "m2_training_smoke_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    update_results_manifest(
        manifest_path=REPO_ROOT / "results" / "results_manifest.json",
        run_id="m2_training_smoke",
        repo_root=REPO_ROOT,
        config_hash=sha256_file(spec_path),
        data_manifest_hash=sha256_file(manifest_path),
        seeds=[cfg.seed],
        artifacts=[
            {"path": "results/m2_training_smoke_report.json", "sha256": sha256_file(out_path)}
        ],
        notes="M2 Phase G 8-image 1-epoch training pipeline smoke test (not performance).",
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
