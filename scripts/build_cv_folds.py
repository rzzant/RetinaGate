#!/usr/bin/env python3
"""M3 Phase B: Generate and verify deterministic 5-fold stratified CV manifests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from retinagate.data import IDRiDAdapter  # noqa: E402
from retinagate.results import sha256_file, update_results_manifest  # noqa: E402
from retinagate.training.splits import (  # noqa: E402
    build_stratified_cv_folds,
    save_cv_folds,
    verify_cv_folds,
)


def main() -> int:
    idrid_root = REPO_ROOT / "data" / "raw" / "idrid"
    exclusion_path = REPO_ROOT / "configs" / "idrid_exclusion_manifest.json"
    adapter = IDRiDAdapter(dataset_root=idrid_root, exclusion_manifest_path=exclusion_path)

    train_records = adapter.load_partition("effective_train")
    manifest = build_stratified_cv_folds(
        train_records,
        n_splits=5,
        seed=2026,
        exclusion_manifest_path=exclusion_path,
    )
    # Verify against test ID/hash metadata only (never read test labels or test pixels)
    test_id_hashes = adapter.load_test_identifiers_only()
    verify_cv_folds(
        manifest,
        train_records,
        exclusion_manifest_path=exclusion_path,
        blocked_test_identifiers=test_id_hashes,
    )

    out_path = REPO_ROOT / "configs" / "cv_folds_403_seed2026.json"
    save_cv_folds(manifest, out_path)

    summary = {
        "seed": manifest["seed"],
        "n_splits": manifest["n_splits"],
        "total_n": manifest["total_n"],
        "patient_level_separation": manifest["patient_level_separation"],
        "overall_dr_counts": manifest["overall_dr_counts"],
        "fold_summary": [
            {
                "fold": f["fold"],
                "train_n": f["train_n"],
                "val_n": f["val_n"],
                "train_dr_counts": f["train_dr_counts"],
                "val_dr_counts": f["val_dr_counts"],
                "val_referable_n": f["val_referable_n"],
            }
            for f in manifest["folds"]
        ],
        "folds_sha256": sha256_file(out_path),
    }
    summary_path = REPO_ROOT / "results" / "m3_cv_folds_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    update_results_manifest(
        manifest_path=REPO_ROOT / "results" / "results_manifest.json",
        run_id="m3_cv_folds",
        repo_root=REPO_ROOT,
        config_hash=sha256_file(out_path),
        data_manifest_hash=sha256_file(exclusion_path),
        seeds=[2026],
        artifacts=[
            {"path": "configs/cv_folds_403_seed2026.json", "sha256": sha256_file(out_path)},
            {"path": "results/m3_cv_folds_summary.json", "sha256": sha256_file(summary_path)},
        ],
        notes="Stratified 5-fold image-level CV manifests on effective_train (N=403).",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
