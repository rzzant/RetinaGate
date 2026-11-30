#!/usr/bin/env python3
"""M3 Phase A: Build deterministic 512x512 RGB cache for effective_train (403 images)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import check_disk  # noqa: E402
from retinagate.preprocessing import build_effective_train_cache  # noqa: E402
from retinagate.results import sha256_file, update_results_manifest  # noqa: E402


def main() -> int:
    ok, stats = check_disk.check_disk(REPO_ROOT, required_gib=0.25)
    print(
        f"Disk check: free={stats['free_gib']:.2f} GiB, "
        f"projected={stats['projected_free_gib']:.2f} GiB"
    )
    if not ok:
        print("ABORT: Insufficient disk space.", file=sys.stderr)
        return 1

    idrid_root = REPO_ROOT / "data" / "raw" / "idrid"
    exclusion_path = REPO_ROOT / "configs" / "idrid_exclusion_manifest.json"
    spec_path = REPO_ROOT / "configs" / "preprocess_spec.json"
    cache_dir = REPO_ROOT / "cache" / "idrid_512"

    manifest = build_effective_train_cache(
        dataset_root=idrid_root,
        exclusion_manifest_path=exclusion_path,
        preprocess_spec_path=spec_path,
        cache_dir=cache_dir,
        repo_root=REPO_ROOT,
    )

    grade_counts = Counter(e["dr_grade"] for e in manifest["entries"])
    ref_count = sum(1 for e in manifest["entries"] if e["referable_dr"])
    total_bytes = sum((REPO_ROOT / e["cached_path"]).stat().st_size for e in manifest["entries"])

    summary = {
        "partition": manifest["partition"],
        "count": manifest["count"],
        "dr_counts": {str(g): int(grade_counts.get(g, 0)) for g in range(5)},
        "referable_count": int(ref_count),
        "non_referable_count": int(manifest["count"] - ref_count),
        "preprocess_spec_id": manifest["preprocess_spec_id"],
        "preprocess_spec_sha256": manifest["preprocess_spec_sha256"],
        "cache_manifest_sha256": sha256_file(cache_dir / "cache_manifest.json"),
        "total_cache_bytes": total_bytes,
        "total_cache_mib": round(total_bytes / (1024 * 1024), 3),
    }
    out_summary = REPO_ROOT / "results" / "m3_cache_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    update_results_manifest(
        manifest_path=REPO_ROOT / "results" / "results_manifest.json",
        run_id="m3_dev_cache_512",
        repo_root=REPO_ROOT,
        config_hash=sha256_file(spec_path),
        data_manifest_hash=summary["cache_manifest_sha256"],
        seeds=[],
        artifacts=[{"path": "results/m3_cache_summary.json", "sha256": sha256_file(out_summary)}],
        notes="Deterministic 512x512 RGB PNG cache for effective_train (403 images).",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
