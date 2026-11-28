#!/usr/bin/env python3
"""Audit extracted IDRiD Disease Grading files for integrity, duplicates, and EXIF tags."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from retinagate.results import sha256_file, update_results_manifest  # noqa: E402


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df.columns = [c.strip() for c in df.columns]
    df["Image name"] = df["Image name"].astype(str).str.strip()
    return df


def main() -> int:
    base = REPO_ROOT / "data" / "raw" / "idrid" / "B. Disease Grading"
    train_csv = base / "2. Groundtruths" / "a. IDRiD_Disease Grading_Training Labels.csv"
    test_csv = base / "2. Groundtruths" / "b. IDRiD_Disease Grading_Testing Labels.csv"
    train_dir = base / "1. Original Images" / "a. Training Set"
    test_dir = base / "1. Original Images" / "b. Testing Set"

    train_df = load_csv(train_csv).set_index("Image name")
    test_df = load_csv(test_csv).set_index("Image name")

    by_sha: dict[str, list[dict[str, object]]] = defaultdict(list)
    exif_counts: list[int] = []

    for split, img_dir, df in [
        ("train", train_dir, train_df),
        ("test", test_dir, test_df),
    ]:
        for p in sorted(img_dir.glob("*.jpg")):
            row = df.loc[p.stem]
            h = sha256_file(p)
            with Image.open(p) as im:
                exif_counts.append(len(im.getexif()))
            by_sha[h].append(
                {
                    "canonical_id": f"{split}/{p.stem}",
                    "split": split,
                    "filename": p.name,
                    "dr_grade": int(row["Retinopathy grade"]),
                    "dme_risk": int(row["Risk of macular edema"]),
                    "bytes": p.stat().st_size,
                }
            )

    duplicate_groups = [
        {"sha256": h, "items": items}
        for h, items in sorted(by_sha.items())
        if len(items) > 1
    ]
    cross_split_dups = [
        g for g in duplicate_groups if len({it["split"] for it in g["items"]}) > 1
    ]
    within_train_dups = [
        g for g in duplicate_groups if {it["split"] for it in g["items"]} == {"train"}
    ]

    report = {
        "total_images_audited": sum(len(v) for v in by_sha.values()),
        "unique_sha256_count": len(by_sha),
        "duplicate_group_count": len(duplicate_groups),
        "cross_split_duplicate_count": len(cross_split_dups),
        "within_train_duplicate_count": len(within_train_dups),
        "duplicate_groups": duplicate_groups,
        "exif_tag_count_min": min(exif_counts),
        "exif_tag_count_max": max(exif_counts),
    }

    out_path = REPO_ROOT / "results" / "m1_idrid_audit.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    update_results_manifest(
        manifest_path=REPO_ROOT / "results" / "results_manifest.json",
        run_id="m1_idrid_audit",
        repo_root=REPO_ROOT,
        config_hash=sha256_file(out_path),
        data_manifest_hash=sha256_file(out_path),
        seeds=[],
        artifacts=[{"path": "results/m1_idrid_audit.json", "sha256": sha256_file(out_path)}],
        notes="Post-extraction byte-level duplicate and EXIF audit on IDRiD.",
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
