#!/usr/bin/env python3
"""Inspect candidate duplicate IDRiD pairs at original resolution and build exclusion manifest."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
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


def summarize_exif(path: Path) -> dict[str, str]:
    with Image.open(path) as im:
        out: dict[str, str] = {}
        for k, v in im.getexif().items():
            if int(k) == 59932 and isinstance(v, (bytes, bytearray)):
                out[str(k)] = f"<bytes:{len(v)}>"
            else:
                out[str(k)] = str(v)
        return out


def full_res_compare(path_a: Path, path_b: Path) -> dict[str, object]:
    """Compare two original-resolution 4288x2848 images pixel-by-pixel and via EXIF."""
    img_a = cv2.imread(str(path_a), cv2.IMREAD_COLOR)
    img_b = cv2.imread(str(path_b), cv2.IMREAD_COLOR)
    assert img_a is not None and img_b is not None
    diff = np.abs(img_a.astype(np.int16) - img_b.astype(np.int16))
    mae = float(diff.mean())
    rmse = float(np.sqrt(np.mean(diff.astype(np.float32) ** 2)))
    max_diff = int(diff.max())

    h, w, _ = img_a.shape
    ga = img_a[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8), 1].astype(np.float64)
    gb = img_b[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8), 1].astype(np.float64)
    ga -= ga.mean()
    gb -= gb.mean()
    ncc = float(np.sum(ga * gb) / (np.linalg.norm(ga) * np.linalg.norm(gb) + 1e-12))

    ga_s = cv2.resize(img_a[:, :, 1], (1072, 712), interpolation=cv2.INTER_AREA).astype(np.float32)
    gb_s = cv2.resize(img_b[:, :, 1], (1072, 712), interpolation=cv2.INTER_AREA).astype(np.float32)
    hpa = ga_s - cv2.GaussianBlur(ga_s, (0, 0), sigmaX=14.0)
    hpb = gb_s - cv2.GaussianBlur(gb_s, (0, 0), sigmaX=14.0)
    hpa_c = hpa[142:570, 214:858].ravel()
    hpb_c = hpb[142:570, 214:858].ravel()
    hpa_c -= hpa_c.mean()
    hpb_c -= hpb_c.mean()
    hp_ncc = float(np.dot(hpa_c, hpb_c) / (np.linalg.norm(hpa_c) * np.linalg.norm(hpb_c) + 1e-12))

    return {
        "shape_a": list(img_a.shape),
        "shape_b": list(img_b.shape),
        "bytes_a": path_a.stat().st_size,
        "bytes_b": path_b.stat().st_size,
        "sha256_a": sha256_file(path_a),
        "sha256_b": sha256_file(path_b),
        "pixel_mae_uint8": round(mae, 4),
        "pixel_rmse_uint8": round(rmse, 4),
        "pixel_max_abs_diff": max_diff,
        "central_fov_green_ncc": round(ncc, 5),
        "central_fov_vessel_hp_ncc": round(hp_ncc, 5),
        "exif_a": summarize_exif(path_a),
        "exif_b": summarize_exif(path_b),
    }


def save_side_by_side(
    path_a: Path, label_a: str, path_b: Path, label_b: str, out_path: Path
) -> None:
    """Create side-by-side + amplified absolute difference visualization."""
    img_a = cv2.imread(str(path_a), cv2.IMREAD_COLOR)
    img_b = cv2.imread(str(path_b), cv2.IMREAD_COLOR)
    assert img_a is not None and img_b is not None
    target_w, target_h = 720, 478
    ra = cv2.resize(img_a, (target_w, target_h), interpolation=cv2.INTER_AREA)
    rb = cv2.resize(img_b, (target_w, target_h), interpolation=cv2.INTER_AREA)
    diff = np.clip(np.abs(ra.astype(np.int16) - rb.astype(np.int16)) * 5, 0, 255).astype(np.uint8)

    ch, cw = 478, 720
    y0, x0 = (img_a.shape[0] - ch) // 2, (img_a.shape[1] - cw) // 2
    ca = img_a[y0 : y0 + ch, x0 : x0 + cw]
    cb = img_b[y0 : y0 + ch, x0 : x0 + cw]
    cdiff = np.clip(np.abs(ca.astype(np.int16) - cb.astype(np.int16)) * 5, 0, 255).astype(np.uint8)

    canvas = np.vstack([np.hstack([ra, rb, diff]), np.hstack([ca, cb, cdiff])])
    font = cv2.FONT_HERSHEY_SIMPLEX
    white = (255, 255, 255)
    cv2.putText(canvas, label_a, (16, 32), font, 0.75, white, 2)
    cv2.putText(canvas, label_b, (target_w + 16, 32), font, 0.75, white, 2)
    cv2.putText(canvas, "5x |A - B| (overview)", (2 * target_w + 16, 32), font, 0.75, white, 2)
    cv2.putText(canvas, "1:1 center crop A", (16, target_h + 32), font, 0.75, white, 2)
    cv2.putText(canvas, "1:1 center crop B", (target_w + 16, target_h + 32), font, 0.75, white, 2)
    cv2.putText(
        canvas, "5x |A - B| (1:1 crop)", (2 * target_w + 16, target_h + 32), font, 0.75, white, 2
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def main() -> int:
    base = REPO_ROOT / "data" / "raw" / "idrid" / "B. Disease Grading"
    train_csv = base / "2. Groundtruths" / "a. IDRiD_Disease Grading_Training Labels.csv"
    test_csv = base / "2. Groundtruths" / "b. IDRiD_Disease Grading_Testing Labels.csv"
    train_dir = base / "1. Original Images" / "a. Training Set"
    test_dir = base / "1. Original Images" / "b. Testing Set"

    train_df = load_csv(train_csv)
    test_df = load_csv(test_csv)
    train_map = train_df.set_index("Image name").to_dict(orient="index")
    test_map = test_df.set_index("Image name").to_dict(orient="index")

    cmp_013_397 = full_res_compare(train_dir / "IDRiD_013.jpg", train_dir / "IDRiD_397.jpg")
    cmp_118_064 = full_res_compare(train_dir / "IDRiD_118.jpg", test_dir / "IDRiD_064.jpg")

    fig_dir = REPO_ROOT / "results" / "figures"
    save_side_by_side(
        train_dir / "IDRiD_013.jpg",
        "train/IDRiD_013 (DR=3, DME=0)",
        train_dir / "IDRiD_397.jpg",
        "train/IDRiD_397 (DR=2, DME=0)",
        fig_dir / "m1_idrid_013_vs_397.png",
    )
    save_side_by_side(
        train_dir / "IDRiD_118.jpg",
        "train/IDRiD_118 (DR=0, DME=0)",
        test_dir / "IDRiD_064.jpg",
        "test/IDRiD_064 (DR=3, DME=0)",
        fig_dir / "m1_idrid_118_vs_064.png",
    )

    test_hashes = {p.stem: sha256_file(p) for p in sorted(test_dir.glob("*.jpg"))}
    test_dup_hashes = {h: c for h, c in Counter(test_hashes.values()).items() if c > 1}

    def entry(
        split: str, name: str, decision: str, reason: str, evidence: dict[str, object]
    ) -> dict[str, object]:
        folder = "a. Training Set" if split == "train" else "b. Testing Set"
        rel_path = f"B. Disease Grading/1. Original Images/{folder}/{name}.jpg"
        p = base / "1. Original Images" / folder / f"{name}.jpg"
        row = train_map[name] if split == "train" else test_map[name]
        return {
            "canonical_id": f"{split}/{name}",
            "split": split,
            "relative_path": rel_path,
            "sha256": sha256_file(p),
            "original_dr_grade": int(row["Retinopathy grade"]),
            "original_dme_risk": int(row["Risk of macular edema"]),
            "decision": decision,
            "reason": reason,
            "evidence": evidence,
        }

    records = [
        entry(
            "train",
            "IDRiD_118",
            "exclude_from_training",
            "Exact SHA-256 byte-identical match to test/IDRiD_064 with conflicting DR (0 vs 3).",
            {"matched_id": "test/IDRiD_064", "match_type": "exact_sha256"},
        ),
        entry(
            "test",
            "IDRiD_064",
            "exclude_from_primary_test_keep_in_official_sensitivity",
            "Excluded from primary test evaluation (N=102) due to byte-identical cross-split "
            "conflict with train/IDRiD_118 (DR 3 vs 0); preserved in secondary official N=103 "
            "sensitivity set.",
            {"matched_id": "train/IDRiD_118", "match_type": "exact_sha256"},
        ),
        entry(
            "train",
            "IDRiD_021",
            "exclude_from_training",
            "Exact SHA-256 byte-identical match to train/IDRiD_391 with conflicting DR (1 vs 2).",
            {"matched_id": "train/IDRiD_391", "match_type": "exact_sha256"},
        ),
        entry(
            "train",
            "IDRiD_391",
            "exclude_from_training",
            "Exact SHA-256 byte-identical match to train/IDRiD_021 with conflicting DR (2 vs 1).",
            {"matched_id": "train/IDRiD_021", "match_type": "exact_sha256"},
        ),
        entry(
            "train",
            "IDRiD_028",
            "exclude_from_training",
            "Exact SHA-256 byte-identical match to train/IDRiD_327 with conflicting DR (4 vs 3).",
            {"matched_id": "train/IDRiD_327", "match_type": "exact_sha256"},
        ),
        entry(
            "train",
            "IDRiD_327",
            "exclude_from_training",
            "Exact SHA-256 byte-identical match to train/IDRiD_028 with conflicting DR (3 vs 4).",
            {"matched_id": "train/IDRiD_028", "match_type": "exact_sha256"},
        ),
        entry(
            "train",
            "IDRiD_013",
            "exclude_from_training",
            "Original-resolution near-duplicate of train/IDRiD_397 with conflicting DR (3 vs 2).",
            {
                "matched_id": "train/IDRiD_397",
                "match_type": "near_duplicate_visual_and_correlation",
                "vessel_hp_ncc": cmp_013_397["central_fov_vessel_hp_ncc"],
                "green_ncc": cmp_013_397["central_fov_green_ncc"],
                "pixel_mae_uint8": cmp_013_397["pixel_mae_uint8"],
            },
        ),
        entry(
            "train",
            "IDRiD_397",
            "exclude_from_training",
            "Original-resolution near-duplicate of train/IDRiD_013 with conflicting DR (2 vs 3).",
            {
                "matched_id": "train/IDRiD_013",
                "match_type": "near_duplicate_visual_and_correlation",
                "vessel_hp_ncc": cmp_013_397["central_fov_vessel_hp_ncc"],
                "green_ncc": cmp_013_397["central_fov_green_ncc"],
                "pixel_mae_uint8": cmp_013_397["pixel_mae_uint8"],
            },
        ),
        entry(
            "train",
            "IDRiD_045",
            "keep_primary_copy",
            "Kept canonical copy for matching-DR-grade duplicate pair (045/333, DR=2).",
            {
                "matched_id": "train/IDRiD_333",
                "match_type": "exact_sha256",
                "note": "DME differs 0 vs 1",
            },
        ),
        entry(
            "train",
            "IDRiD_333",
            "exclude_redundant_duplicate",
            "Redundant byte-identical copy of kept train/IDRiD_045 (matching DR=2).",
            {"matched_id": "train/IDRiD_045", "match_type": "exact_sha256"},
        ),
        entry(
            "train",
            "IDRiD_073",
            "keep_primary_copy",
            "Kept canonical copy for matching-DR-grade duplicate pair (073/375, DR=2).",
            {"matched_id": "train/IDRiD_375", "match_type": "exact_sha256"},
        ),
        entry(
            "train",
            "IDRiD_375",
            "exclude_redundant_duplicate",
            "Redundant byte-identical copy of kept train/IDRiD_073 (matching DR=2).",
            {"matched_id": "train/IDRiD_073", "match_type": "exact_sha256"},
        ),
        entry(
            "train",
            "IDRiD_079",
            "keep_primary_copy",
            "Kept canonical copy for matching-DR-grade duplicate pair (079/279, DR=1).",
            {"matched_id": "train/IDRiD_279", "match_type": "exact_sha256"},
        ),
        entry(
            "train",
            "IDRiD_279",
            "exclude_redundant_duplicate",
            "Redundant byte-identical copy of kept train/IDRiD_079 (matching DR=1).",
            {"matched_id": "train/IDRiD_079", "match_type": "exact_sha256"},
        ),
    ]

    excluded_train_names = {
        str(r["canonical_id"]).split("/", 1)[1]
        for r in records
        if r["split"] == "train" and str(r["decision"]).startswith("exclude")
    }
    eff_train_df = train_df[~train_df["Image name"].isin(excluded_train_names)].copy()
    eff_test_no_064_df = test_df[test_df["Image name"] != "IDRiD_064"].copy()

    def grade_counts(df: pd.DataFrame) -> dict[str, int]:
        vc = df["Retinopathy grade"].value_counts()
        return {str(g): int(vc.get(g, 0)) for g in range(5)}

    def referable_counts(df: pd.DataFrame) -> dict[str, int]:
        ref = (df["Retinopathy grade"] >= 2).value_counts()
        return {
            "non_referable_0_1": int(ref.get(False, 0)),
            "referable_2_4": int(ref.get(True, 0)),
        }

    manifest = {
        "schema_version": 1,
        "dataset": "IDRiD Disease Grading (DOI: 10.21227/H25W98)",
        "original_counts": {
            "train_n": len(train_df),
            "train_dr_counts": grade_counts(train_df),
            "train_referable_counts": referable_counts(train_df),
            "test_n": len(test_df),
            "test_dr_counts": grade_counts(test_df),
            "test_referable_counts": referable_counts(test_df),
            "within_test_exact_duplicate_count": len(test_dup_hashes),
        },
        "effective_counts": {
            "train_n": len(eff_train_df),
            "excluded_train_n": len(excluded_train_names),
            "train_dr_counts": grade_counts(eff_train_df),
            "train_referable_counts": referable_counts(eff_train_df),
            "primary_test_n": len(eff_test_no_064_df),
            "primary_test_dr_counts": grade_counts(eff_test_no_064_df),
            "primary_test_referable_counts": referable_counts(eff_test_no_064_df),
            "secondary_official_test_n": len(test_df),
            "secondary_official_test_dr_counts": grade_counts(test_df),
            "secondary_official_test_referable_counts": referable_counts(test_df),
        },
        "full_res_inspections": {
            "train_IDRiD_013_vs_train_IDRiD_397": cmp_013_397,
            "train_IDRiD_118_vs_test_IDRiD_064": cmp_118_064,
        },
        "entries": records,
    }

    manifest_path = REPO_ROOT / "configs" / "idrid_exclusion_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    summary_path = REPO_ROOT / "results" / "m1_exclusion_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "original_counts": manifest["original_counts"],
                "effective_counts": manifest["effective_counts"],
                "full_res_inspections": manifest["full_res_inspections"],
                "manifest_sha256": sha256_file(manifest_path),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    update_results_manifest(
        manifest_path=REPO_ROOT / "results" / "results_manifest.json",
        run_id="m1_duplicate_inspection",
        repo_root=REPO_ROOT,
        config_hash=sha256_file(manifest_path),
        data_manifest_hash=sha256_file(summary_path),
        seeds=[],
        artifacts=[
            {"path": "configs/idrid_exclusion_manifest.json", "sha256": sha256_file(manifest_path)},
            {"path": "results/m1_exclusion_summary.json", "sha256": sha256_file(summary_path)},
            {
                "path": "results/figures/m1_idrid_013_vs_397.png",
                "sha256": sha256_file(fig_dir / "m1_idrid_013_vs_397.png"),
            },
            {
                "path": "results/figures/m1_idrid_118_vs_064.png",
                "sha256": sha256_file(fig_dir / "m1_idrid_118_vs_064.png"),
            },
        ],
        notes="Original-resolution duplicate inspection and machine-readable exclusion manifest.",
    )
    print(json.dumps(manifest["effective_counts"], indent=2))
    print(json.dumps(manifest["full_res_inspections"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
