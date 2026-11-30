"""Deterministic 512x512 lossless PNG cache builder for effective training images."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from retinagate.data import DatasetRecord, IDRiDAdapter, verify_dev_records_clean
from retinagate.preprocessing.preprocess import (
    crop_fov_and_pad_square,
    load_preprocess_spec,
)
from retinagate.results import sha256_file


def preprocess_to_resized_rgb_uint8(rgb_uint8: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    """Apply FOV crop + square pad + resize to target_size uint8 RGB (deterministic)."""
    fov_cfg = spec["fov_crop"]
    if fov_cfg.get("enabled", True):
        img = crop_fov_and_pad_square(
            rgb_uint8,
            luminance_threshold=int(fov_cfg["luminance_threshold"]),
            min_fg_fraction=float(fov_cfg["min_fg_fraction"]),
            pad_value=int(fov_cfg.get("pad_value", 0)),
        )
    else:
        img = rgb_uint8
    target_size = int(spec["target_size"])
    return cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_LINEAR)


def build_effective_train_cache(
    dataset_root: Path,
    exclusion_manifest_path: Path,
    preprocess_spec_path: Path,
    cache_dir: Path,
    repo_root: Path,
) -> dict[str, Any]:
    """Build deterministic 512x512 PNG cache strictly for effective_train (403 images)."""
    adapter = IDRiDAdapter(
        dataset_root=dataset_root,
        exclusion_manifest_path=exclusion_manifest_path,
    )
    records: list[DatasetRecord] = adapter.load_partition("effective_train")
    verify_dev_records_clean(records, adapter.manifest)

    # Extra explicit guard: refuse any record not from train split
    for r in records:
        if r.split != "train" or not r.canonical_id.startswith("train/"):
            raise AssertionError(f"Non-train record blocked from cache: {r.canonical_id}")

    spec = load_preprocess_spec(preprocess_spec_path)
    spec_sha256 = sha256_file(preprocess_spec_path)
    target_size = int(spec["target_size"])

    img_out_dir = cache_dir / "train"
    img_out_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    for rec in records:
        actual_sha = sha256_file(rec.image_path)
        if actual_sha != rec.sha256:
            raise AssertionError(f"Source SHA mismatch for {rec.canonical_id}")

        bgr = cv2.imread(str(rec.image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read {rec.image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized_rgb = preprocess_to_resized_rgb_uint8(rgb, spec)

        stem = rec.canonical_id.split("/", 1)[1]
        out_path = img_out_dir / f"{stem}.png"
        cv2.imwrite(str(out_path), cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2BGR))

        try:
            rel_cached = str(out_path.relative_to(repo_root))
        except ValueError:
            rel_cached = str(out_path)

        entries.append(
            {
                "canonical_id": rec.canonical_id,
                "split": rec.split,
                "source_sha256": rec.sha256,
                "cached_path": rel_cached,
                "cached_sha256": sha256_file(out_path),
                "input_dimensions": [target_size, target_size, 3],
                "channel_order": spec["channel_order"],
                "normalize": spec["normalize"],
                "preprocess_spec_id": spec["spec_id"],
                "preprocess_spec_sha256": spec_sha256,
                "dr_grade": rec.dr_grade,
                "referable_dr": rec.referable_dr,
                "dme_risk": rec.dme_risk,
            }
        )

    manifest = {
        "schema_version": 1,
        "partition": "effective_train",
        "count": len(entries),
        "preprocess_spec_id": spec["spec_id"],
        "preprocess_spec_sha256": spec_sha256,
        "exclusion_manifest_sha256": sha256_file(exclusion_manifest_path),
        "entries": entries,
    }
    manifest_path = cache_dir / "cache_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
