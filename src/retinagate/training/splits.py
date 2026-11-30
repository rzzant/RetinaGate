"""Deterministic stratified 5-fold cross-validation split builder and verifier."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

from retinagate.data import DatasetRecord, load_exclusion_manifest
from retinagate.results import sha256_file


def build_stratified_cv_folds(
    records: list[DatasetRecord],
    n_splits: int = 5,
    seed: int = 2026,
    exclusion_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Create deterministic image-level stratified folds on effective_train records."""
    ordered = sorted(records, key=lambda r: r.canonical_id)
    for r in ordered:
        if r.split != "train":
            raise AssertionError(f"Non-train record cannot enter CV folds: {r.canonical_id}")

    ids = [r.canonical_id for r in ordered]
    hashes = [r.sha256 for r in ordered]
    grades = np.array([r.dr_grade for r in ordered], dtype=int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(ids, grades)):
        tr_recs = [ordered[i] for i in tr_idx]
        va_recs = [ordered[i] for i in va_idx]
        folds.append(
            {
                "fold": fold_idx,
                "train_n": len(tr_recs),
                "val_n": len(va_recs),
                "train_ids": [r.canonical_id for r in tr_recs],
                "val_ids": [r.canonical_id for r in va_recs],
                "train_sha256s": [r.sha256 for r in tr_recs],
                "val_sha256s": [r.sha256 for r in va_recs],
                "train_dr_counts": {
                    str(g): int(sum(1 for r in tr_recs if r.dr_grade == g)) for g in range(5)
                },
                "val_dr_counts": {
                    str(g): int(sum(1 for r in va_recs if r.dr_grade == g)) for g in range(5)
                },
                "val_referable_n": int(sum(1 for r in va_recs if r.referable_dr)),
            }
        )

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "dataset": "IDRiD effective_train",
        "seed": seed,
        "n_splits": n_splits,
        "total_n": len(ordered),
        "stratify_on": "dr_grade_0_4",
        "patient_level_separation": False,
        "fellow_eye_caveat": (
            "IDRiD provides no patient IDs or eye laterality labels. These are image-level "
            "folds; fellow-eye correlation cannot be ruled out and CV estimates may be optimistic."
        ),
        "all_ids": ids,
        "all_sha256s": hashes,
        "overall_dr_counts": {str(g): int(sum(1 for x in grades if x == g)) for g in range(5)},
        "folds": folds,
    }
    if exclusion_manifest_path is not None:
        manifest["exclusion_manifest_sha256"] = sha256_file(exclusion_manifest_path)

    verify_cv_folds(manifest, ordered, exclusion_manifest_path=exclusion_manifest_path)
    return manifest


def verify_cv_folds(
    fold_manifest: dict[str, Any],
    effective_train_records: list[DatasetRecord],
    exclusion_manifest_path: Path | None = None,
    blocked_test_identifiers: list[tuple[str, str]] | None = None,
) -> None:
    """Strictly verify fold disjointness, full coverage, and zero leakage."""
    expected_ids = {r.canonical_id for r in effective_train_records}
    expected_hashes = {r.sha256 for r in effective_train_records}
    if len(expected_ids) != len(effective_train_records):
        raise AssertionError("Duplicate canonical_id in effective_train_records")
    if len(expected_hashes) != len(effective_train_records):
        raise AssertionError("Duplicate SHA-256 in effective_train_records")

    excluded_ids: set[str] = set()
    if exclusion_manifest_path is not None:
        ex = load_exclusion_manifest(exclusion_manifest_path)
        excluded_ids = {
            str(e["canonical_id"])
            for e in ex.get("entries", [])
            if str(e.get("decision", "")).startswith("exclude")
        }

    test_ids: set[str] = set()
    test_hashes: set[str] = set()
    if blocked_test_identifiers is not None:
        test_ids = {cid for cid, _ in blocked_test_identifiers}
        test_hashes = {sha for _, sha in blocked_test_identifiers}

    val_id_counts: Counter[str] = Counter()
    val_hash_counts: Counter[str] = Counter()

    for f in fold_manifest["folds"]:
        tr_ids = set(f["train_ids"])
        va_ids = set(f["val_ids"])
        tr_h = set(f["train_sha256s"])
        va_h = set(f["val_sha256s"])

        if len(tr_ids) != len(f["train_ids"]) or len(va_ids) != len(f["val_ids"]):
            raise AssertionError(f"Duplicate IDs within fold {f['fold']}")
        if tr_ids & va_ids:
            raise AssertionError(f"Train/val ID overlap in fold {f['fold']}")
        if tr_h & va_h:
            raise AssertionError(f"Train/val SHA-256 overlap in fold {f['fold']}")
        if (tr_ids | va_ids) != expected_ids:
            raise AssertionError(f"Fold {f['fold']} does not partition effective_train exactly")
        if (tr_h | va_h) != expected_hashes:
            raise AssertionError(f"Fold {f['fold']} SHA-256 mismatch vs effective_train")
        if (tr_ids | va_ids) & excluded_ids:
            raise AssertionError(f"Excluded ID leaked into fold {f['fold']}")
        if (tr_ids | va_ids) & test_ids or (tr_h | va_h) & test_hashes:
            raise AssertionError(f"Test record leaked into fold {f['fold']}")

        val_id_counts.update(f["val_ids"])
        val_hash_counts.update(f["val_sha256s"])

    if set(val_id_counts) != expected_ids or any(c != 1 for c in val_id_counts.values()):
        raise AssertionError("Every image must appear in exactly one validation fold")
    if set(val_hash_counts) != expected_hashes or any(c != 1 for c in val_hash_counts.values()):
        raise AssertionError("Every image SHA-256 must appear in exactly one validation fold")


def save_cv_folds(manifest: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
