"""IDRiD dataset loader enforcing the M1 exclusion manifest and zero cross-split leakage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import pandas as pd

from retinagate.data.adapter import DatasetRecord
from retinagate.results import sha256_file

PartitionRole = Literal[
    "effective_train",
    "cv_dev",
    "calibration",
    "primary_test",
    "official_test_sensitivity",
]

DEV_ROLES: frozenset[str] = frozenset({"effective_train", "cv_dev", "calibration"})
TEST_VIEW_ROLES: frozenset[str] = frozenset({"primary_test", "official_test_sensitivity"})

DEFAULT_EXCLUSION_MANIFEST = (
    Path(__file__).resolve().parents[3] / "configs" / "idrid_exclusion_manifest.json"
)


def _load_clean_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df.columns = [c.strip() for c in df.columns]
    df["Image name"] = df["Image name"].astype(str).str.strip()
    return df


def load_exclusion_manifest(manifest_path: Path = DEFAULT_EXCLUSION_MANIFEST) -> dict:
    """Load the machine-readable IDRiD exclusion manifest."""
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _excluded_ids_for_role(manifest: dict, role: PartitionRole) -> set[str]:
    entries = manifest.get("entries", [])
    if role in DEV_ROLES:
        return {
            str(e["canonical_id"])
            for e in entries
            if e.get("split") == "train" and str(e.get("decision", "")).startswith("exclude")
        }
    if role == "primary_test":
        return {
            str(e["canonical_id"])
            for e in entries
            if e.get("split") == "test"
            and str(e.get("decision", "")).startswith("exclude_from_primary_test")
        }
    if role == "official_test_sensitivity":
        return set()
    raise ValueError(f"Unknown partition role: {role}")


def verify_dev_records_clean(
    dev_records: list[DatasetRecord],
    manifest: dict,
) -> None:
    """Verify training/CV/calibration records contain no test images, excluded IDs, or dups."""
    excluded_train = {
        str(e["canonical_id"])
        for e in manifest.get("entries", [])
        if e.get("split") == "train" and str(e.get("decision", "")).startswith("exclude")
    }
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    for r in dev_records:
        if r.split != "train":
            raise AssertionError(
                f"Final-test image '{r.canonical_id}' appeared in development partition."
            )
        if r.canonical_id in excluded_train:
            raise AssertionError(
                f"Excluded image '{r.canonical_id}' appeared in development partition."
            )
        if r.canonical_id in seen_ids:
            raise AssertionError(f"Duplicate canonical_id inside dev_records: {r.canonical_id}")
        if r.sha256 in seen_hashes:
            raise AssertionError(f"Duplicate SHA-256 inside dev_records: {r.sha256}")
        seen_ids.add(r.canonical_id)
        seen_hashes.add(r.sha256)


def verify_partition_disjointness(
    dev_records: list[DatasetRecord],
    eval_records: list[DatasetRecord],
) -> None:
    """Verify strict leakage separation between a development partition and a test view.

    Note: Do NOT pass two nested test views (`primary_test` and
    `official_test_sensitivity`) to this function; those share 102 images by design.
    Use `verify_test_view_relationship` for nested test views.
    """
    dev_splits = {r.split for r in dev_records}
    eval_splits = {r.split for r in eval_records}
    if not dev_splits <= {"train"}:
        raise ValueError(
            f"dev_records must come only from 'train' split, got splits={sorted(dev_splits)}. "
            "Use verify_test_view_relationship to compare nested test views."
        )
    if not eval_splits <= {"test"}:
        raise ValueError(
            f"eval_records must come only from 'test' split, got splits={sorted(eval_splits)}."
        )

    dev_ids = [r.canonical_id for r in dev_records]
    eval_ids = [r.canonical_id for r in eval_records]
    if len(dev_ids) != len(set(dev_ids)):
        raise AssertionError("Duplicate canonical_id inside dev_records.")
    if len(eval_ids) != len(set(eval_ids)):
        raise AssertionError("Duplicate canonical_id inside eval_records.")

    id_overlap = set(dev_ids) & set(eval_ids)
    if id_overlap:
        raise AssertionError(f"Canonical ID overlap between dev and eval: {sorted(id_overlap)}")

    dev_hashes = [r.sha256 for r in dev_records]
    eval_hashes = [r.sha256 for r in eval_records]
    if len(dev_hashes) != len(set(dev_hashes)):
        raise AssertionError("Duplicate image SHA-256 content inside dev_records.")
    if len(eval_hashes) != len(set(eval_hashes)):
        raise AssertionError("Duplicate image SHA-256 content inside eval_records.")

    hash_overlap = set(dev_hashes) & set(eval_hashes)
    if hash_overlap:
        raise AssertionError(
            "Identical image bytes (SHA-256) overlap between dev and eval: "
            f"{sorted(hash_overlap)}"
        )


def verify_test_view_relationship(
    primary_test: list[DatasetRecord],
    official_test_sensitivity: list[DatasetRecord],
    quarantined_id: str = "test/IDRiD_064",
) -> None:
    """Verify primary_test is a strict nested subset of official_test_sensitivity."""
    primary_ids = {r.canonical_id for r in primary_test}
    official_ids = {r.canonical_id for r in official_test_sensitivity}
    primary_hashes = {r.sha256 for r in primary_test}
    official_hashes = {r.sha256 for r in official_test_sensitivity}

    if len(primary_ids) != len(primary_test) or len(primary_hashes) != len(primary_test):
        raise AssertionError("Duplicate IDs or SHA-256s in primary_test.")
    if len(official_ids) != len(official_test_sensitivity) or len(official_hashes) != len(
        official_test_sensitivity
    ):
        raise AssertionError("Duplicate IDs or SHA-256s in official_test_sensitivity.")

    extra_in_primary = primary_ids - official_ids
    if extra_in_primary:
        raise AssertionError(f"primary_test not a subset of official: {sorted(extra_in_primary)}")

    diff_ids = official_ids - primary_ids
    if diff_ids != {quarantined_id}:
        raise AssertionError(
            f"Expected difference {{{quarantined_id}}}, got {sorted(diff_ids)}"
        )

    if (primary_hashes & official_hashes) != primary_hashes:
        raise AssertionError("SHA-256 intersection mismatch between primary and official views.")


class IDRiDAdapter:
    """DatasetAdapter for IDRiD Disease Grading enforcing duplicate/leakage policies."""

    name = "idrid_disease_grading"

    def __init__(
        self,
        dataset_root: Path,
        exclusion_manifest_path: Path = DEFAULT_EXCLUSION_MANIFEST,
    ) -> None:
        self.dataset_root = dataset_root
        self.exclusion_manifest_path = exclusion_manifest_path
        self.manifest = load_exclusion_manifest(exclusion_manifest_path)

    def _base_dir(self) -> Path:
        nested = self.dataset_root / "B. Disease Grading"
        return nested if nested.exists() else self.dataset_root

    def load_partition(self, partition: PartitionRole) -> list[DatasetRecord]:
        """Load records for effective_train, cv_dev, calibration, primary_test, or sensitivity."""
        base = self._base_dir()
        if partition in DEV_ROLES:
            split = "train"
            csv_path = base / "2. Groundtruths" / "a. IDRiD_Disease Grading_Training Labels.csv"
            img_dir = base / "1. Original Images" / "a. Training Set"
        elif partition in TEST_VIEW_ROLES:
            split = "test"
            csv_path = base / "2. Groundtruths" / "b. IDRiD_Disease Grading_Testing Labels.csv"
            img_dir = base / "1. Original Images" / "b. Testing Set"
        else:
            raise ValueError(f"Unsupported partition: {partition}")

        excluded = _excluded_ids_for_role(self.manifest, partition)
        df = _load_clean_csv(csv_path)

        records: list[DatasetRecord] = []
        seen_hashes: set[str] = set()
        for _, row in df.iterrows():
            name = str(row["Image name"]).strip()
            canonical_id = f"{split}/{name}"
            if canonical_id in excluded:
                continue

            img_path = img_dir / f"{name}.jpg"
            if not img_path.exists():
                raise FileNotFoundError(f"Missing IDRiD image: {img_path}")

            digest = sha256_file(img_path)
            if digest in seen_hashes:
                raise AssertionError(
                    f"Duplicate image SHA-256 encountered in partition '{partition}': "
                    f"{canonical_id} ({digest})"
                )
            seen_hashes.add(digest)

            dr_grade = int(row["Retinopathy grade"])
            dme_risk = int(row["Risk of macular edema"])
            records.append(
                DatasetRecord(
                    canonical_id=canonical_id,
                    split=split,
                    image_path=img_path,
                    sha256=digest,
                    dr_grade=dr_grade,
                    referable_dr=dr_grade >= 2,
                    dme_risk=dme_risk,
                    patient_id=None,
                    quality_label=None,
                )
            )

        if partition in DEV_ROLES:
            verify_dev_records_clean(records, self.manifest)
        return records

    def load_test_identifiers_only(self) -> list[tuple[str, str]]:
        """Return (canonical_id, sha256) pairs for test images without reading labels or pixels."""
        base = self._base_dir()
        img_dir = base / "1. Original Images" / "b. Testing Set"
        return [
            (f"test/{p.stem}", sha256_file(p))
            for p in sorted(img_dir.glob("*.jpg"))
        ]
