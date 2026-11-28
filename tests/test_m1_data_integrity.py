"""M1 data integrity, canonical check validation, and exclusion-manifest enforcement tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from retinagate.data import (
    DatasetRecord,
    IDRiDAdapter,
    load_exclusion_manifest,
    verify_dev_records_clean,
    verify_partition_disjointness,
    verify_test_view_relationship,
)
from retinagate.results import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_IDRID_ROOT = REPO_ROOT / "data" / "raw" / "idrid"
LOCAL_IEEE_ZIP = REPO_ROOT / "data" / "raw" / "ieee" / "B. Disease Grading.zip"


def _write_dummy_jpg(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=color).save(path, format="JPEG")


def test_canonical_check_artifact_and_manifest_registration() -> None:
    canon_path = REPO_ROOT / "results" / "m1_canonical_check.json"
    manifest_path = REPO_ROOT / "results" / "results_manifest.json"
    assert canon_path.exists()
    canon = json.loads(canon_path.read_text(encoding="utf-8"))
    assert canon["archive_sha256_identical"] is True
    assert canon["verification_status"] == "verified_identical"
    assert canon["ieee_sha256"] == canon["zenodo_sha256"]
    assert canon["canonical_source"]["doi"] == "10.21227/H25W98"
    assert canon["canonical_source"]["license"] == "CC BY 4.0"

    reg = json.loads(manifest_path.read_text(encoding="utf-8"))
    runs = {r["run_id"]: r for r in reg["runs"]}
    assert "m1_canonical_check" in runs
    artifacts = runs["m1_canonical_check"]["artifacts"]
    assert artifacts[0]["path"] == "results/m1_canonical_check.json"
    assert artifacts[0]["sha256"] == sha256_file(canon_path)


def test_exclusion_manifest_schema_and_counts() -> None:
    manifest = load_exclusion_manifest(REPO_ROOT / "configs" / "idrid_exclusion_manifest.json")
    eff = manifest["effective_counts"]
    assert eff["train_n"] == 403
    assert eff["excluded_train_n"] == 10
    assert eff["primary_test_n"] == 102
    assert eff["secondary_official_test_n"] == 103
    assert sum(eff["train_dr_counts"].values()) == 403
    assert sum(eff["primary_test_dr_counts"].values()) == 102
    assert sum(eff["secondary_official_test_dr_counts"].values()) == 103


def test_adapter_enforces_exclusion_manifest_on_synthetic_fixture(tmp_path: Path) -> None:
    """CI-safe synthetic fixture verifying dev exclusion enforcement and nested test views."""
    base = tmp_path / "B. Disease Grading"
    train_dir = base / "1. Original Images" / "a. Training Set"
    test_dir = base / "1. Original Images" / "b. Testing Set"
    gt_dir = base / "2. Groundtruths"
    gt_dir.mkdir(parents=True, exist_ok=True)

    # Synthetic images: 001 (kept), 118 (train dup of test/064), 021 (conflicting DR)
    _write_dummy_jpg(train_dir / "IDRiD_001.jpg", (10, 20, 30))
    _write_dummy_jpg(train_dir / "IDRiD_118.jpg", (40, 50, 60))
    _write_dummy_jpg(train_dir / "IDRiD_021.jpg", (70, 80, 90))

    # Synthetic test images: 001 (kept), 064 (identical bytes to train/118, excluded from primary)
    _write_dummy_jpg(test_dir / "IDRiD_001.jpg", (110, 120, 130))
    (test_dir / "IDRiD_064.jpg").write_bytes((train_dir / "IDRiD_118.jpg").read_bytes())

    pd.DataFrame(
        {
            "Image name": ["IDRiD_001", "IDRiD_118", "IDRiD_021"],
            "Retinopathy grade": [2, 0, 1],
            "Risk of macular edema ": [1, 0, 0],
        }
    ).to_csv(gt_dir / "a. IDRiD_Disease Grading_Training Labels.csv", index=False)

    pd.DataFrame(
        {
            "Image name": ["IDRiD_001", "IDRiD_064"],
            "Retinopathy grade": [0, 3],
            "Risk of macular edema ": [0, 0],
        }
    ).to_csv(gt_dir / "b. IDRiD_Disease Grading_Testing Labels.csv", index=False)

    adapter = IDRiDAdapter(
        dataset_root=tmp_path,
        exclusion_manifest_path=REPO_ROOT / "configs" / "idrid_exclusion_manifest.json",
    )
    for role in ("effective_train", "cv_dev", "calibration"):
        recs = adapter.load_partition(role)  # type: ignore[arg-type]
        assert [r.canonical_id for r in recs] == ["train/IDRiD_001"]
        verify_dev_records_clean(recs, adapter.manifest)

    primary_test = adapter.load_partition("primary_test")
    assert [r.canonical_id for r in primary_test] == ["test/IDRiD_001"]

    sensitivity_test = adapter.load_partition("official_test_sensitivity")
    assert [r.canonical_id for r in sensitivity_test] == ["test/IDRiD_001", "test/IDRiD_064"]

    train_recs = adapter.load_partition("effective_train")
    verify_partition_disjointness(train_recs, primary_test)
    verify_partition_disjointness(train_recs, sensitivity_test)
    verify_test_view_relationship(primary_test, sensitivity_test)

    # Attempting to call verify_partition_disjointness on two test views must fail explicitly
    with pytest.raises(ValueError, match="train"):
        verify_partition_disjointness(primary_test, sensitivity_test)


def test_disjointness_detects_byte_leakage(tmp_path: Path) -> None:
    base = tmp_path / "B. Disease Grading"
    train_dir = base / "1. Original Images" / "a. Training Set"
    test_dir = base / "1. Original Images" / "b. Testing Set"
    gt_dir = base / "2. Groundtruths"
    gt_dir.mkdir(parents=True, exist_ok=True)

    _write_dummy_jpg(train_dir / "IDRiD_001.jpg", (15, 25, 35))
    (test_dir / "IDRiD_001.jpg").parent.mkdir(parents=True, exist_ok=True)
    (test_dir / "IDRiD_001.jpg").write_bytes((train_dir / "IDRiD_001.jpg").read_bytes())

    pd.DataFrame(
        {"Image name": ["IDRiD_001"], "Retinopathy grade": [0], "Risk of macular edema": [0]}
    ).to_csv(gt_dir / "a. IDRiD_Disease Grading_Training Labels.csv", index=False)
    pd.DataFrame(
        {"Image name": ["IDRiD_001"], "Retinopathy grade": [2], "Risk of macular edema": [0]}
    ).to_csv(gt_dir / "b. IDRiD_Disease Grading_Testing Labels.csv", index=False)

    empty_manifest = tmp_path / "empty_manifest.json"
    empty_manifest.write_text('{"entries": []}', encoding="utf-8")
    adapter = IDRiDAdapter(dataset_root=tmp_path, exclusion_manifest_path=empty_manifest)

    with pytest.raises(AssertionError, match="SHA-256"):
        verify_partition_disjointness(
            adapter.load_partition("effective_train"),
            adapter.load_partition("primary_test"),
        )


def test_verify_dev_records_clean_rejects_excluded_or_test_records(tmp_path: Path) -> None:
    manifest = load_exclusion_manifest(REPO_ROOT / "configs" / "idrid_exclusion_manifest.json")
    test_rec = DatasetRecord(
        canonical_id="test/IDRiD_001",
        split="test",
        image_path=tmp_path / "t.jpg",
        sha256="aaa",
        dr_grade=0,
        referable_dr=False,
    )
    with pytest.raises(AssertionError, match="Final-test"):
        verify_dev_records_clean([test_rec], manifest)

    excluded_rec = DatasetRecord(
        canonical_id="train/IDRiD_118",
        split="train",
        image_path=tmp_path / "x.jpg",
        sha256="bbb",
        dr_grade=0,
        referable_dr=False,
    )
    with pytest.raises(AssertionError, match="Excluded image"):
        verify_dev_records_clean([excluded_rec], manifest)


@pytest.mark.skipif(not LOCAL_IDRID_ROOT.exists(), reason="Local IDRiD raw data not present")
def test_real_idrid_partitions_disjointness_and_nested_test_views() -> None:
    adapter = IDRiDAdapter(dataset_root=LOCAL_IDRID_ROOT)

    eff_train = adapter.load_partition("effective_train")
    cv_dev = adapter.load_partition("cv_dev")
    calib = adapter.load_partition("calibration")
    primary_test = adapter.load_partition("primary_test")
    sens_test = adapter.load_partition("official_test_sensitivity")

    # 1. Exact development and test counts
    assert len(eff_train) == 403
    assert len(cv_dev) == 403
    assert len(calib) == 403
    assert len(primary_test) == 102
    assert len(sens_test) == 103

    # 2. Dev roles never include excluded or final-test images
    excluded_train = {
        "train/IDRiD_118",
        "train/IDRiD_021",
        "train/IDRiD_391",
        "train/IDRiD_028",
        "train/IDRiD_327",
        "train/IDRiD_013",
        "train/IDRiD_397",
        "train/IDRiD_333",
        "train/IDRiD_375",
        "train/IDRiD_279",
    }
    for dev_recs in (eff_train, cv_dev, calib):
        dev_ids = {r.canonical_id for r in dev_recs}
        assert excluded_train.isdisjoint(dev_ids)
        assert all(r.split == "train" for r in dev_recs)
        verify_dev_records_clean(dev_recs, adapter.manifest)
        verify_partition_disjointness(dev_recs, primary_test)
        verify_partition_disjointness(dev_recs, sens_test)

    # 3. Nested test views: primary_test (102) is a subset of official_test_sensitivity (103)
    primary_ids = {r.canonical_id for r in primary_test}
    sens_ids = {r.canonical_id for r in sens_test}
    assert len(primary_ids & sens_ids) == 102
    assert (sens_ids - primary_ids) == {"test/IDRiD_064"}
    assert (primary_ids - sens_ids) == set()

    primary_hashes = {r.sha256 for r in primary_test}
    sens_hashes = {r.sha256 for r in sens_test}
    assert len(primary_hashes & sens_hashes) == 102
    verify_test_view_relationship(primary_test, sens_test, quarantined_id="test/IDRiD_064")


@pytest.mark.skipif(not LOCAL_IEEE_ZIP.exists(), reason="Local IEEE zip not present")
def test_ieee_zip_still_present_and_matches_hash() -> None:
    assert (
        sha256_file(LOCAL_IEEE_ZIP)
        == "8a9f4752b35d74cc35ff48b21ad44f295a6f800110ec218fc2d1c264803e4d8c"
    )
