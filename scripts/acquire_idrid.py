#!/usr/bin/env python3
"""M1: Acquire and verify IDRiD Disease Grading archive from Zenodo (CC BY 4.0)."""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import truststore
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import check_disk  # noqa: E402
from retinagate.results import sha256_file, update_results_manifest  # noqa: E402

ZENODO_RECORD_ID = "17219542"
ZENODO_DOI = "10.5281/zenodo.17219542"
ZENODO_CONCEPT_DOI = "10.5281/zenodo.17219541"
ZENODO_REVISION = 4
ARCHIVE_NAME = "B. Disease Grading.zip"
ARCHIVE_URL = (
    "https://zenodo.org/api/records/17219542/files/B.%20Disease%20Grading.zip/content"
)
EXPECTED_SIZE = 212405123
EXPECTED_MD5 = "b9239a4b956021a1cf0225522f11f58f"

EXPECTED_TRAIN_COUNTS = {0: 134, 1: 20, 2: 136, 3: 74, 4: 49}
EXPECTED_TEST_COUNTS = {0: 34, 1: 5, 2: 32, 3: 19, 4: 13}


def file_hashes(path: Path) -> tuple[str, str]:
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            md5.update(chunk)
            sha256.update(chunk)
    return md5.hexdigest(), sha256.hexdigest()


def safe_extract(zip_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_dir / member.filename).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise RuntimeError(f"Unsafe zip member path: {member.filename}")
        zf.extractall(dest_dir)


def load_clean_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df.columns = [c.strip() for c in df.columns]
    df["Image name"] = df["Image name"].astype(str).str.strip()
    return df


def main() -> int:
    ok, stats = check_disk.check_disk(REPO_ROOT, required_gib=0.35)
    print(
        f"Disk check: free={stats['free_gib']:.2f} GiB, "
        f"projected={stats['projected_free_gib']:.2f} GiB"
    )
    if not ok:
        print("ABORT: Insufficient disk space.", file=sys.stderr)
        return 1

    raw_dir = REPO_ROOT / "data" / "raw"
    extract_dir = raw_dir / "idrid"
    raw_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    archive_path = raw_dir / ARCHIVE_NAME

    need_download = True
    if archive_path.exists() and archive_path.stat().st_size == EXPECTED_SIZE:
        md5_existing, sha256_existing = file_hashes(archive_path)
        if md5_existing == EXPECTED_MD5:
            print(f"Using verified local archive {archive_path} (md5={md5_existing})")
            need_download = False

    if need_download:
        truststore.inject_into_ssl()
        print(f"Downloading {ARCHIVE_URL} -> {archive_path}")
        req = urllib.request.Request(ARCHIVE_URL, headers={"User-Agent": "RetinaGate-M1/0.1"})
        with urllib.request.urlopen(req, timeout=120) as resp, archive_path.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)

    size_bytes = archive_path.stat().st_size
    md5_hex, sha256_hex = file_hashes(archive_path)
    print(f"Archive size={size_bytes} bytes, md5={md5_hex}, sha256={sha256_hex}")

    if size_bytes != EXPECTED_SIZE or md5_hex != EXPECTED_MD5:
        print(
            f"MISMATCH: expected size={EXPECTED_SIZE}, md5={EXPECTED_MD5}; "
            f"got size={size_bytes}, md5={md5_hex}",
            file=sys.stderr,
        )
        return 2

    img_files_existing = [
        p
        for p in extract_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and "__MACOSX" not in p.parts
    ]
    if len(img_files_existing) != 516:
        print(f"Extracting to {extract_dir} ...")
        safe_extract(archive_path, extract_dir)

    csv_files = sorted(extract_dir.rglob("*.csv"))
    img_files = sorted(
        p
        for p in extract_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and "__MACOSX" not in p.parts
    )
    print(f"Found {len(csv_files)} CSV files and {len(img_files)} image files.")

    train_csv = [c for c in csv_files if "training" in c.name.lower()][0]
    test_csv = [c for c in csv_files if "testing" in c.name.lower()][0]
    train_df = load_clean_csv(train_csv)
    test_df = load_clean_csv(test_csv)

    train_counts = {int(k): int(v) for k, v in train_df["Retinopathy grade"].value_counts().items()}
    test_counts = {int(k): int(v) for k, v in test_df["Retinopathy grade"].value_counts().items()}
    train_dme = {
        int(k): int(v) for k, v in train_df["Risk of macular edema"].value_counts().items()
    }
    test_dme = {
        int(k): int(v) for k, v in test_df["Risk of macular edema"].value_counts().items()
    }

    train_imgs = sorted(p for p in img_files if "training" in str(p).lower())
    test_imgs = sorted(p for p in img_files if "testing" in str(p).lower())

    train_stems = {p.stem: p for p in train_imgs}
    test_stems = {p.stem: p for p in test_imgs}
    missing_train = sorted(set(train_df["Image name"]) - set(train_stems))
    missing_test = sorted(set(test_df["Image name"]) - set(test_stems))

    # Check exact image-bytes SHA-256 overlap between train and test
    train_sha_map = {sha256_file(p): p.name for p in train_imgs}
    test_sha_map = {sha256_file(p): p.name for p in test_imgs}
    byte_overlap = sorted(set(train_sha_map) & set(test_sha_map))

    dims_set: set[tuple[int, int]] = set()
    for p in img_files:
        with Image.open(p) as im:
            dims_set.add(im.size)

    mismatches: list[str] = []
    if len(img_files) != 516:
        mismatches.append(f"Total image count {len(img_files)} != 516")
    if len(train_imgs) != 413 or len(train_df) != 413:
        mismatches.append(f"Train count imgs={len(train_imgs)}, csv={len(train_df)} != 413")
    if len(test_imgs) != 103 or len(test_df) != 103:
        mismatches.append(f"Test count imgs={len(test_imgs)}, csv={len(test_df)} != 103")
    if train_counts != EXPECTED_TRAIN_COUNTS:
        mismatches.append(f"Train DR counts {train_counts} != {EXPECTED_TRAIN_COUNTS}")
    if test_counts != EXPECTED_TEST_COUNTS:
        mismatches.append(f"Test DR counts {test_counts} != {EXPECTED_TEST_COUNTS}")
    if missing_train:
        mismatches.append(f"Missing train image files: {missing_train}")
    if missing_test:
        mismatches.append(f"Missing test image files: {missing_test}")
    if byte_overlap:
        mismatches.append(f"Identical image bytes across train/test: {byte_overlap}")

    verification = {
        "source": {
            "provider": "Zenodo",
            "record_id": ZENODO_RECORD_ID,
            "doi": ZENODO_DOI,
            "concept_doi": ZENODO_CONCEPT_DOI,
            "revision": ZENODO_REVISION,
            "license": "cc-by-4.0",
            "canonical_doi": "10.21227/H25W98",
            "archive_name": ARCHIVE_NAME,
            "archive_size_bytes": size_bytes,
            "archive_md5": md5_hex,
            "archive_sha256": sha256_hex,
        },
        "structure": {
            "csv_files": [str(c.relative_to(extract_dir)) for c in csv_files],
            "train_columns": list(train_df.columns),
            "test_columns": list(test_df.columns),
            "total_images": len(img_files),
            "train_images": len(train_imgs),
            "test_images": len(test_imgs),
            "image_dimensions": [list(d) for d in sorted(dims_set)],
            "filename_numbering_note": (
                "Both train and test folders reuse IDRiD_001..IDRiD_103 prefixes; "
                "canonical sample IDs must include the split prefix (train/ or test/)."
            ),
        },
        "labels": {
            "train_dr_counts": {str(k): train_counts[k] for k in sorted(train_counts)},
            "test_dr_counts": {str(k): test_counts[k] for k in sorted(test_counts)},
            "train_dme_counts": {str(k): train_dme[k] for k in sorted(train_dme)},
            "test_dme_counts": {str(k): test_dme[k] for k in sorted(test_dme)},
            "missing_train_images": missing_train,
            "missing_test_images": missing_test,
            "byte_identical_train_test_overlap": byte_overlap,
            "patient_id_column_present": any("patient" in c.lower() for c in train_df.columns),
            "quality_label_column_present": any(
                "quality" in c.lower() or "gradab" in c.lower() for c in train_df.columns
            ),
        },
        "mismatches": mismatches,
        "verified": len(mismatches) == 0,
    }

    out_path = REPO_ROOT / "results" / "m1_idrid_verification.json"
    out_path.write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")

    # Delete archive as required by M1 to preserve disk space
    archive_path.unlink()
    print(f"Deleted temporary archive {archive_path}")

    _, stats_after = check_disk.check_disk(REPO_ROOT, required_gib=0.0)
    print(f"Post-extraction free disk: {stats_after['free_gib']:.2f} GiB")

    update_results_manifest(
        manifest_path=REPO_ROOT / "results" / "results_manifest.json",
        run_id="m1_idrid_verification",
        repo_root=REPO_ROOT,
        config_hash=sha256_hex,
        data_manifest_hash=sha256_file(out_path),
        seeds=[],
        artifacts=[{"path": "results/m1_idrid_verification.json", "sha256": sha256_file(out_path)}],
        notes="Zenodo IDRiD Disease Grading archive verified and extracted.",
    )

    if mismatches:
        print("VERIFICATION FAILED:", mismatches, file=sys.stderr)
        return 3
    print("IDRiD verification PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
