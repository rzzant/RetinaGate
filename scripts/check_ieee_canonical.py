#!/usr/bin/env python3
"""Compare manually downloaded IEEE DataPort IDRiD zip against the Zenodo mirror."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import check_disk  # noqa: E402
from retinagate.results import sha256_file, update_results_manifest  # noqa: E402

ZENODO_ARCHIVE_SHA256 = "8a9f4752b35d74cc35ff48b21ad44f295a6f800110ec218fc2d1c264803e4d8c"


def zip_member_sha256s(zip_path: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            if info.is_dir() or "__MACOSX" in info.filename:
                continue
            h = hashlib.sha256()
            with zf.open(info, "r") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            hashes[info.filename] = h.hexdigest()
    return hashes


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify IEEE DataPort IDRiD archive vs Zenodo.")
    parser.add_argument(
        "--delete-after-review",
        action="store_true",
        help="Delete the IEEE archive after verification artifacts are written (default: keep).",
    )
    args = parser.parse_args()

    ok, stats = check_disk.check_disk(REPO_ROOT, required_gib=0.05)
    print(
        f"Disk check: free={stats['free_gib']:.2f} GiB, "
        f"projected={stats['projected_free_gib']:.2f} GiB"
    )
    if not ok:
        print("ABORT: Insufficient disk space.", file=sys.stderr)
        return 1

    ieee_dir = REPO_ROOT / "data" / "raw" / "ieee"
    zips = sorted(ieee_dir.glob("*.zip"))
    if not zips:
        print(
            f"No .zip file found in {ieee_dir}. "
            "Place 'B. Disease Grading.zip' from IEEE DataPort (10.21227/H25W98) there.",
            file=sys.stderr,
        )
        return 2
    if len(zips) > 1:
        print(f"Expected 1 zip in {ieee_dir}, found: {[z.name for z in zips]}", file=sys.stderr)
        return 2

    ieee_zip = zips[0]
    ieee_sha256 = sha256_file(ieee_zip)
    ieee_size = ieee_zip.stat().st_size
    identical = ieee_sha256 == ZENODO_ARCHIVE_SHA256
    print(f"IEEE zip: {ieee_zip.name} ({ieee_size} bytes), sha256={ieee_sha256}")
    print(f"Matches Zenodo archive SHA-256 ({ZENODO_ARCHIVE_SHA256}): {identical}")

    result: dict[str, object] = {
        "canonical_source": {
            "provider": "IEEE DataPort",
            "doi": "10.21227/H25W98",
            "title": "Indian Diabetic Retinopathy Image Dataset (IDRiD)",
            "authors": "Porwal, P. et al. (2018)",
            "license": "CC BY 4.0",
        },
        "mirror_source": {
            "provider": "Zenodo",
            "record_id": "17219542",
            "doi": "10.5281/zenodo.17219542",
            "license": "cc-by-4.0",
        },
        "ieee_zip_name": ieee_zip.name,
        "ieee_size_bytes": ieee_size,
        "ieee_sha256": ieee_sha256,
        "zenodo_sha256": ZENODO_ARCHIVE_SHA256,
        "archive_sha256_identical": identical,
        "verification_status": "verified_identical" if identical else "differs_requires_review",
    }

    if not identical:
        print("SHA-256 differs from Zenodo mirror; comparing per-file hashes inside zip...")
        ieee_members = zip_member_sha256s(ieee_zip)
        zenodo_dir = REPO_ROOT / "data" / "raw" / "idrid"
        zenodo_members = {
            str(p.relative_to(zenodo_dir)): sha256_file(p)
            for p in sorted(zenodo_dir.rglob("*"))
            if p.is_file() and "__MACOSX" not in p.parts
        }
        only_ieee = sorted(set(ieee_members) - set(zenodo_members))
        only_zenodo = sorted(set(zenodo_members) - set(ieee_members))
        differing_files = [
            {
                "path": k,
                "ieee_sha256": ieee_members[k],
                "zenodo_sha256": zenodo_members[k],
            }
            for k in sorted(set(ieee_members) & set(zenodo_members))
            if ieee_members[k] != zenodo_members[k]
        ]
        result["only_in_ieee"] = only_ieee
        result["only_in_zenodo"] = only_zenodo
        result["differing_files_count"] = len(differing_files)
        result["differing_files"] = differing_files
        print(
            f"Comparison complete: only_ieee={len(only_ieee)}, "
            f"only_zenodo={len(only_zenodo)}, differing={len(differing_files)}"
        )

    out_path = REPO_ROOT / "results" / "m1_canonical_check.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    if args.delete_after_review:
        ieee_zip.unlink()
        print(f"Deleted {ieee_zip} as requested.")
    else:
        print(f"Kept {ieee_zip} until review is complete (pass --delete-after-review to remove).")

    update_results_manifest(
        manifest_path=REPO_ROOT / "results" / "results_manifest.json",
        run_id="m1_canonical_check",
        repo_root=REPO_ROOT,
        config_hash=ieee_sha256,
        data_manifest_hash=sha256_file(out_path),
        seeds=[],
        artifacts=[{"path": "results/m1_canonical_check.json", "sha256": sha256_file(out_path)}],
        notes="Canonical IEEE DataPort archive comparison against Zenodo mirror.",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
