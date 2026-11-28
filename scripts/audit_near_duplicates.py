#!/usr/bin/env python3
"""Near-duplicate audit across all 516 IDRiD images (vessel high-pass, thumbnail r, dHash)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from retinagate.results import sha256_file, update_results_manifest  # noqa: E402


def compute_signatures(
    img_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (thumb_vec, vessel_hp_vec, vessel_hp_flip_vec, dhash256, dhash256_flip)."""
    bgr = cv2.imread(str(img_path), cv2.IMREAD_REDUCED_COLOR_8)
    if bgr is None:
        raise RuntimeError(f"Failed to read {img_path}")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    green = bgr[:, :, 1].astype(np.float32)

    h, w = gray.shape
    y0, y1 = int(h * 0.20), int(h * 0.80)
    x0, x1 = int(w * 0.20), int(w * 0.80)

    # 1) Central-FOV intensity thumbnail
    thumb = cv2.resize(gray[y0:y1, x0:x1], (64, 64), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    vec = thumb.ravel()
    vec = vec - vec.mean()
    norm = float(np.linalg.norm(vec))
    vec = vec / norm if norm > 1e-8 else vec

    # 2) Green-channel high-pass vessel structure inside central FOV (removes global illumination)
    blur = cv2.GaussianBlur(green, (0, 0), sigmaX=7.0)
    hp = (green - blur)[y0:y1, x0:x1]
    hp_small = cv2.resize(hp, (96, 96), interpolation=cv2.INTER_AREA)
    hp_vec = hp_small.ravel()
    hp_vec = hp_vec - hp_vec.mean()
    hp_norm = float(np.linalg.norm(hp_vec))
    hp_vec = hp_vec / hp_norm if hp_norm > 1e-8 else hp_vec

    hp_flip_small = cv2.flip(hp_small, 1)
    hp_flip_vec = hp_flip_small.ravel()
    hp_flip_vec = hp_flip_vec - hp_flip_vec.mean()
    hp_flip_norm = float(np.linalg.norm(hp_flip_vec))
    hp_flip_vec = hp_flip_vec / hp_flip_norm if hp_flip_norm > 1e-8 else hp_flip_vec

    # 3) 256-bit dHash
    d_small = cv2.resize(gray, (17, 16), interpolation=cv2.INTER_AREA)
    dhash = (d_small[:, 1:] > d_small[:, :-1]).ravel().astype(np.float32)
    d_flip = cv2.resize(cv2.flip(gray, 1), (17, 16), interpolation=cv2.INTER_AREA)
    dhash_flip = (d_flip[:, 1:] > d_flip[:, :-1]).ravel().astype(np.float32)

    return vec, hp_vec, hp_flip_vec, dhash, dhash_flip


def main() -> int:
    base = REPO_ROOT / "data" / "raw" / "idrid" / "B. Disease Grading" / "1. Original Images"
    records: list[dict[str, object]] = []
    vecs: list[np.ndarray] = []
    hp_vecs: list[np.ndarray] = []
    hp_flip_vecs: list[np.ndarray] = []
    dhashes: list[np.ndarray] = []
    dhashes_flip: list[np.ndarray] = []

    for split, folder in [("train", "a. Training Set"), ("test", "b. Testing Set")]:
        for p in sorted((base / folder).glob("*.jpg")):
            vec, hp, hp_f, dh, dh_f = compute_signatures(p)
            records.append(
                {
                    "canonical_id": f"{split}/{p.stem}",
                    "split": split,
                    "sha256": sha256_file(p),
                }
            )
            vecs.append(vec)
            hp_vecs.append(hp)
            hp_flip_vecs.append(hp_f)
            dhashes.append(dh)
            dhashes_flip.append(dh_f)

    corr = np.stack(vecs, axis=0) @ np.stack(vecs, axis=0).T
    hp_mat = np.stack(hp_vecs, axis=0)
    hp_flip_mat = np.stack(hp_flip_vecs, axis=0)
    hp_corr = hp_mat @ hp_mat.T
    hp_flip_corr = hp_mat @ hp_flip_mat.T

    dh_mat = np.stack(dhashes, axis=0)
    dh_flip_mat = np.stack(dhashes_flip, axis=0)
    ham_mat = (dh_mat @ (1.0 - dh_mat.T)) + ((1.0 - dh_mat) @ dh_mat.T)
    ham_flip_mat = (dh_mat @ (1.0 - dh_flip_mat.T)) + ((1.0 - dh_mat) @ dh_flip_mat.T)

    n = len(records)
    cross_pairs: list[dict[str, object]] = []
    train_pairs: list[dict[str, object]] = []

    for i in range(n):
        ri = records[i]
        for j in range(i + 1, n):
            rj = records[j]
            if ri["split"] != rj["split"] or (ri["split"] == "train" and rj["split"] == "train"):
                exact = ri["sha256"] == rj["sha256"]
                pair = {
                    "a": ri["canonical_id"],
                    "b": rj["canonical_id"],
                    "exact_sha256_match": exact,
                    "vessel_hp_r": round(float(hp_corr[i, j]), 5),
                    "vessel_hp_flip_r": round(float(hp_flip_corr[i, j]), 5),
                    "fov_pearson_r": round(float(corr[i, j]), 5),
                    "dhash256_hamming": int(round(float(ham_mat[i, j]))),
                    "dhash256_flip_hamming": int(round(float(ham_flip_mat[i, j]))),
                }
                if ri["split"] != rj["split"]:
                    cross_pairs.append(pair)
                else:
                    train_pairs.append(pair)

    hp_threshold = 0.45

    def is_vessel_near_dup(p: dict[str, object]) -> bool:
        return (not p["exact_sha256_match"]) and (
            max(float(p["vessel_hp_r"]), float(p["vessel_hp_flip_r"])) >= hp_threshold
        )

    non_exact_cross = sorted(
        [p for p in cross_pairs if is_vessel_near_dup(p)],
        key=lambda x: -max(float(x["vessel_hp_r"]), float(x["vessel_hp_flip_r"])),
    )
    non_exact_train = sorted(
        [p for p in train_pairs if is_vessel_near_dup(p)],
        key=lambda x: -max(float(x["vessel_hp_r"]), float(x["vessel_hp_flip_r"])),
    )

    top15_cross = sorted(
        [p for p in cross_pairs if not p["exact_sha256_match"]],
        key=lambda x: -max(float(x["vessel_hp_r"]), float(x["vessel_hp_flip_r"])),
    )[:15]
    top15_train = sorted(
        [p for p in train_pairs if not p["exact_sha256_match"]],
        key=lambda x: -max(float(x["vessel_hp_r"]), float(x["vessel_hp_flip_r"])),
    )[:15]

    report = {
        "total_images": n,
        "method": (
            "Green-channel Difference-of-Gaussians (sigma=7 on 1/8 JPEG) central-FOV "
            "vessel structure Pearson correlation, plus central-FOV intensity Pearson r "
            "and 256-bit dHash."
        ),
        "vessel_hp_r_threshold": hp_threshold,
        "exact_cross_split_pairs": [p for p in cross_pairs if p["exact_sha256_match"]],
        "exact_train_train_pairs": [p for p in train_pairs if p["exact_sha256_match"]],
        "non_exact_cross_split_near_duplicates": non_exact_cross,
        "non_exact_train_train_near_duplicates": non_exact_train,
        "top15_non_exact_cross_split_by_vessel_hp_r": top15_cross,
        "top15_non_exact_train_train_by_vessel_hp_r": top15_train,
    }

    out_path = REPO_ROOT / "results" / "m1_near_duplicate_audit.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    update_results_manifest(
        manifest_path=REPO_ROOT / "results" / "results_manifest.json",
        run_id="m1_near_duplicate_audit",
        repo_root=REPO_ROOT,
        config_hash=sha256_file(Path(__file__)),
        data_manifest_hash=sha256_file(out_path),
        seeds=[],
        artifacts=[
            {"path": "results/m1_near_duplicate_audit.json", "sha256": sha256_file(out_path)}
        ],
        notes=(
            "Near-duplicate audit (vessel high-pass r, thumbnail r, dHash) "
            "over 516 IDRiD images."
        ),
    )
    print(
        f"Audited {n} images: "
        f"non_exact_cross(>=0.45)={len(non_exact_cross)}, "
        f"non_exact_train(>=0.45)={len(non_exact_train)}"
    )
    print("Top 5 non-exact cross-split by vessel_hp_r:")
    for p in top15_cross[:5]:
        print(" ", p)
    print("Top 5 non-exact train-train by vessel_hp_r:")
    for p in top15_train[:5]:
        print(" ", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
