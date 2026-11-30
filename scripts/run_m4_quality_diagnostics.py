#!/usr/bin/env python3
"""M4 Phase H: Compute transparent image-quality signal heuristics on effective_train cache."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from retinagate.quality import compute_quality_diagnostics  # noqa: E402
from retinagate.results import sha256_file, update_results_manifest  # noqa: E402


def summarize_series(vals: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(vals)),
        "p05": float(np.percentile(vals, 5)),
        "p25": float(np.percentile(vals, 25)),
        "median": float(np.percentile(vals, 50)),
        "p75": float(np.percentile(vals, 75)),
        "p95": float(np.percentile(vals, 95)),
        "max": float(np.max(vals)),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
    }


def main() -> int:
    cache_manifest_path = REPO_ROOT / "cache" / "idrid_512" / "cache_manifest.json"
    manifest = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("partition") != "effective_train":
        raise AssertionError("Quality diagnostics may only inspect effective_train cache.")

    rows: list[dict[str, Any]] = []
    for entry in manifest["entries"]:
        img_path = REPO_ROOT / entry["cached_path"]
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(img_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        q = compute_quality_diagnostics(rgb)
        rows.append(
            {
                "canonical_id": entry["canonical_id"],
                "source_sha256": entry["source_sha256"],
                "dr_grade": int(entry["dr_grade"]),
                **q,
            }
        )

    df = pd.DataFrame(rows).sort_values("canonical_id").reset_index(drop=True)
    csv_path = REPO_ROOT / "results" / "m4_quality_diagnostics_dev.csv"
    df.to_csv(csv_path, index=False)

    metric_cols = [
        "blur_laplacian_var",
        "blur_tenengrad",
        "exposure_mean_luma",
        "exposure_std_luma",
        "exposure_p05_luma",
        "exposure_p95_luma",
        "underexposed_fraction",
        "overexposed_fraction",
        "glare_saturated_fraction",
        "framing_fov_area_ratio",
        "framing_border_touch_fraction",
    ]
    summary = {
        "partition": "effective_train",
        "n": int(len(df)),
        "is_learned_gradability_model": False,
        "note": (
            "Transparent deterministic signal heuristics computed at 512x512 inside eroded FOV. "
            "IDRiD contains adequate-quality images only and no ungradable labels; these are "
            "not clinical gradability scores and remain separate from model uncertainty."
        ),
        "reference_percentiles": {
            col: summarize_series(df[col].to_numpy(dtype=np.float64)) for col in metric_cols
        },
    }
    summary_path = REPO_ROOT / "results" / "m4_quality_diagnostics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Plot reference distributions
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    plot_specs = [
        ("blur_laplacian_var", "Blur: Laplacian Variance (eroded FOV)"),
        ("exposure_mean_luma", "Exposure: Mean Luma (eroded FOV)"),
        ("glare_saturated_fraction", "Glare: Saturated Pixel Fraction (>=250)"),
        ("framing_fov_area_ratio", "Framing: FOV Area Ratio"),
    ]
    for ax, (col, title) in zip(axes.flat, plot_specs):
        vals = df[col].to_numpy(dtype=np.float64)
        ax.hist(vals, bins=25, color="#1f4e79", alpha=0.85, edgecolor="white")
        ax.axvline(float(np.percentile(vals, 5)), color="#b91c1c", linestyle="--", label="p05")
        ax.axvline(float(np.percentile(vals, 50)), color="#047857", linestyle="-", label="p50")
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Images")
        ax.legend(fontsize=8)
    fig.suptitle("IDRiD Effective Train (N=403) Image-Quality Heuristic Distributions", fontsize=12)
    fig.tight_layout()
    fig_path = REPO_ROOT / "results" / "figures" / "m4_quality_distributions.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    update_results_manifest(
        manifest_path=REPO_ROOT / "results" / "results_manifest.json",
        run_id="m4_quality_diagnostics",
        repo_root=REPO_ROOT,
        config_hash=sha256_file(Path(__file__)),
        data_manifest_hash=sha256_file(cache_manifest_path),
        seeds=[],
        artifacts=[
            {
                "path": "results/m4_quality_diagnostics_summary.json",
                "sha256": sha256_file(summary_path),
            },
            {"path": "results/m4_quality_diagnostics_dev.csv", "sha256": sha256_file(csv_path)},
            {
                "path": "results/figures/m4_quality_distributions.png",
                "sha256": sha256_file(fig_path),
            },
        ],
        notes="M4 Phase H non-learned image-quality signal heuristics on effective_train cache.",
    )
    print(f"Computed quality diagnostics on {len(df)} images -> {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
