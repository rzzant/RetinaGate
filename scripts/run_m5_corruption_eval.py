#!/usr/bin/env python3
"""M5 Controlled-Corruption Robustness Evaluation CLI (Smoke & Full Modes)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import check_disk  # noqa: E402
from retinagate.evaluation import M5EvalConfig, M5EvaluationError, run_m5_evaluation  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="RetinaGate M5 Controlled-Corruption Evaluation Runner (Exp B OOF)."
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "full"),
        default="smoke",
        help="smoke runs 1 dev image x 51 conditions; full runs all 403 x 51 (requires approval).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Inference mini-batch size (default: 4 for 8 GB Apple M1).",
    )
    parser.add_argument(
        "--smoke-id",
        type=str,
        default=None,
        help="Optional canonical ID (train/...) for smoke test; defaults to Fold 0 val_ids[0].",
    )
    parser.add_argument(
        "--skip-bootstrap",
        action="store_true",
        help="Explicitly skip 2,000-resample paired stratified bootstrap in full mode (recorded).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume full mode from strictly verified per-fold artifacts in results/m5/folds/.",
    )
    args = parser.parse_args()

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    cfg = M5EvalConfig(batch_size=args.batch_size)
    req_gib = cfg.smoke_required_disk_gib if args.mode == "smoke" else cfg.full_required_disk_gib
    ok, stats = check_disk.check_disk(
        REPO_ROOT, required_gib=req_gib, min_free_gib=cfg.min_free_disk_gib
    )
    print(
        f"Disk check ({REPO_ROOT}): free={stats['free_gib']:.2f} GiB, "
        f"required={stats['required_gib']:.2f} GiB, "
        f"projected_free={stats['projected_free_gib']:.2f} GiB, "
        f"threshold={stats['min_free_gib']:.2f} GiB",
        flush=True,
    )
    if not ok:
        return 1

    try:
        report = run_m5_evaluation(
            repo_root=REPO_ROOT,
            mode=args.mode,
            batch_size=args.batch_size,
            smoke_canonical_id=args.smoke_id,
            skip_bootstrap=bool(args.skip_bootstrap),
            resume=bool(args.resume),
        )
    except M5EvaluationError as exc:
        print(f"M5 FAILED CLOSED ({args.mode}): {exc}", file=sys.stderr, flush=True)
        return 1

    if args.mode == "smoke":
        parity = report["clean_m3_oof_parity"]
        mem = report["memory_stats"]
        rt = report["runtime_seconds"]
        print(
            f"M5 SMOKE OK: image={report['smoke_image_id']} "
            f"rows={report['total_condition_rows']}/{report['expected_condition_rows']} "
            f"device={report['provenance']['device']} "
            f"max_abs_logit_diff={parity['max_abs_logit_diff']:.3e} "
            f"(tol={parity['tolerance']:.1e}) "
            f"pred_match={parity['all_pred_grades_match']} "
            f"time={rt['total']:.2f}s (proj_403={rt['projected_403_images_minutes_linear']:.1f}m) "
            f"peak_heap={mem['python_tracemalloc_peak_mib']:.2f} MiB "
            f"ru_maxrss={mem['process_ru_maxrss_mib']:.2f} MiB",
            flush=True,
        )
    else:
        print(
            f"M5 FULL COMPLETE: images={report['image_count_evaluated']} "
            f"rows={report['total_condition_rows']} "
            f"parity_passed={report['clean_m3_oof_parity']['passed']} "
            f"time={report['runtime_seconds']['total']:.2f}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
