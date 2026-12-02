#!/usr/bin/env python3
"""Fail-closed one-time M8 test-partition evaluation entrypoint.

Strict single-shot security model:
- Runs all M8 preflight checks at startup (unlock phrase, clean Git working tree,
  free disk >= 1.50 GiB, all 6 independently pinned SHA-256 hashes, independent M6/M7
  report checks, live PyTorch-vs-ONNX CPU parity <= 5e-5, and absent lock check).
- Acquires `results/m8_test_lock.json` via exclusive create-if-absent `O_CREAT | O_EXCL`.
- No `--resume` or `--rerun` bypass flags exist; any pre-existing lock fails closed.
- Only touches `primary_test` (102) and `official_test_sensitivity` (103) AFTER
  exclusive lock acquisition succeeds.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from retinagate.data import IDRiDAdapter  # noqa: E402
from retinagate.evaluation import (  # noqa: E402
    FROZEN_ARTIFACT_PATHS,
    M8PreflightRefusalError,
    acquire_m8_lock_exclusive,
    finalize_m8_lock,
    run_m8_evaluation_pipeline,
    verify_dataset_structure_metadata_only,
    verify_m8_preflight,
)

DEFAULT_DATASET_ROOT = "data/raw/idrid"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Locked one-time M8 test partition evaluator.")
    parser.add_argument("--unlock-phrase", default="", help="Must equal 'APPROVE M8 TEST UNLOCK'.")
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--lock-file", default="results/m8_test_lock.json")
    parser.add_argument("--out-report", default="results/m8/m8_test_report.json")
    parser.add_argument("--out-predictions-csv", default="results/m8/m8_test_predictions.csv")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        preflight = verify_m8_preflight(
            repo_root=REPO_ROOT,
            unlock_phrase=args.unlock_phrase,
            require_unlock_phrase=True,
            require_clean_git=True,
            lock_rel=args.lock_file,
            verify_live_onnx_parity=True,
        )
        verify_dataset_structure_metadata_only(REPO_ROOT / args.dataset_root)
    except M8PreflightRefusalError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    lock_path = REPO_ROOT / args.lock_file
    try:
        lock_payload = acquire_m8_lock_exclusive(
            lock_path=lock_path,
            preflight_state=preflight,
            command=" ".join(sys.argv),
        )
    except M8PreflightRefusalError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    try:
        adapter = IDRiDAdapter(
            dataset_root=REPO_ROOT / args.dataset_root,
            exclusion_manifest_path=REPO_ROOT / FROZEN_ARTIFACT_PATHS["exclusion_manifest"],
        )
        dev_records = adapter.load_partition("effective_train")
        primary_records = adapter.load_partition("primary_test")
        sensitivity_records = adapter.load_partition("official_test_sensitivity")

        if len(primary_records) != 102 or len(sensitivity_records) != 103:
            raise AssertionError(
                f"Unexpected test partition sizes: primary={len(primary_records)}, "
                f"sensitivity={len(sensitivity_records)}"
            )

        device = (
            torch.device("mps")
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
            else torch.device("cpu")
        )
        run_m8_evaluation_pipeline(
            primary_records=primary_records,
            sensitivity_records=sensitivity_records,
            dev_records=dev_records,
            checkpoint_path=REPO_ROOT / FROZEN_ARTIFACT_PATHS["checkpoint"],
            onnx_path=REPO_ROOT / FROZEN_ARTIFACT_PATHS["onnx"],
            preprocess_spec_path=REPO_ROOT / FROZEN_ARTIFACT_PATHS["preprocess_spec"],
            policy_path=REPO_ROOT / FROZEN_ARTIFACT_PATHS["m6_policy"],
            out_report_path=REPO_ROOT / args.out_report,
            out_predictions_csv=REPO_ROOT / args.out_predictions_csv,
            git_sha=preflight["git_sha"],
            hashes=preflight["hashes"],
            is_real_locked_test=True,
            include_corruptions=True,
            bootstrap_resamples=args.bootstrap_resamples,
            seed=args.seed,
            batch_size=args.batch_size,
            device=device,
        )
    except BaseException as exc:
        finalize_m8_lock(lock_path, lock_payload, status="INTERRUPTED", error=repr(exc))
        print(f"M8 INTERRUPTED (lock preserved): {exc}", file=sys.stderr)
        return 1

    finalize_m8_lock(lock_path, lock_payload, status="COMPLETED", error=None)
    print(f"M8 COMPLETED cleanly under lock {lock_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
