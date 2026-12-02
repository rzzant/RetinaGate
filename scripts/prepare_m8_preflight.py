#!/usr/bin/env python3
"""Read-only M8 preflight verifier (never modifies tracked files or touches test data)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from retinagate.evaluation import (  # noqa: E402
    FROZEN_ARTIFACT_PATHS,
    PINNED_FROZEN_SHA256,
    REQUIRED_UNLOCK_PHRASE,
    M8PreflightRefusalError,
    verify_m8_preflight,
)


def _validate_runtime_report_path(repo_root: Path, raw_target: str) -> Path:
    """Resolve and validate that an optional runtime report target is inside repo,
    untracked in Git, and matched by gitignore rules.
    """
    root_resolved = repo_root.resolve()
    candidate = Path(raw_target)
    if not candidate.is_absolute():
        candidate = root_resolved / candidate
    out_resolved = candidate.resolve()

    try:
        rel = out_resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise M8PreflightRefusalError(
            f"REFUSED: runtime report path {out_resolved} escapes REPO_ROOT {root_resolved}."
        ) from exc

    rel_posix = rel.as_posix()
    if rel_posix in ("", ".") or out_resolved.is_dir():
        raise M8PreflightRefusalError(
            f"REFUSED: invalid runtime report target path {out_resolved}."
        )

    tracked = subprocess.run(
        ["git", "-C", str(root_resolved), "ls-files", "--error-unmatch", "--", rel_posix],
        capture_output=True,
        text=True,
    )
    if tracked.returncode == 0:
        raise M8PreflightRefusalError(
            f"REFUSED: {rel_posix} is Git-tracked; preflight cannot overwrite tracked files."
        )

    ignored = subprocess.run(
        ["git", "-C", str(root_resolved), "check-ignore", "--quiet", "--", rel_posix],
        capture_output=True,
        text=True,
    )
    if ignored.returncode != 0:
        raise M8PreflightRefusalError(
            f"REFUSED: {rel_posix} is not gitignored. Pass a gitignored runtime path inside repo."
        )

    return out_resolved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only M8 preflight check (zero tracked file mutations)."
    )
    parser.add_argument(
        "--require-clean-tree",
        action="store_true",
        help="Fail with nonzero exit if Git working tree has uncommitted changes.",
    )
    parser.add_argument(
        "--skip-live-parity",
        action="store_true",
        help="Skip live ONNX CPU parity check during quick read-only hash check.",
    )
    parser.add_argument(
        "--write-runtime-report",
        default=None,
        help="Optional gitignored runtime output path inside REPO_ROOT (refuses tracked paths).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        out_p: Path | None = None
        if args.write_runtime_report is not None:
            out_p = _validate_runtime_report_path(REPO_ROOT, str(args.write_runtime_report))

        state = verify_m8_preflight(
            repo_root=REPO_ROOT,
            require_unlock_phrase=False,
            require_clean_git=args.require_clean_tree,
            lock_rel="results/m8_test_lock.json",
            verify_live_onnx_parity=not args.skip_live_parity,
        )
    except M8PreflightRefusalError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    excl = json.loads((REPO_ROOT / FROZEN_ARTIFACT_PATHS["exclusion_manifest"]).read_text())
    eff = excl["effective_counts"]
    pol = state["policy"]
    output: dict[str, Any] = {
        "schema_version": 1,
        "mode": "read_only_preflight",
        "approval_status": "LOCKED_AWAITING_USER_EXPLICIT_APPROVAL",
        "required_unlock_phrase": REQUIRED_UNLOCK_PHRASE,
        "test_partition_accessed": False,
        "git_sha": state["git_sha"],
        "working_tree_dirty": state["working_tree_dirty"],
        "disk_check": state["disk_stats"],
        "pinned_hashes": PINNED_FROZEN_SHA256,
        "verified_hashes": state["hashes"],
        "all_six_hashes_match": state["hashes"] == PINNED_FROZEN_SHA256,
        "frozen_policy_summary": {
            "selected_checkpoint_path": pol["model"]["selected_checkpoint_path"],
            "selected_checkpoint_fold": pol["model"]["selected_checkpoint_fold"],
            "temperature_T": pol["calibration"]["frozen_temperature_T"],
            "primary_uncertainty_score": pol["selective_prediction"]["primary_score"],
            "uncertainty_threshold": pol["selective_prediction"]["frozen_threshold_nested_median"],
            "conformal_status": pol["conformal_prediction"]["status"],
        },
        "dataset_counts_from_manifest": {
            "effective_train_n": int(eff["train_n"]),
            "primary_test_n": int(eff["primary_test_n"]),
            "official_test_sensitivity_n": int(eff["secondary_official_test_n"]),
        },
        "lock_status": state["lock_status"],
        "reports_verified": state["reports_verified"],
    }

    if out_p is not None:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
