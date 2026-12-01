#!/usr/bin/env python3
"""Generate M8 preflight readiness report without unlocking or reading any test partition."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import check_disk  # noqa: E402
from retinagate.results import (  # noqa: E402
    current_git_sha,
    sha256_file,
    update_results_manifest,
)


def main() -> int:
    ok_disk, disk_stats = check_disk.check_disk(REPO_ROOT, required_gib=0.05, min_free_gib=1.5)
    if not ok_disk:
        print("ABORT: Insufficient free disk space (< 1.5 GiB).", file=sys.stderr)
        return 1

    policy_path = REPO_ROOT / "configs" / "m6_frozen_policy.json"
    preprocess_path = REPO_ROOT / "configs" / "preprocess_spec.json"
    exclusion_path = REPO_ROOT / "configs" / "idrid_exclusion_manifest.json"
    folds_path = REPO_ROOT / "configs" / "cv_folds_403_seed2026.json"

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    exclusion = json.loads(exclusion_path.read_text(encoding="utf-8"))

    ckpt_rel = str(policy["model"]["selected_checkpoint_path"])
    ckpt_path = REPO_ROOT / ckpt_rel
    ckpt_sha = sha256_file(ckpt_path)
    if ckpt_sha != str(policy["model"]["selected_checkpoint_sha256"]):
        raise AssertionError("Selected checkpoint SHA mismatch vs. frozen policy.")

    onnx_path = REPO_ROOT / "artifacts" / "m7_final" / "retinagate_exp_b_fold3_fp32.onnx"
    onnx_sha = sha256_file(onnx_path)

    m6_rep = json.loads(
        (REPO_ROOT / "results" / "m6_calibration_selective_report.json").read_text()
    )
    m7_onnx = json.loads((REPO_ROOT / "results" / "m7_onnx_report.json").read_text())
    m7_exp = json.loads((REPO_ROOT / "results" / "m7_explainability_report.json").read_text())
    m7_e2e = json.loads((REPO_ROOT / "results" / "m7_browser_e2e_report.json").read_text())

    if m7_onnx["artifact"]["onnx_sha256"] != onnx_sha:
        raise AssertionError("ONNX binary SHA mismatch vs. results/m7_onnx_report.json.")

    gates = {
        "m6_complete": bool(
            m6_rep.get("milestone") == "M6"
            and policy.get("conformal_prediction", {}).get("status") == "NOT_RUN"
            and policy.get("provenance", {}).get("test_partition_accessed") is False
            and (REPO_ROOT / m6_rep["artifacts"]["m6_oof_predictions_csv"]).exists()
            and (REPO_ROOT / m6_rep["artifacts"]["m6_quality_corruption_probe_csv"]).exists()
        ),
        "m7_onnx_export_passed": bool(
            m7_onnx.get("test_partition_accessed") is False
            and m7_onnx["artifact"]["fits_25mib_limit"] is True
            and all(p["passed"] for p in m7_onnx["python_parity_probes"].values())
            and m7_onnx["negative_control"]["exceeds_browser_tolerance"] is True
        ),
        "m7_explainability_passed": bool(
            m7_exp.get("test_partition_accessed") is False
            and m7_exp["parameter_randomisation_sanity_check"]["sanity_check_passed"] is True
            and len(m7_exp["development_gallery"]) == 8
        ),
        "m7_browser_e2e_passed": bool(
            m7_e2e.get("e2e_passed") is True
            and m7_e2e["privacy_and_security"]["external_requests"] == 0
            and m7_e2e["privacy_and_security"]["storage_persistence"]
            == {"localStorageLength": 0, "sessionStorageLength": 0, "indexedDbCount": 0}
            and m7_e2e["offline_reload"]["passed"] is True
            and m7_e2e["browser_python_parity_audit"]["allProbesPassed"] is True
            and m7_e2e["browser_python_parity_audit"]["negativeControl"][
                "negativeControlFailedParity"
            ]
            is True
        ),
    }

    if not all(gates.values()):
        raise AssertionError(f"M8 preflight gates incomplete: {gates}")

    git_sha = current_git_sha(REPO_ROOT)
    st = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    )
    dirty = bool(st.stdout.strip())

    eff_counts = exclusion["effective_counts"]
    prim_n = int(eff_counts["primary_test_n"])
    sens_n = int(eff_counts["secondary_official_test_n"])
    policy_sha = sha256_file(policy_path)
    prep_sha = sha256_file(preprocess_path)
    folds_sha = sha256_file(folds_path)
    excl_sha = sha256_file(exclusion_path)
    temp_t = float(policy["calibration"]["frozen_temperature_T"])
    unc_tau = float(policy["selective_prediction"]["frozen_threshold_nested_median"])
    conformal_st = policy["conformal_prediction"]["status"]

    preflight: dict[str, Any] = {
        "schema_version": 1,
        "milestone": "M8_PREFLIGHT_ONLY",
        "approval_status": "LOCKED_AWAITING_USER_EXPLICIT_APPROVAL",
        "required_unlock_phrase": "APPROVE M8 TEST UNLOCK",
        "test_partition_accessed": False,
        "git_state": {
            "head_sha": git_sha,
            "working_tree_dirty": dirty,
            "note": (
                "Preflight reflects base M5 commit HEAD c0f49f3 plus uncommitted M6/M7 edits "
                "(working_tree_dirty=true). After local M6/M7 commits, re-run "
                "prepare_m8_preflight.py to bind M8 preflight to the final clean Git SHA."
            ),
        },
        "disk_check": disk_stats,
        "frozen_model": {
            "selected_checkpoint_path": ckpt_rel,
            "selected_checkpoint_sha256": ckpt_sha,
            "selected_checkpoint_fold": int(policy["model"]["selected_checkpoint_fold"]),
            "retrained_on_all_403": False,
            "onnx_path": "artifacts/m7_final/retinagate_exp_b_fold3_fp32.onnx",
            "onnx_sha256": onnx_sha,
            "onnx_size_bytes": onnx_path.stat().st_size,
            "onnx_opset_version": 18,
        },
        "frozen_configs": {
            "m6_frozen_policy": {
                "path": "configs/m6_frozen_policy.json",
                "sha256": policy_sha,
                "temperature_T": temp_t,
                "primary_uncertainty_score": policy["selective_prediction"]["primary_score"],
                "uncertainty_threshold": unc_tau,
                "conformal_status": conformal_st,
            },
            "preprocess_spec": {
                "path": "configs/preprocess_spec.json",
                "sha256": prep_sha,
            },
            "cv_folds": {
                "path": "configs/cv_folds_403_seed2026.json",
                "sha256": folds_sha,
            },
        },
        "dataset_and_partition_counts": {
            "manifest_path": "configs/idrid_exclusion_manifest.json",
            "manifest_sha256": excl_sha,
            "counts_source": (
                "configs/idrid_exclusion_manifest.json (M1 frozen manifest; test images untouched)"
            ),
            "effective_train_n": int(eff_counts["train_n"]),
            "excluded_train_n": int(eff_counts["excluded_train_n"]),
            "primary_test_n": prim_n,
            "official_test_sensitivity_n": sens_n,
            "within_test_exact_duplicate_count": int(
                exclusion["original_counts"]["within_test_exact_duplicate_count"]
            ),
        },
        "gate_verification": gates,
        "planned_one_time_execution": {
            "script": (
                "scripts/evaluate_test.py (to be implemented & locked only after "
                "APPROVE M8 TEST UNLOCK)"
            ),
            "command": (
                "PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python scripts/evaluate_test.py "
                "--unlock-phrase 'APPROVE M8 TEST UNLOCK' "
                "--policy configs/m6_frozen_policy.json "
                "--onnx artifacts/m7_final/retinagate_exp_b_fold3_fp32.onnx "
                "--primary-partition primary_test "
                "--sensitivity-partition official_test_sensitivity "
                "--seed 2026"
            ),
            "execution_lock_policy": [
                "Refuse execution if --unlock-phrase does not match 'APPROVE M8 TEST UNLOCK'.",
                "Refuse execution if git working tree is dirty before M8 unlock commit.",
                (
                    "Verify SHA-256 of frozen checkpoint, FP32 ONNX, m6_frozen_policy.json, "
                    "preprocess_spec.json, and idrid_exclusion_manifest.json before test reads."
                ),
                (
                    "Verify M7 ONNX vs. PyTorch parity check prior to scoring N=102 "
                    "primary_test and N=103 official_test_sensitivity."
                ),
                (
                    "Write atomic one-execution lock marker (results/m8_test_lock.json) after test "
                    "evaluation and forbid duplicate test reruns or threshold retuning."
                ),
                (
                    "Evaluate frozen model once on clean primary_test (102), "
                    "official_test_sensitivity (103), and registered corruption slice."
                ),
            ],
        },
    }

    out_json = REPO_ROOT / "results" / "m8_preflight_report.json"
    out_json.write_text(json.dumps(preflight, indent=2) + "\n", encoding="utf-8")

    md = (
        "# RetinaGate M8 Test Evaluation Preflight (LOCKED)\n\n"
        f"> **STOP GATE ACTIVE:** Neither locked test partition (`primary_test`: `{prim_n}`, "
        f"`official_test_sensitivity`: `{sens_n}`) has been unlocked, read from image/CSV labels, "
        "or evaluated (`test_partition_accessed: false`). Test execution requires explicit user "
        "authorization typing exact **`APPROVE M8 TEST UNLOCK`**.\n\n"
        "---\n\n"
        "## 1. Repository, Disk & Artifact Checksums\n\n"
        f"- **Git `HEAD` SHA at preflight:** `{git_sha}` (`working_tree_dirty: {dirty}` "
        "— pending final M6/M7/M8-preflight commit before unlock).\n"
        f"- **Free disk space:** `{disk_stats['free_gib']:.2f} GiB` (`>= 1.50 GiB` policy floor).\n"
        f"- **Selected Model Checkpoint:** `{ckpt_rel}`\n"
        f"  - SHA-256: `{ckpt_sha}` (`fold=3`, `retrained_on_all_403=false`)\n"
        "- **Final FP32 ONNX Export:** `artifacts/m7_final/retinagate_exp_b_fold3_fp32.onnx` "
        f"(`{onnx_path.stat().st_size}` bytes, opset `18`)\n"
        f"  - SHA-256: `{onnx_sha}`\n"
        "- **Frozen Decision Policy:** `configs/m6_frozen_policy.json`\n"
        f"  - SHA-256: `{policy_sha}`\n"
        f"  - Temperature `T`: `{temp_t}`\n"
        f"  - Primary score: `{policy['selective_prediction']['primary_score']}` "
        f"(`tau = {unc_tau}`)\n"
        f"  - Conformal status: `{conformal_st}`\n"
        f"- **Preprocessing Spec:** `configs/preprocess_spec.json` (`sha256 = {prep_sha}`)\n"
        "- **Dataset Exclusion Manifest:** `configs/idrid_exclusion_manifest.json` "
        f"(`sha256 = {excl_sha}`)\n"
        f"  - Effective train: `{eff_counts['train_n']}` (`{eff_counts['excluded_train_n']}` "
        "excluded per M1 visual overlap inspection)\n"
        f"  - Locked `primary_test`: `{prim_n}`\n"
        f"  - Locked `official_test_sensitivity`: `{sens_n}`\n\n"
        "## 2. M6 & M7 Gate Readiness\n\n"
        f"- `m6_complete`: `{gates['m6_complete']}`\n"
        f"- `m7_onnx_export_passed`: `{gates['m7_onnx_export_passed']}`\n"
        f"- `m7_explainability_passed`: `{gates['m7_explainability_passed']}`\n"
        f"- `m7_browser_e2e_passed`: `{gates['m7_browser_e2e_passed']}`\n\n"
        "## 3. Planned One-Time M8 Command & Lock Rules\n\n"
        "```bash\n"
        f"{preflight['planned_one_time_execution']['command']}\n"
        "```\n\n"
        "1. Require explicit exact user phrase `APPROVE M8 TEST UNLOCK` and a clean Git tree.\n"
        "2. Re-verify SHA-256 checksums of the checkpoint, FP32 ONNX binary, policy, preprocess "
        "spec, and exclusion manifest.\n"
        f"3. Evaluate `primary_test` (`N = {prim_n}`, clean + controlled corruptions) and "
        f"`official_test_sensitivity` (`N = {sens_n}`, clean) **exactly once**.\n"
        "4. Record a fail-closed one-shot lock (`results/m8_test_lock.json`) preventing repeated "
        "test runs.\n"
    )
    out_md = REPO_ROOT / "docs" / "M8_PREFLIGHT.md"
    out_md.write_text(md, encoding="utf-8")

    update_results_manifest(
        manifest_path=REPO_ROOT / "results" / "results_manifest.json",
        run_id="m8_preflight_locked",
        repo_root=REPO_ROOT,
        config_hash=policy_sha,
        data_manifest_hash=excl_sha,
        seeds=[2026],
        artifacts=[
            {"path": "results/m8_preflight_report.json", "sha256": sha256_file(out_json)},
            {"path": "docs/M8_PREFLIGHT.md", "sha256": sha256_file(out_md)},
        ],
        notes=(
            "M8 preflight readiness report only; locked test partitions untouched "
            "(test_partition_accessed=false)."
        ),
    )
    print(f"M8 preflight OK: test_partition_accessed=False gates={gates}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
