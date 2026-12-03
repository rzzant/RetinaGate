"""Comprehensive unit, concurrency, hash, report, and synthetic pipeline tests for M8."""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest

from retinagate.data import DatasetRecord
from retinagate.evaluation import (
    FROZEN_ARTIFACT_PATHS,
    PINNED_FROZEN_SHA256,
    M8PreflightRefusalError,
    acquire_m8_lock_exclusive,
    atomic_write_json,
    finalize_m8_lock,
    run_m8_evaluation_pipeline,
    sanitize_m8_referable_metrics,
    summarize_partition_predictions,
    verify_dataset_structure_metadata_only,
    verify_m6_m7_reports_independent,
    verify_m8_preflight,
    verify_six_pinned_hashes,
)
from retinagate.results import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import evaluate_test  # noqa: E402
import prepare_m8_preflight  # noqa: E402


def _concurrent_lock_worker(lock_path_str: str, barrier: Any, out_queue: Any) -> None:
    """Spawned process attempting exclusive O_CREAT | O_EXCL lock acquisition."""
    barrier.wait(timeout=10)
    state = {"git_sha": "concurrent_sha", "hashes": {"onnx": "123"}}
    try:
        acquire_m8_lock_exclusive(Path(lock_path_str), state, command="worker")
        out_queue.put("ACQUIRED")
    except M8PreflightRefusalError:
        out_queue.put("REFUSED")


def _stage_mock_repo_with_valid_hashes(tmp_path: Path) -> dict[str, str]:
    """Create minimal fake repo in tmp_path with 6 valid hashed files and valid M6/M7 reports."""
    subprocess.run(["git", "-C", str(tmp_path), "init"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.email", "test@example.com"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.name", "Test"],
        check=True,
        capture_output=True,
    )

    artifacts = {
        "checkpoint": b"fake-ckpt-bytes",
        "onnx": b"fake-onnx-bytes",
        "preprocess_spec": b'{"target_size": 512}',
        "cv_folds": b'{"folds": [0,1,2,3,4]}',
        "exclusion_manifest": json.dumps(
            {
                "effective_counts": {
                    "train_n": 403,
                    "primary_test_n": 102,
                    "secondary_official_test_n": 103,
                }
            }
        ).encode("utf-8"),
    }
    hashes: dict[str, str] = {}
    for key, payload in artifacts.items():
        dst = tmp_path / FROZEN_ARTIFACT_PATHS[key]
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(payload)
        hashes[key] = sha256_file(dst)

    res_dir = tmp_path / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    m6_rep_path = res_dir / "m6_calibration_selective_report.json"
    m6_rep = {
        "milestone": "M6",
        "provenance": {
            "cv_folds_sha256": hashes["cv_folds"],
            "preprocess_spec_sha256": hashes["preprocess_spec"],
        },
    }
    m6_rep_path.write_text(json.dumps(m6_rep), encoding="utf-8")

    # 403 train OOF rows + 4080 train quality probe rows
    oof_lines = ["canonical_id,fold"] + [f"train/IDRiD_{i:03d},{i % 5}" for i in range(403)]
    (res_dir / "m6_oof_predictions.csv").write_text("\n".join(oof_lines) + "\n", encoding="utf-8")
    probe_lines = ["canonical_id,condition"] + [f"train/IDRiD_{i % 80:03d},c" for i in range(4080)]
    (res_dir / "m6_quality_corruption_probe.csv").write_text(
        "\n".join(probe_lines) + "\n", encoding="utf-8"
    )

    policy = {
        "model": {
            "selected_checkpoint_path": "artifacts/m3_exp_b/fold_3_best.pt",
            "selected_checkpoint_fold": 3,
            "selected_checkpoint_sha256": hashes["checkpoint"],
        },
        "calibration": {"frozen_temperature_T": 1.1346},
        "selective_prediction": {
            "primary_score": "referable_boundary",
            "frozen_threshold_nested_median": 0.3143,
        },
        "preprocessing": {"preprocess_spec_sha256": hashes["preprocess_spec"]},
        "conformal_prediction": {"status": "NOT_RUN"},
        "provenance": {
            "test_partition_accessed": False,
            "cv_folds_sha256": hashes["cv_folds"],
            "m6_report_sha256": sha256_file(m6_rep_path),
        },
    }
    pol_path = tmp_path / FROZEN_ARTIFACT_PATHS["m6_policy"]
    pol_path.parent.mkdir(parents=True, exist_ok=True)
    pol_path.write_text(json.dumps(policy), encoding="utf-8")
    hashes["m6_policy"] = sha256_file(pol_path)

    m7_onnx = {
        "test_partition_accessed": False,
        "checkpoint": {"sha256": hashes["checkpoint"]},
        "artifact": {"onnx_sha256": hashes["onnx"], "fits_25mib_limit": True},
        "python_parity_probes": {
            "dev_g0": {
                "canonical_id": "train/IDRiD_001",
                "passed": True,
                "max_abs_logit_diff": 1e-5,
            },
            "dev_g2": {
                "canonical_id": "train/IDRiD_002",
                "passed": True,
                "max_abs_logit_diff": 1e-5,
            },
            "dev_g4": {
                "canonical_id": "train/IDRiD_003",
                "passed": True,
                "max_abs_logit_diff": 1e-5,
            },
            "synthetic_noise": {
                "canonical_id": None,
                "passed": True,
                "max_abs_logit_diff": 1e-5,
            },
        },
        "negative_control": {"exceeds_browser_tolerance": True},
    }
    (res_dir / "m7_onnx_report.json").write_text(json.dumps(m7_onnx), encoding="utf-8")

    m7_exp = {
        "test_partition_accessed": False,
        "checkpoint_sha256": hashes["checkpoint"],
        "onnx_sha256": hashes["onnx"],
        "parameter_randomisation_sanity_check": {
            "sanity_check_passed": True,
            "full_network_randomised": {"mean_abs_pearson_r": 0.1},
        },
        "development_gallery": [{"canonical_id": f"train/IDRiD_{i}"} for i in range(8)],
    }
    (res_dir / "m7_explainability_report.json").write_text(json.dumps(m7_exp), encoding="utf-8")

    m7_e2e = {
        "e2e_passed": True,
        "privacy_and_security": {
            "external_requests": 0,
            "non_get_requests": 0,
            "storage_persistence": {
                "localStorageLength": 0,
                "sessionStorageLength": 0,
                "indexedDbCount": 0,
            },
        },
        "offline_reload": {"passed": True},
        "browser_python_parity_audit": {
            "allProbesPassed": True,
            "probes": {"dev_g0": {"strictLogit1e4Passed": True}},
            "negativeControl": {"negativeControlFailedParity": True},
        },
    }
    (res_dir / "m7_browser_e2e_report.json").write_text(json.dumps(m7_e2e), encoding="utf-8")

    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "commit", "-m", "init mock repo"],
        check=True,
        capture_output=True,
    )
    return hashes


def test_exclusive_lock_acquisition_and_all_states_fail_closed(tmp_path: Path) -> None:
    lock_path = tmp_path / "results" / "m8_test_lock.json"
    state = {"git_sha": "deadbeef", "hashes": {"onnx": "abc"}}

    acquired = acquire_m8_lock_exclusive(lock_path, state, command="eval")
    assert acquired["status"] == "RUNNING"
    assert lock_path.exists()

    # Subsequent RUNNING acquisition must fail closed and never reset
    with pytest.raises(M8PreflightRefusalError, match="RUNNING"):
        acquire_m8_lock_exclusive(lock_path, state, command="eval2")

    # COMPLETED fails closed
    finalize_m8_lock(lock_path, acquired, status="COMPLETED")
    with pytest.raises(M8PreflightRefusalError, match="COMPLETED"):
        acquire_m8_lock_exclusive(lock_path, state, command="eval3")

    # INTERRUPTED fails closed and retains error
    finalize_m8_lock(lock_path, acquired, status="INTERRUPTED", error="KeyboardInterrupt()")
    with pytest.raises(M8PreflightRefusalError, match="INTERRUPTED"):
        acquire_m8_lock_exclusive(lock_path, state, command="eval4")

    # CORRUPT (empty), truncated JSON, non-dict JSON, and UNKNOWN status fail closed
    for raw_payload, tag in [
        ("", "CORRUPT"),
        ('{"status": "RUNN', "CORRUPT"),
        ("[1, 2, 3]", "CORRUPT"),
        ('{"status": "STALE_UNKNOWN"}', "UNKNOWN"),
    ]:
        bad_lock = tmp_path / "results" / f"bad_{tag}_{len(raw_payload)}.lock"
        bad_lock.parent.mkdir(parents=True, exist_ok=True)
        bad_lock.write_text(raw_payload, encoding="utf-8")
        with pytest.raises(M8PreflightRefusalError, match=tag):
            acquire_m8_lock_exclusive(bad_lock, state, command="eval_bad")
        assert bad_lock.read_text(encoding="utf-8") == raw_payload


def test_concurrent_lock_acquisition_across_independent_processes(tmp_path: Path) -> None:
    lock_path = tmp_path / "concurrent_m8.lock"
    ctx = multiprocessing.get_context("spawn")
    n_workers = 4
    barrier = ctx.Barrier(n_workers)
    queue: Any = ctx.Queue()
    procs = [
        ctx.Process(target=_concurrent_lock_worker, args=(str(lock_path), barrier, queue))
        for _ in range(n_workers)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=20)
        assert p.exitcode == 0

    outcomes = [queue.get(timeout=5) for _ in range(n_workers)]
    assert outcomes.count("ACQUIRED") == 1
    assert outcomes.count("REFUSED") == n_workers - 1


def test_partial_lock_write_never_resets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_path = tmp_path / "partial.lock"
    state = {"git_sha": "abc", "hashes": {"onnx": "xyz"}}
    real_write = os.write

    def _boom_write(fd: int, data: Any) -> int:
        real_write(fd, b'{"status": "RUN')
        raise OSError("simulated crash mid-write")

    monkeypatch.setattr(os, "write", _boom_write)
    with pytest.raises(OSError, match="simulated crash"):
        acquire_m8_lock_exclusive(lock_path, state, command="crash")
    monkeypatch.undo()

    # Partial lock must remain on disk and block all subsequent runs
    assert lock_path.exists()
    with pytest.raises(M8PreflightRefusalError, match="CORRUPT"):
        acquire_m8_lock_exclusive(lock_path, state, command="retry")


def test_preflight_refuses_wrong_phrase_dirty_tree_and_low_disk(tmp_path: Path) -> None:
    hashes = _stage_mock_repo_with_valid_hashes(tmp_path)

    with pytest.raises(M8PreflightRefusalError, match="APPROVE M8 TEST UNLOCK"):
        verify_m8_preflight(
            repo_root=tmp_path,
            unlock_phrase="wrong phrase",
            verify_live_onnx_parity=False,
            pinned_hashes=hashes,
        )

    # Dirty tree refusal
    (tmp_path / "untracked.txt").write_text("dirty\n", encoding="utf-8")
    with pytest.raises(M8PreflightRefusalError, match="dirty"):
        verify_m8_preflight(
            repo_root=tmp_path,
            unlock_phrase="APPROVE M8 TEST UNLOCK",
            verify_live_onnx_parity=False,
            pinned_hashes=hashes,
        )
    (tmp_path / "untracked.txt").unlink()

    # Low disk refusal
    with pytest.raises(M8PreflightRefusalError, match="disk"):
        verify_m8_preflight(
            repo_root=tmp_path,
            unlock_phrase="APPROVE M8 TEST UNLOCK",
            verify_live_onnx_parity=False,
            pinned_hashes=hashes,
            min_free_disk_gib=999999.0,
        )


@pytest.mark.parametrize("tamper_key", list(FROZEN_ARTIFACT_PATHS.keys()))
def test_each_frozen_hash_mismatch_refuses(tmp_path: Path, tamper_key: str) -> None:
    hashes = _stage_mock_repo_with_valid_hashes(tmp_path)
    target = tmp_path / FROZEN_ARTIFACT_PATHS[tamper_key]
    target.write_bytes(target.read_bytes() + b"-tampered")

    with pytest.raises(M8PreflightRefusalError, match=tamper_key):
        verify_six_pinned_hashes(tmp_path, pinned_hashes=hashes)


def test_missing_or_invalid_m6_m7_reports_refuse(tmp_path: Path) -> None:
    hashes = _stage_mock_repo_with_valid_hashes(tmp_path)

    # Corrupt probe CSV containing a test/ ID
    probe_csv = tmp_path / "results" / "m6_quality_corruption_probe.csv"
    orig_probe = probe_csv.read_text(encoding="utf-8")
    probe_csv.write_text(
        orig_probe.replace("train/IDRiD_000", "test/IDRiD_001", 1), encoding="utf-8"
    )
    with pytest.raises(M8PreflightRefusalError, match="m6_quality_corruption_probe"):
        verify_m6_m7_reports_independent(tmp_path, hashes)
    probe_csv.write_text(orig_probe, encoding="utf-8")

    # External request violation in browser E2E report
    e2e_path = tmp_path / "results" / "m7_browser_e2e_report.json"
    orig_e2e = e2e_path.read_text(encoding="utf-8")
    bad_e2e = json.loads(orig_e2e)
    bad_e2e["privacy_and_security"]["external_requests"] = 1
    e2e_path.write_text(json.dumps(bad_e2e), encoding="utf-8")
    with pytest.raises(M8PreflightRefusalError, match="network"):
        verify_m6_m7_reports_independent(tmp_path, hashes)
    e2e_path.write_text(orig_e2e, encoding="utf-8")

    # Missing report
    (tmp_path / "results" / "m7_onnx_report.json").unlink()
    with pytest.raises(M8PreflightRefusalError, match="m7_onnx_report"):
        verify_m6_m7_reports_independent(tmp_path, hashes)


def test_atomic_write_failure_leaves_no_partial_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "report.json"
    target.write_text('{"intact": true}\n', encoding="utf-8")

    def _fail_replace(src: Path, dst: Path) -> None:
        raise OSError("disk full during replace")

    monkeypatch.setattr(os, "replace", _fail_replace)
    with pytest.raises(OSError, match="disk full"):
        atomic_write_json(target, {"intact": False})
    monkeypatch.undo()

    assert json.loads(target.read_text(encoding="utf-8")) == {"intact": True}
    assert list(tmp_path.glob("*.tmp.*")) == []


def test_real_pinned_hashes_and_read_only_preflight_leave_tree_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import retinagate.evaluation.m8_eval as m8_eval_mod

    missing_frozen = [
        rel_path
        for rel_path in FROZEN_ARTIFACT_PATHS.values()
        if not (REPO_ROOT / rel_path).exists()
    ]
    if missing_frozen:
        pytest.skip("Local frozen M1-M7 artifacts not present: " + ", ".join(missing_frozen))

    actual = verify_six_pinned_hashes(REPO_ROOT, pinned_hashes=PINNED_FROZEN_SHA256)
    assert actual == PINNED_FROZEN_SHA256
    verify_m6_m7_reports_independent(REPO_ROOT, actual)

    # Isolate preflight CLI execution inside a temporary repo + temporary results directory
    # so the completed real M8 lock and working tree are never modified or bypassed.
    mock_repo = tmp_path / "mock_repo"
    mock_repo.mkdir(parents=True, exist_ok=True)
    mock_hashes = _stage_mock_repo_with_valid_hashes(mock_repo)
    (mock_repo / ".gitignore").write_text("/artifacts/\n", encoding="utf-8")
    (mock_repo / "README.md").write_text("# Mock README\n", encoding="utf-8")
    (mock_repo / "DEPLOY.md").write_text("# Mock DEPLOY\n", encoding="utf-8")
    (mock_repo / "results" / "results_manifest.json").write_text(
        '{"manifest": 1}\n', encoding="utf-8"
    )
    subprocess.run(["git", "-C", str(mock_repo), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(mock_repo), "commit", "-m", "add tracked docs and gitignore"],
        check=True,
        capture_output=True,
    )

    monkeypatch.setattr(prepare_m8_preflight, "REPO_ROOT", mock_repo)
    monkeypatch.setattr(prepare_m8_preflight, "PINNED_FROZEN_SHA256", mock_hashes)
    monkeypatch.setattr(m8_eval_mod, "PINNED_FROZEN_SHA256", mock_hashes)

    # Record pre-run git status and exact bytes of tracked files in isolated repo
    st_before = subprocess.run(
        ["git", "-C", str(mock_repo), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    tracked_targets = ["README.md", "DEPLOY.md", "results/results_manifest.json"]
    bytes_before = {rel: (mock_repo / rel).read_bytes() for rel in tracked_targets}

    # 1. Default invocation stays strictly read-only
    rc = prepare_m8_preflight.main(["--skip-live-parity"])
    assert rc == 0
    st_after = subprocess.run(
        ["git", "-C", str(mock_repo), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert st_after == st_before

    # 2. Writes to ANY tracked file must refuse byte-identically
    for rel in tracked_targets:
        rc_tracked = prepare_m8_preflight.main(
            ["--skip-live-parity", "--write-runtime-report", rel]
        )
        assert rc_tracked == 2
        assert (mock_repo / rel).read_bytes() == bytes_before[rel]

    # 3. Writes outside mock_repo or to untracked non-ignored paths must refuse
    outside_target = tmp_path / "retinagate_outside_preflight.json"
    assert not outside_target.exists()
    rc_out = prepare_m8_preflight.main(
        ["--skip-live-parity", "--write-runtime-report", str(outside_target)]
    )
    assert rc_out == 2
    assert not outside_target.exists()

    non_ignored = mock_repo / "results" / "untracked_non_ignored_preflight.json"
    rc_unign = prepare_m8_preflight.main(
        ["--skip-live-parity", "--write-runtime-report", str(non_ignored)]
    )
    assert rc_unign == 2
    assert not non_ignored.exists()

    # 4. Valid gitignored runtime path inside mock_repo succeeds cleanly
    ignored_runtime = mock_repo / "artifacts" / "test_m8_preflight_runtime.json"
    ignored_runtime.unlink(missing_ok=True)
    rc_ok = prepare_m8_preflight.main(
        [
            "--skip-live-parity",
            "--write-runtime-report",
            "artifacts/test_m8_preflight_runtime.json",
        ]
    )
    assert rc_ok == 0
    assert ignored_runtime.is_file()
    parsed = json.loads(ignored_runtime.read_text(encoding="utf-8"))
    assert parsed["test_partition_accessed"] is False
    assert parsed["all_six_hashes_match"] is True


def test_synthetic_m8_pipeline_end_to_end_and_deterministic(tmp_path: Path) -> None:
    """Exercise full frozen model, preprocessing, calibration, abstention, corruptions, and lock."""
    if not (REPO_ROOT / FROZEN_ARTIFACT_PATHS["onnx"]).exists():
        pytest.skip("M7 ONNX binary not present.")

    rng = np.random.default_rng(2026)
    img_dir = tmp_path / "synth_imgs"
    img_dir.mkdir(parents=True, exist_ok=True)

    def _make_record(cid: str, split: str, grade: int) -> DatasetRecord:
        arr = np.zeros((160, 160, 3), dtype=np.uint8)
        cv2.circle(arr, (80, 80), 62, (165, 95, 65), -1)
        noise = rng.integers(-18, 19, size=(160, 160, 3), dtype=np.int16)
        arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        arr[:12, :, :] = 0
        arr[-12:, :, :] = 0
        p = img_dir / f"{cid.replace('/', '_')}.png"
        cv2.imwrite(str(p), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        return DatasetRecord(
            canonical_id=cid,
            split=split,
            image_path=p,
            sha256=sha256_file(p),
            dr_grade=grade,
            referable_dr=grade >= 2,
            dme_risk=0,
            patient_id=None,
            quality_label=None,
        )

    dev_records = [_make_record("train/SYN_DEV_001", "train", 0)]
    primary_records = [
        _make_record(f"test/SYN_{i:03d}", "test", g)
        for i, g in enumerate([0, 1, 2, 3, 4, 0])
    ]
    quarantined = _make_record("test/IDRiD_064", "test", 3)
    sensitivity_records = [*primary_records, quarantined]

    lock_path = tmp_path / "results" / "m8_test_lock.json"
    preflight_mock = {"git_sha": "synthetic_sha", "hashes": PINNED_FROZEN_SHA256}
    lock_payload = acquire_m8_lock_exclusive(lock_path, preflight_mock, command="synthetic")

    out_rep1 = tmp_path / "out1" / "m8_report.json"
    out_csv1 = tmp_path / "out1" / "m8_preds.csv"
    rep1 = run_m8_evaluation_pipeline(
        primary_records=primary_records,
        sensitivity_records=sensitivity_records,
        dev_records=dev_records,
        checkpoint_path=REPO_ROOT / FROZEN_ARTIFACT_PATHS["checkpoint"],
        onnx_path=REPO_ROOT / FROZEN_ARTIFACT_PATHS["onnx"],
        preprocess_spec_path=REPO_ROOT / FROZEN_ARTIFACT_PATHS["preprocess_spec"],
        policy_path=REPO_ROOT / FROZEN_ARTIFACT_PATHS["m6_policy"],
        out_report_path=out_rep1,
        out_predictions_csv=out_csv1,
        git_sha="synthetic_sha",
        hashes=PINNED_FROZEN_SHA256,
        is_real_locked_test=False,
        include_corruptions=True,
        corruption_families=("gaussian_blur", "additive_noise"),
        severity_levels=(1, 5),
        bootstrap_resamples=20,
        seed=2026,
        batch_size=4,
    )
    finalize_m8_lock(lock_path, lock_payload, status="COMPLETED")

    assert json.loads(lock_path.read_text(encoding="utf-8"))["status"] == "COMPLETED"
    assert rep1["test_partition_accessed"] is False
    assert rep1["synthetic_fixture_run"] is True
    assert rep1["conformal_prediction"]["status"] == "NOT_RUN"
    assert rep1["model_provenance"]["coral_evaluated"] is False
    assert rep1["model_provenance"]["max_clean_pytorch_vs_onnx_diff"] <= 5e-5
    assert rep1["primary_test_clean"]["n"] == 6
    assert rep1["official_test_sensitivity_clean"]["n"] == 7
    assert set(rep1["primary_test_corrupted"].keys()) == {
        "gaussian_blur_s1",
        "gaussian_blur_s5",
        "additive_noise_s1",
        "additive_noise_s5",
    }

    # Verify deterministic repeatability on second isolated output path
    out_rep2 = tmp_path / "out2" / "m8_report.json"
    out_csv2 = tmp_path / "out2" / "m8_preds.csv"
    rep2 = run_m8_evaluation_pipeline(
        primary_records=primary_records,
        sensitivity_records=sensitivity_records,
        dev_records=dev_records,
        checkpoint_path=REPO_ROOT / FROZEN_ARTIFACT_PATHS["checkpoint"],
        onnx_path=REPO_ROOT / FROZEN_ARTIFACT_PATHS["onnx"],
        preprocess_spec_path=REPO_ROOT / FROZEN_ARTIFACT_PATHS["preprocess_spec"],
        policy_path=REPO_ROOT / FROZEN_ARTIFACT_PATHS["m6_policy"],
        out_report_path=out_rep2,
        out_predictions_csv=out_csv2,
        git_sha="synthetic_sha",
        hashes=PINNED_FROZEN_SHA256,
        is_real_locked_test=False,
        include_corruptions=True,
        corruption_families=("gaussian_blur", "additive_noise"),
        severity_levels=(1, 5),
        bootstrap_resamples=20,
        seed=2026,
        batch_size=4,
    )
    assert out_csv1.read_text(encoding="utf-8") == out_csv2.read_text(encoding="utf-8")
    assert rep1["primary_test_clean"] == rep2["primary_test_clean"]
    shutil.rmtree(img_dir)


def test_preflight_never_accesses_test_partitions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify read-only preflight uses isolated fixtures and never calls test loaders."""
    from retinagate.data import IDRiDAdapter

    mock_hashes = _stage_mock_repo_with_valid_hashes(tmp_path)

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Test partition loader must never be called during preflight.")

    monkeypatch.setattr(IDRiDAdapter, "load_partition", _forbid)
    monkeypatch.setattr(IDRiDAdapter, "load_test_identifiers_only", _forbid)

    state = verify_m8_preflight(
        repo_root=tmp_path,
        require_unlock_phrase=False,
        require_clean_git=False,
        verify_live_onnx_parity=False,
        pinned_hashes=mock_hashes,
    )
    assert state["test_partition_accessed"] is False
    assert state["hashes"] == mock_hashes


def test_evaluate_test_cli_refuses_without_unlock_phrase(tmp_path: Path) -> None:
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "evaluate_test.py"),
            "--unlock-phrase",
            "WRONG",
            "--lock-file",
            str(tmp_path / "m8.lock"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 2
    assert "APPROVE M8 TEST UNLOCK" in res.stderr
    assert not (tmp_path / "m8.lock").exists()


def test_default_dataset_root_matches_canonical_acquisition() -> None:
    args = evaluate_test.parse_args([])
    assert args.dataset_root == "data/raw/idrid"


def test_missing_or_invalid_dataset_root_exits_before_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_path = tmp_path / "m8.lock"
    missing_root = tmp_path / "nonexistent_idrid"

    # Mock startup preflight to pass so dataset-structure check executes immediately before lock
    monkeypatch.setattr(
        evaluate_test,
        "verify_m8_preflight",
        lambda **kwargs: {
            "git_sha": "mock_sha",
            "hashes": PINNED_FROZEN_SHA256,
            "policy": {},
        },
    )
    monkeypatch.setattr(evaluate_test, "REPO_ROOT", tmp_path)

    rc = evaluate_test.main(
        [
            "--unlock-phrase",
            "APPROVE M8 TEST UNLOCK",
            "--dataset-root",
            str(missing_root),
            "--lock-file",
            str(lock_path),
        ]
    )
    assert rc == 2
    assert not lock_path.exists()

    # Partial dataset root missing testing CSV must also fail before lock creation
    partial_root = tmp_path / "partial_idrid" / "B. Disease Grading"
    (partial_root / "1. Original Images" / "a. Training Set").mkdir(parents=True)
    (partial_root / "1. Original Images" / "b. Testing Set").mkdir(parents=True)
    (partial_root / "2. Groundtruths").mkdir(parents=True)
    (
        partial_root / "2. Groundtruths" / "a. IDRiD_Disease Grading_Training Labels.csv"
    ).write_text("dummy\n", encoding="utf-8")

    rc2 = evaluate_test.main(
        [
            "--unlock-phrase",
            "APPROVE M8 TEST UNLOCK",
            "--dataset-root",
            str(tmp_path / "partial_idrid"),
            "--lock-file",
            str(lock_path),
        ]
    )
    assert rc2 == 2
    assert not lock_path.exists()


def test_pre_lock_dataset_check_is_metadata_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify pre-lock structure validation never reads CSVs or enumerates/hashes test images."""
    base = tmp_path / "B. Disease Grading"
    train_dir = base / "1. Original Images" / "a. Training Set"
    test_dir = base / "1. Original Images" / "b. Testing Set"
    gt_dir = base / "2. Groundtruths"
    train_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)
    gt_dir.mkdir(parents=True)
    (gt_dir / "a. IDRiD_Disease Grading_Training Labels.csv").write_text("h\n", encoding="utf-8")
    (gt_dir / "b. IDRiD_Disease Grading_Testing Labels.csv").write_text("h\n", encoding="utf-8")
    (test_dir / "IDRiD_001.jpg").write_bytes(b"fake")

    from retinagate.data import IDRiDAdapter

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Pre-lock check must not read CSVs, enumerate dirs, or hash files.")

    monkeypatch.setattr(Path, "glob", _forbid)
    monkeypatch.setattr(Path, "rglob", _forbid)
    monkeypatch.setattr(Path, "iterdir", _forbid)
    monkeypatch.setattr(Path, "read_text", _forbid)
    monkeypatch.setattr(Path, "read_bytes", _forbid)
    monkeypatch.setattr(os, "listdir", _forbid)
    monkeypatch.setattr(IDRiDAdapter, "load_partition", _forbid)
    monkeypatch.setattr(IDRiDAdapter, "load_test_identifiers_only", _forbid)

    resolved_base = verify_dataset_structure_metadata_only(tmp_path)
    assert resolved_base == base


def test_atomic_write_json_rejects_nan_and_infinity(tmp_path: Path) -> None:
    """Verify M8 atomic JSON writer rejects NaN, +Infinity, and -Infinity."""
    for idx, bad_val in enumerate([float("nan"), float("inf"), float("-inf")]):
        out_path = tmp_path / f"bad_{idx}.json"
        payload = {"nested": [{"value": bad_val}]}
        with pytest.raises(ValueError):
            atomic_write_json(out_path, payload)
        assert not out_path.exists()
        assert not (tmp_path / f".bad_{idx}.json.tmp").exists()


def test_sanitize_m8_referable_metrics_all_negative_sentinel() -> None:
    """Verify Infinity ROC sentinel converts to null + status while finite metrics stay intact."""
    raw = {
        "auroc": 0.45,
        "sensitivity_at_specificity_90": 0.0,
        "threshold_at_specificity_90": float("inf"),
    }
    sanitized = sanitize_m8_referable_metrics(raw)
    assert sanitized["threshold_at_specificity_90"] is None
    assert sanitized["threshold_at_specificity_90_status"] == "all_negative_roc_sentinel"
    assert sanitized["sensitivity_at_specificity_90"] == 0.0
    assert sanitized["auroc"] == 0.45

    finite_raw = {
        "auroc": 0.91,
        "sensitivity_at_specificity_90": 0.85,
        "threshold_at_specificity_90": 0.62,
    }
    finite_sanitized = sanitize_m8_referable_metrics(finite_raw)
    assert finite_sanitized["threshold_at_specificity_90"] == 0.62
    assert "threshold_at_specificity_90_status" not in finite_sanitized


def test_summarize_partition_predictions_all_negative_roc_sentinel_strict_json(
    tmp_path: Path,
) -> None:
    """Verify inverted ranking triggers ROC all-negative sentinel serialized as strict JSON."""
    # Negatives (grade 0/1) get high referable probability; positives (grade 2/3) get low.
    y_grade = np.array([0, 0, 0, 0, 1, 2, 2, 3, 3, 4], dtype=int)
    logits = np.array(
        [
            [-4.0, -3.0, 2.5, 0.0, 0.0],
            [-4.0, -3.0, 2.4, 0.0, 0.0],
            [-4.0, -3.0, 2.3, 0.0, 0.0],
            [-4.0, -3.0, 2.2, 0.0, 0.0],
            [-4.0, -3.0, 2.1, 0.0, 0.0],
            [3.0, 0.0, -4.0, -4.0, -4.0],
            [2.9, 0.0, -4.0, -4.0, -4.0],
            [2.8, 0.0, -4.0, -4.0, -4.0],
            [2.7, 0.0, -4.0, -4.0, -4.0],
            [2.6, 0.0, -4.0, -4.0, -4.0],
        ],
        dtype=np.float64,
    )
    df = pd.DataFrame(
        {
            "true_dr_grade": y_grade,
            "quality_flagged": np.zeros(len(y_grade), dtype=bool),
        }
    )
    policy = {
        "model": {"referable_decision_threshold": 0.5},
        "calibration": {"frozen_temperature_T": 1.1346, "ece_n_bins": 10},
        "selective_prediction": {"frozen_threshold_nested_median": 0.3266},
    }
    summary = summarize_partition_predictions(
        df, logits, policy, bootstrap_resamples=0, seed=2026
    )

    out_path = tmp_path / "strict_summary.json"
    atomic_write_json(out_path, summary)

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Non-standard JSON constant forbidden: {token}")

    parsed = json.loads(out_path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    json.dumps(parsed, allow_nan=False)

    for key in ("referable_calibrated", "referable_raw"):
        block = parsed[key]
        assert block["sensitivity_at_specificity_90"] == 0.0
        assert block["threshold_at_specificity_90"] is None
        assert block["threshold_at_specificity_90_status"] == "all_negative_roc_sentinel"


def test_completed_m8_report_is_strict_json_when_present() -> None:
    """Verify completed M8 report contains zero NaN/Infinity tokens and matches sentinel fix."""
    report_path = REPO_ROOT / "results" / "m8" / "m8_test_report.json"
    if not report_path.exists():
        pytest.skip("Completed M8 report not present in checkout.")

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Non-standard JSON constant forbidden: {token}")

    parsed = json.loads(report_path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    json.dumps(parsed, allow_nan=False)

    s4 = parsed["primary_test_corrupted"]["additive_noise_s4"]
    for key in ("referable_calibrated", "referable_raw"):
        assert s4[key]["sensitivity_at_specificity_90"] == 0.0
        assert s4[key]["threshold_at_specificity_90"] is None
        assert s4[key]["threshold_at_specificity_90_status"] == "all_negative_roc_sentinel"
