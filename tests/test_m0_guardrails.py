"""M0 guardrail and environment smoke tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_disk  # noqa: E402
import check_language  # noqa: E402
import retinagate  # noqa: E402
from retinagate.results import sha256_bytes, update_results_manifest  # noqa: E402


def test_package_import() -> None:
    assert retinagate.__version__ == "0.1.0"


def test_check_disk_runs() -> None:
    ok, stats = check_disk.check_disk(REPO_ROOT, required_gib=0.0, min_free_gib=0.01)
    assert ok is True
    assert stats["free_gib"] > 0.0


def test_check_disk_aborts_when_projected_below_threshold() -> None:
    ok, _ = check_disk.check_disk(REPO_ROOT, required_gib=1e9, min_free_gib=1.5)
    assert ok is False


def test_language_guardrail_flags_forbidden_and_allows_negation() -> None:
    bad = check_language.scan_text("This system diagnoses diabetic retinopathy.", "sample.md")
    assert len(bad) == 1
    bad_claim = check_language.scan_text("A clinical-grade screening-ready tool.", "sample.md")
    assert len(bad_claim) == 2
    good = check_language.scan_text(
        "This research estimate does not diagnose disease and is not a diagnosis.",
        "sample.md",
    )
    assert good == []


def test_results_manifest_update(tmp_path: Path) -> None:
    manifest_file = tmp_path / "results_manifest.json"
    out = update_results_manifest(
        manifest_path=manifest_file,
        run_id="smoke-test",
        repo_root=REPO_ROOT,
        config_hash=sha256_bytes(b"cfg"),
        data_manifest_hash=sha256_bytes(b"data"),
        seeds=[42],
        artifacts=[{"path": "results/smoke.json", "sha256": sha256_bytes(b"x")}],
        notes="M0 smoke test",
    )
    loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert loaded == out
    assert len(loaded["runs"]) == 1
    assert loaded["runs"][0]["run_id"] == "smoke-test"
