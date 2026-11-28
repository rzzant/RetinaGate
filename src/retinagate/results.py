"""Experiment manifest tracking for reproducible RetinaGate artifacts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def current_git_sha(repo_root: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return res.stdout.strip()
    except subprocess.CalledProcessError:
        return "uncommitted"


def package_versions() -> dict[str, str]:
    pkgs = [
        "torch",
        "torchvision",
        "timm",
        "onnx",
        "onnxruntime",
        "onnxscript",
        "scikit-learn",
        "numpy",
        "pandas",
        "opencv-python-headless",
        "pillow",
    ]
    versions: dict[str, str] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def update_results_manifest(
    manifest_path: Path,
    run_id: str,
    repo_root: Path,
    config_hash: str,
    data_manifest_hash: str,
    seeds: list[int],
    artifacts: list[dict[str, str]],
    notes: str = "",
) -> dict[str, Any]:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"schema_version": 1, "runs": []}

    entry = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": current_git_sha(repo_root),
        "config_hash": config_hash,
        "data_manifest_hash": data_manifest_hash,
        "seeds": seeds,
        "package_versions": package_versions(),
        "artifacts": artifacts,
        "notes": notes,
    }
    manifest["runs"] = [r for r in manifest.get("runs", []) if r.get("run_id") != run_id]
    manifest["runs"].append(entry)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
