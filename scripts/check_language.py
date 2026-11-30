#!/usr/bin/env python3
"""Fail CI if forbidden clinical-claim phrases appear in repository prose or UI source."""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

SCAN_DIRS = [
    "docs",
    "web/src",
    "web/onnx-smoke/src",
    "web/onnx-smoke/index.html",
    "src",
    "README.md",
    "EXPERIMENTS.md",
    "DATASET_AND_FEASIBILITY.md",
    "DEPLOY.md",
]
EXCLUDED_FILES = {
    REPO_ROOT / "docs" / "AGENT_RULES.md",
    REPO_ROOT / "docs" / "PROTOCOL.md",
    REPO_ROOT / "scripts" / "check_language.py",
}
SCAN_EXTS = {".md", ".ts", ".tsx", ".js", ".jsx", ".html", ".py", ".txt"}

# Unconditional forbidden phrases
ALWAYS_FORBIDDEN = [
    re.compile(r"\bdetects?\s+disease\b", re.IGNORECASE),
    re.compile(r"\bclinical[-\s]?grade\b", re.IGNORECASE),
    re.compile(r"\bclinically\s+validated\b", re.IGNORECASE),
    re.compile(r"\bscreening[-\s]?ready\b", re.IGNORECASE),
]

# Context-sensitive diagnosis words: allowed only when clearly negated nearby
DIAGNOSIS_RE = re.compile(r"\bdiagnos(?:e|es|ed|ing|is)\b", re.IGNORECASE)
NEGATION_PREFIX_RE = re.compile(
    r"(?:not|never|no|does\s+not|do\s+not|cannot|can't|non)[-\s]+(?:a\s+|for\s+|to\s+)?$",
    re.IGNORECASE,
)


def scan_text(text: str, rel_path: str) -> list[str]:
    violations: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for pat in ALWAYS_FORBIDDEN:
            m = pat.search(line)
            if m:
                violations.append(f"{rel_path}:{lineno}: forbidden phrase '{m.group(0)}'")
        for m in DIAGNOSIS_RE.finditer(line):
            prefix = line[max(0, m.start() - 40) : m.start()]
            # Allow explicit negation like "does not diagnose" or "not a clinical diagnosis"
            if not (
                NEGATION_PREFIX_RE.search(prefix)
                or re.search(r"\b(?:not|no|never|non)\b", prefix, re.IGNORECASE)
            ):
                violations.append(
                    f"{rel_path}:{lineno}: non-negated diagnosis term '{m.group(0)}'"
                )
    return violations


def iter_target_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for item in SCAN_DIRS:
        p = root / item
        if not p.exists():
            continue
        if p.is_file():
            if p not in EXCLUDED_FILES:
                files.append(p)
        else:
            for child in sorted(p.rglob("*")):
                if (
                    child.is_file()
                    and child.suffix.lower() in SCAN_EXTS
                    and child not in EXCLUDED_FILES
                    and "node_modules" not in child.parts
                ):
                    files.append(child)
    return files


def main() -> int:
    all_violations: list[str] = []
    for f in iter_target_files(REPO_ROOT):
        rel = str(f.relative_to(REPO_ROOT))
        all_violations.extend(scan_text(f.read_text(encoding="utf-8", errors="replace"), rel))

    if all_violations:
        print("Forbidden clinical language detected:", file=sys.stderr)
        for v in all_violations:
            print(f"  {v}", file=sys.stderr)
        return 1
    print("Language check passed (0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
