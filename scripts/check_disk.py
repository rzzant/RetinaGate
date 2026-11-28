#!/usr/bin/env python3
"""Check available disk space before downloads, extractions, caches, or training runs.

Aborts with non-zero exit code if free disk space is (or would drop) below 1.5 GiB.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

MIN_FREE_GIB = 1.5
GIB = 1024 ** 3


def check_disk(
    path: Path, required_gib: float = 0.0, min_free_gib: float = MIN_FREE_GIB
) -> tuple[bool, dict[str, float]]:
    target = path if path.exists() else path.parent
    usage = shutil.disk_usage(target)
    total_gib = usage.total / GIB
    used_gib = usage.used / GIB
    free_gib = usage.free / GIB
    projected_free_gib = free_gib - required_gib
    ok = projected_free_gib >= min_free_gib
    return ok, {
        "total_gib": total_gib,
        "used_gib": used_gib,
        "free_gib": free_gib,
        "required_gib": required_gib,
        "projected_free_gib": projected_free_gib,
        "min_free_gib": min_free_gib,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="RetinaGate disk space safety guard.")
    parser.add_argument(
        "--path",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path on target filesystem (default: repo root).",
    )
    parser.add_argument(
        "--required-gib",
        type=float,
        default=0.0,
        help="Estimated additional GiB required by upcoming operation.",
    )
    parser.add_argument(
        "--min-free-gib",
        type=float,
        default=MIN_FREE_GIB,
        help=f"Minimum required free GiB after operation (default: {MIN_FREE_GIB}).",
    )
    args = parser.parse_args()

    ok, stats = check_disk(
        args.path, required_gib=args.required_gib, min_free_gib=args.min_free_gib
    )
    print(
        f"Disk check ({args.path}): "
        f"free={stats['free_gib']:.2f} GiB, "
        f"required={stats['required_gib']:.2f} GiB, "
        f"projected_free={stats['projected_free_gib']:.2f} GiB, "
        f"threshold={stats['min_free_gib']:.2f} GiB"
    )
    if not ok:
        print(
            f"ABORT: Projected free disk space ({stats['projected_free_gib']:.2f} GiB) "
            f"is below {stats['min_free_gib']:.2f} GiB.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
