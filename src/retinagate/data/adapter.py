"""Dataset adapter interface for RetinaGate."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class DatasetRecord:
    """Single retinal image record with verified content hash and labels."""

    canonical_id: str
    split: str
    image_path: Path
    sha256: str
    dr_grade: int
    referable_dr: bool
    dme_risk: int | None = None
    patient_id: str | None = None
    quality_label: str | None = None


class DatasetAdapter(Protocol):
    """Protocol for retinal dataset adapters (IDRiD primary, mBRSET future external)."""

    name: str

    def load_partition(self, partition: str) -> list[DatasetRecord]:
        """Load records for a named partition (e.g. 'effective_train', 'primary_test')."""
        ...
