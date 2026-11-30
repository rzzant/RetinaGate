"""PyTorch Dataset wrapper consuming verified IDRiDAdapter records only."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import Dataset

from retinagate.data import DatasetRecord
from retinagate.models import DR_CLASS_ORDER
from retinagate.preprocessing import load_and_preprocess_image


class RetinalTrainingDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Dataset wrapping verified training DatasetRecords with deterministic preprocessing."""

    def __init__(self, records: list[DatasetRecord], preprocess_spec: dict[str, Any]) -> None:
        for r in records:
            if r.split != "train":
                raise ValueError(
                    f"Refusing non-train record in RetinalTrainingDataset: {r.canonical_id}"
                )
            if r.dr_grade not in DR_CLASS_ORDER:
                raise ValueError(
                    f"Unexpected DR grade {r.dr_grade} for {r.canonical_id}; "
                    f"expected {DR_CLASS_ORDER}"
                )
        self.records = list(records)
        self.preprocess_spec = preprocess_spec

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        x = load_and_preprocess_image(rec.image_path, self.preprocess_spec)
        y = torch.tensor(DR_CLASS_ORDER.index(rec.dr_grade), dtype=torch.long)
        return x, y
