"""Cached 512x512 dataset loader with optional mild training-only augmentation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from retinagate.models import DR_CLASS_ORDER
from retinagate.preprocessing import load_preprocess_spec, normalize_rgb_uint8


def load_cache_entries(
    cache_manifest_path: Path,
    allowed_ids: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load verified effective_train cache entries keyed by canonical_id."""
    manifest = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("partition") != "effective_train":
        raise AssertionError(
            f"Refusing non-effective_train cache partition: {manifest.get('partition')}"
        )

    by_id: dict[str, dict[str, Any]] = {}
    for entry in manifest["entries"]:
        cid = str(entry["canonical_id"])
        if entry.get("split") != "train" or not cid.startswith("train/"):
            raise AssertionError(f"Non-train record found in cache manifest: {cid}")
        if allowed_ids is None or cid in allowed_ids:
            by_id[cid] = entry

    if allowed_ids is not None and set(by_id) != allowed_ids:
        missing = sorted(allowed_ids - set(by_id))
        raise AssertionError(f"Missing cache entries for IDs: {missing[:5]}")
    return by_id


class CachedRetinalDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Dataset reading 512x512 RGB PNGs from verified cache_manifest.json."""

    def __init__(
        self,
        ordered_ids: list[str],
        entries_by_id: dict[str, dict[str, Any]],
        repo_root: Path,
        preprocess_spec_path: Path,
        augment: bool = False,
    ) -> None:
        self.ordered_ids = list(ordered_ids)
        self.entries = [entries_by_id[cid] for cid in self.ordered_ids]
        self.repo_root = repo_root
        self.spec = load_preprocess_spec(preprocess_spec_path)
        self.augment = augment
        self.aug_transform = (
            T.Compose(
                [
                    T.RandomHorizontalFlip(p=0.5),
                    T.RandomRotation(degrees=10.0),
                    T.ColorJitter(brightness=0.10, contrast=0.10),
                ]
            )
            if augment
            else None
        )

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        entry = self.entries[idx]
        img_path = self.repo_root / entry["cached_path"]
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Missing cached image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.aug_transform is not None:
            pil_img = Image.fromarray(rgb)
            rgb = np.asarray(self.aug_transform(pil_img), dtype=np.uint8)
        x = normalize_rgb_uint8(rgb, self.spec)
        y = torch.tensor(DR_CLASS_ORDER.index(int(entry["dr_grade"])), dtype=torch.long)
        return x, y
