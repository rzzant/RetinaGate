"""Minimal training pipeline smoke runner for M2 Phase G (not a model experiment)."""

from __future__ import annotations

import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from retinagate.data import (
    IDRiDAdapter,
    verify_dev_records_clean,
    verify_partition_disjointness,
)
from retinagate.models import DR_CLASS_ORDER, build_efficientnet_b0
from retinagate.preprocessing import load_preprocess_spec
from retinagate.training.dataset import RetinalTrainingDataset


@dataclass(frozen=True)
class SmokeTrainConfig:
    seed: int = 2026
    num_classes: int = 5
    pretrained: bool = False
    subset_size: int = 8
    batch_size: int = 4
    num_workers: int = 0
    learning_rate: float = 1e-3
    epochs: int = 1


def select_smoke_subset(records: list[Any], subset_size: int, seed: int) -> list[Any]:
    """Deterministically pick a small class-diverse subset from permitted train records."""
    rng = random.Random(seed)
    by_grade: dict[int, list[Any]] = {g: [] for g in DR_CLASS_ORDER}
    for r in records:
        by_grade[r.dr_grade].append(r)

    chosen: list[Any] = []
    # Pick at least 1 per grade first, then fill deterministically
    for g in DR_CLASS_ORDER:
        pool = sorted(by_grade[g], key=lambda rec: rec.canonical_id)
        if pool and len(chosen) < subset_size:
            chosen.append(pool[0])

    remaining = sorted(
        [r for r in records if r not in chosen],
        key=lambda rec: rec.canonical_id,
    )
    rng.shuffle(remaining)
    chosen.extend(remaining[: max(0, subset_size - len(chosen))])
    return chosen[:subset_size]


def run_training_smoke(
    dataset_root: Path,
    exclusion_manifest_path: Path,
    preprocess_spec_path: Path,
    checkpoint_out: Path,
    config: SmokeTrainConfig = SmokeTrainConfig(),
) -> dict[str, Any]:
    """Run a 1-epoch 8-image forward/backward/step/checkpoint smoke test on effective_train."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)

    adapter = IDRiDAdapter(
        dataset_root=dataset_root,
        exclusion_manifest_path=exclusion_manifest_path,
    )
    train_records = adapter.load_partition("effective_train")
    verify_dev_records_clean(train_records, adapter.manifest)

    # Guard against accidental test-image leakage without tuning on test
    primary_test = adapter.load_partition("primary_test")
    official_test = adapter.load_partition("official_test_sensitivity")
    verify_partition_disjointness(train_records, primary_test)
    verify_partition_disjointness(train_records, official_test)

    subset = select_smoke_subset(train_records, config.subset_size, config.seed)
    spec = load_preprocess_spec(preprocess_spec_path)
    dataset = RetinalTrainingDataset(subset, spec)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = build_efficientnet_b0(
        num_classes=config.num_classes,
        pretrained=config.pretrained,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()

    model.train()
    t0 = time.perf_counter()
    step_losses: list[float] = []
    for _ in range(config.epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            if logits.shape[1] != config.num_classes:
                raise AssertionError(f"Expected {config.num_classes} logits, got {logits.shape}")
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise AssertionError(f"Non-finite smoke loss: {loss.item()}")
            loss.backward()
            optimizer.step()
            step_losses.append(float(loss.detach().cpu().item()))
    elapsed_s = time.perf_counter() - t0

    checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "pipeline_smoke_test_only": True,
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "class_order": list(DR_CLASS_ORDER),
            "preprocess_spec": spec,
        },
        checkpoint_out,
    )

    return {
        "pipeline_smoke_test_only": True,
        "note": (
            "Pipeline verification only (forward, loss, backward, optimizer step, checkpoint). "
            "Not a model performance experiment."
        ),
        "device": str(device),
        "effective_train_pool_n": len(train_records),
        "smoke_subset_n": len(subset),
        "smoke_subset_ids": [r.canonical_id for r in subset],
        "steps_completed": len(step_losses),
        "all_losses_finite": all(np.isfinite(v) for v in step_losses),
        "elapsed_seconds": round(elapsed_s, 3),
        "checkpoint_bytes": checkpoint_out.stat().st_size,
        "config": asdict(config),
    }
