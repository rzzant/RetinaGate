#!/usr/bin/env python3
"""M3 Experiment B: 5-fold fine-tuned ImageNet EfficientNet-B0 with weighted cross-entropy."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import check_disk  # noqa: E402
from retinagate.data import IDRiDAdapter  # noqa: E402
from retinagate.metrics import (  # noqa: E402
    compute_multiclass_metrics,
    compute_referable_metrics,
    referable_probs_from_5class,
    softmax_np,
    stratified_bootstrap_ci,
)
from retinagate.models import build_efficientnet_b0  # noqa: E402
from retinagate.results import sha256_file, update_results_manifest  # noqa: E402
from retinagate.training import CachedRetinalDataset, load_cache_entries, verify_cv_folds  # noqa: E402


def compute_train_class_weights(labels: list[int], num_classes: int = 5) -> torch.Tensor:
    """Compute balanced inverse-frequency weights from training fold labels only."""
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=num_classes).astype(np.float64)
    total = float(np.sum(counts))
    weights = np.where(counts > 0, total / (num_classes * counts), 0.0)
    return torch.tensor(weights, dtype=torch.float32)


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            bs = int(y.shape[0])
            total_loss += float(loss.item()) * bs
            total_n += bs
            logits_list.append(logits.detach().cpu().numpy().astype(np.float64))
            labels_list.append(y.detach().cpu().numpy())
    return (
        total_loss / max(total_n, 1),
        np.concatenate(logits_list, axis=0),
        np.concatenate(labels_list, axis=0),
    )


def train_single_fold(
    fold_info: dict[str, Any],
    entries_by_id: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    spec_path: Path,
    device: torch.device,
    epochs: int,
    ckpt_path: Path,
) -> dict[str, Any]:
    fold_id = int(fold_info["fold"])
    fold_seed = int(cfg["seed"]) + fold_id
    torch.manual_seed(fold_seed)
    np.random.seed(fold_seed)
    random.seed(fold_seed)

    train_ids: list[str] = list(fold_info["train_ids"])
    val_ids: list[str] = list(fold_info["val_ids"])
    train_labels = [int(entries_by_id[cid]["dr_grade"]) for cid in train_ids]
    class_weights = compute_train_class_weights(train_labels, num_classes=5).to(device)

    train_ds = CachedRetinalDataset(
        ordered_ids=train_ids,
        entries_by_id=entries_by_id,
        repo_root=REPO_ROOT,
        preprocess_spec_path=spec_path,
        augment=True,
    )
    val_ds = CachedRetinalDataset(
        ordered_ids=val_ids,
        entries_by_id=entries_by_id,
        repo_root=REPO_ROOT,
        preprocess_spec_path=spec_path,
        augment=False,
    )
    g = torch.Generator().manual_seed(fold_seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["num_workers"]),
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg.get("val_batch_size", 8)),
        shuffle=False,
        num_workers=int(cfg["num_workers"]),
    )

    model = build_efficientnet_b0(num_classes=5, pretrained=True).to(device)
    train_criterion = nn.CrossEntropyLoss(weight=class_weights)
    val_criterion = nn.CrossEntropyLoss()  # unweighted CE for consistent checkpoint selection
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    accum_steps = int(cfg.get("grad_accum_steps", 1))

    best_val_loss = float("inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    best_val_logits: np.ndarray | None = None
    best_val_labels: np.ndarray | None = None
    history: list[dict[str, Any]] = []

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(train_loader)

        for step_idx, (x, y) in enumerate(train_loader, start=1):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = train_criterion(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in fold {fold_id} epoch {epoch}")
            (loss / accum_steps).backward()
            if (step_idx % accum_steps == 0) or (step_idx == n_batches):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            bs = int(y.shape[0])
            tr_loss_sum += float(loss.detach().item()) * bs
            tr_n += bs
        scheduler.step()

        train_loss = tr_loss_sum / max(tr_n, 1)
        val_loss, val_logits, val_labels = evaluate_loader(model, val_loader, val_criterion, device)
        val_probs = softmax_np(val_logits)
        val_p_ref = referable_probs_from_5class(val_probs)
        val_ref_metrics = compute_referable_metrics(val_labels, val_p_ref)
        val_mc_metrics = compute_multiclass_metrics(val_labels, np.argmax(val_probs, axis=1))

        if device.type == "mps":
            torch.mps.empty_cache()

        ep_secs = round(time.perf_counter() - t_ep, 2)
        history.append(
            {
                "epoch": epoch,
                "train_weighted_ce": round(train_loss, 5),
                "val_ce_loss": round(val_loss, 5),
                "val_referable_auroc": round(val_ref_metrics["auroc"], 5),
                "val_qwk": round(val_mc_metrics["quadratic_weighted_kappa"], 5),
                "epoch_seconds": ep_secs,
            }
        )
        print(
            f"  [fold {fold_id} ep {epoch}/{epochs}] "
            f"train_wce={train_loss:.4f} val_ce={val_loss:.4f} "
            f"val_auroc={val_ref_metrics['auroc']:.4f} ({ep_secs:.1f}s)",
            flush=True,
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            best_val_logits = val_logits
            best_val_labels = val_labels

    elapsed = time.perf_counter() - t_start
    assert best_state is not None and best_val_logits is not None and best_val_labels is not None

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "fold": fold_id,
            "best_epoch": best_epoch,
            "best_val_ce_loss": best_val_loss,
            "class_weights": class_weights.cpu(),
            "model_state_dict": best_state,
            "config": cfg,
        },
        ckpt_path,
    )

    best_probs = softmax_np(best_val_logits)
    best_p_ref = referable_probs_from_5class(best_probs)
    best_pred = np.argmax(best_probs, axis=1)

    return {
        "fold": fold_id,
        "fold_seed": fold_seed,
        "train_n": len(train_ids),
        "val_n": len(val_ids),
        "train_class_weights": [round(float(w), 4) for w in class_weights.cpu().tolist()],
        "best_epoch": best_epoch,
        "best_val_ce_loss": round(best_val_loss, 5),
        "elapsed_seconds": round(elapsed, 2),
        "checkpoint_path": str(ckpt_path.relative_to(REPO_ROOT)),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "history": history,
        "val_metrics": {
            "referable": compute_referable_metrics(best_val_labels, best_p_ref),
            "multiclass": compute_multiclass_metrics(best_val_labels, best_pred),
        },
        "val_ids": val_ids,
        "val_labels": best_val_labels.tolist(),
        "val_logits": best_val_logits.tolist(),
        "val_probs": best_probs.tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="M3 Exp B: Fine-tuned EfficientNet-B0 CV.")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run fold 0 for 1 epoch only to benchmark runtime and memory.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of folds (0..4) to run/resume; aggregates all 5 when complete.",
    )
    args = parser.parse_args()

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    ok, stats = check_disk.check_disk(REPO_ROOT, required_gib=0.20)
    print(f"Disk check: free={stats['free_gib']:.2f} GiB", flush=True)
    if not ok:
        return 1

    cfg_path = REPO_ROOT / "configs" / "m3_exp_b_finetune.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    idrid_root = REPO_ROOT / "data" / "raw" / "idrid"
    exclusion_path = REPO_ROOT / "configs" / "idrid_exclusion_manifest.json"
    spec_path = REPO_ROOT / "configs" / "preprocess_spec.json"
    cache_manifest_path = REPO_ROOT / "cache" / "idrid_512" / "cache_manifest.json"
    folds_path = REPO_ROOT / "configs" / "cv_folds_403_seed2026.json"

    adapter = IDRiDAdapter(dataset_root=idrid_root, exclusion_manifest_path=exclusion_path)
    train_records = adapter.load_partition("effective_train")
    test_id_hashes = adapter.load_test_identifiers_only()

    folds_manifest = json.loads(folds_path.read_text(encoding="utf-8"))
    verify_cv_folds(
        folds_manifest,
        train_records,
        exclusion_manifest_path=exclusion_path,
        blocked_test_identifiers=test_id_hashes,
    )
    entries_by_id = load_cache_entries(
        cache_manifest_path, allowed_ids={r.canonical_id for r in train_records}
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt_dir = REPO_ROOT / "artifacts" / "m3_exp_b"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.pilot:
        res = train_single_fold(
            folds_manifest["folds"][0],
            entries_by_id,
            cfg,
            spec_path,
            device,
            epochs=1,
            ckpt_path=ckpt_dir / "pilot_fold0.pt",
        )
        pilot_out = {
            "pilot_only": True,
            "device": str(device),
            "batch_size": int(cfg["batch_size"]),
            "grad_accum_steps": int(cfg["grad_accum_steps"]),
            "fold": 0,
            "epochs": 1,
            "elapsed_seconds": res["elapsed_seconds"],
            "estimated_total_5fold_minutes": round(
                (res["elapsed_seconds"] * int(cfg["epochs"]) * 5) / 60.0, 2
            ),
            "prior_bs8_swap_pilot_seconds": 2703.31,
            "history": res["history"],
        }
        pilot_path = REPO_ROOT / "results" / "m3_exp_b_pilot.json"
        pilot_path.write_text(json.dumps(pilot_out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(pilot_out, indent=2))
        return 0

    epochs = int(cfg["epochs"])
    target_folds = set(args.folds) if args.folds is not None else {0, 1, 2, 3, 4}

    for f in folds_manifest["folds"]:
        fold_id = int(f["fold"])
        if fold_id not in target_folds:
            continue
        res = train_single_fold(
            f,
            entries_by_id,
            cfg,
            spec_path,
            device,
            epochs=epochs,
            ckpt_path=ckpt_dir / f"fold_{fold_id}_best.pt",
        )
        fold_json = ckpt_dir / f"fold_{fold_id}_result.json"
        fold_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(
            f"Fold {fold_id} DONE: best_ep={res['best_epoch']}, "
            f"val_loss={res['best_val_ce_loss']:.4f}, "
            f"ref_auroc={res['val_metrics']['referable']['auroc']:.4f}, "
            f"qwk={res['val_metrics']['multiclass']['quadratic_weighted_kappa']:.4f}, "
            f"time={res['elapsed_seconds']:.1f}s",
            flush=True,
        )

    # Check if all 5 fold results are available to aggregate OOF
    fold_results: list[dict[str, Any]] = []
    for fid in range(5):
        p = ckpt_dir / f"fold_{fid}_result.json"
        if not p.exists():
            print(f"Partial run complete; fold_{fid}_result.json not yet present.")
            return 0
        fold_results.append(json.loads(p.read_text(encoding="utf-8")))

    oof_rows: list[dict[str, Any]] = []
    for res in fold_results:
        fold_id = int(res["fold"])
        for idx, cid in enumerate(res["val_ids"]):
            entry = entries_by_id[cid]
            logits = res["val_logits"][idx]
            probs = res["val_probs"][idx]
            y_true = int(res["val_labels"][idx])
            y_pred = int(np.argmax(probs))
            p_ref = float(sum(probs[2:]))
            oof_rows.append(
                {
                    "canonical_id": cid,
                    "source_sha256": entry["source_sha256"],
                    "fold": fold_id,
                    "true_dr_grade": y_true,
                    "logit_0": float(logits[0]),
                    "logit_1": float(logits[1]),
                    "logit_2": float(logits[2]),
                    "logit_3": float(logits[3]),
                    "logit_4": float(logits[4]),
                    "prob_0": float(probs[0]),
                    "prob_1": float(probs[1]),
                    "prob_2": float(probs[2]),
                    "prob_3": float(probs[3]),
                    "prob_4": float(probs[4]),
                    "pred_dr_grade": y_pred,
                    "raw_p_referable": p_ref,
                    "correct_5class": bool(y_pred == y_true),
                    "correct_referable": bool((p_ref >= 0.5) == (y_true >= 2)),
                }
            )

    oof_df = pd.DataFrame(oof_rows).sort_values("canonical_id").reset_index(drop=True)
    if len(oof_df) != 403 or oof_df["canonical_id"].nunique() != 403:
        raise AssertionError(f"Expected 403 unique OOF predictions, got {len(oof_df)}")

    oof_csv_path = REPO_ROOT / "results" / "m3_exp_b_oof.csv"
    oof_df.to_csv(oof_csv_path, index=False)

    y_all = oof_df["true_dr_grade"].to_numpy(dtype=int)
    prob_cols = ["prob_0", "prob_1", "prob_2", "prob_3", "prob_4"]
    probs_all = oof_df[prob_cols].to_numpy(dtype=np.float64)
    p_ref_all = oof_df["raw_p_referable"].to_numpy(dtype=np.float64)
    y_pred_all = oof_df["pred_dr_grade"].to_numpy(dtype=int)

    pooled_ref = compute_referable_metrics(y_all, p_ref_all)
    pooled_mc = compute_multiclass_metrics(y_all, y_pred_all)
    bootstrap_ci = stratified_bootstrap_ci(
        y_all, probs_all, n_resamples=int(cfg["bootstrap_resamples"]), seed=int(cfg["seed"])
    )

    fold_summaries = [
        {
            k: v
            for k, v in r.items()
            if k not in {"val_ids", "val_labels", "val_logits", "val_probs"}
        }
        for r in fold_results
    ]

    qwk_vals = [r["val_metrics"]["multiclass"]["quadratic_weighted_kappa"] for r in fold_results]
    report = {
        "experiment": "exp_b_finetuned_efficientnet_b0_weighted_ce",
        "config": cfg,
        "device": str(device),
        "total_runtime_seconds": round(sum(r["elapsed_seconds"] for r in fold_results), 2),
        "cv_fold_summary": {
            "mean_referable_auroc": float(
                np.mean([r["val_metrics"]["referable"]["auroc"] for r in fold_results])
            ),
            "std_referable_auroc": float(
                np.std([r["val_metrics"]["referable"]["auroc"] for r in fold_results])
            ),
            "mean_referable_auprc": float(
                np.mean([r["val_metrics"]["referable"]["auprc"] for r in fold_results])
            ),
            "std_referable_auprc": float(
                np.std([r["val_metrics"]["referable"]["auprc"] for r in fold_results])
            ),
            "mean_qwk": float(np.mean(qwk_vals)),
            "std_qwk": float(np.std(qwk_vals)),
            "mean_macro_f1": float(
                np.mean([r["val_metrics"]["multiclass"]["macro_f1"] for r in fold_results])
            ),
            "std_macro_f1": float(
                np.std([r["val_metrics"]["multiclass"]["macro_f1"] for r in fold_results])
            ),
        },
        "fold_metrics": fold_summaries,
        "pooled_oof": {
            "referable": pooled_ref,
            "multiclass": pooled_mc,
            "bootstrap_95_ci": bootstrap_ci,
        },
        "caveat": folds_manifest["fellow_eye_caveat"],
    }
    report_path = REPO_ROOT / "results" / "m3_exp_b_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    update_results_manifest(
        manifest_path=REPO_ROOT / "results" / "results_manifest.json",
        run_id="m3_exp_b_finetuned_efficientnet_b0",
        repo_root=REPO_ROOT,
        config_hash=sha256_file(cfg_path),
        data_manifest_hash=sha256_file(cache_manifest_path),
        seeds=[int(cfg["seed"])],
        artifacts=[
            {"path": "results/m3_exp_b_report.json", "sha256": sha256_file(report_path)},
            {"path": "results/m3_exp_b_oof.csv", "sha256": sha256_file(oof_csv_path)},
        ],
        notes="M3 Experiment B: 5-fold fine-tuned ImageNet EfficientNet-B0 with weighted CE.",
    )

    print(
        f"Exp B Pooled OOF: ref_auroc={pooled_ref['auroc']:.4f} "
        f"[{bootstrap_ci['intervals']['referable_auroc']['ci_low']:.4f}, "
        f"{bootstrap_ci['intervals']['referable_auroc']['ci_high']:.4f}], "
        f"auprc={pooled_ref['auprc']:.4f}, qwk={pooled_mc['quadratic_weighted_kappa']:.4f}, "
        f"macro_f1={pooled_mc['macro_f1']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
