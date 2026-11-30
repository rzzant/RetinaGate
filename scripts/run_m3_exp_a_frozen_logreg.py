#!/usr/bin/env python3
"""M3 Experiment A: Frozen ImageNet EfficientNet-B0 features + 5-fold Logistic Regression."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torchvision.models import EfficientNet_B0_Weights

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


def main() -> int:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    ok, stats = check_disk.check_disk(REPO_ROOT, required_gib=0.05)
    print(f"Disk check: free={stats['free_gib']:.2f} GiB")
    if not ok:
        return 1

    seed = 2026
    torch.manual_seed(seed)
    np.random.seed(seed)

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
    ordered_ids = sorted(entries_by_id)

    # Extract frozen 1280-d penultimate features deterministically once
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = build_efficientnet_b0(num_classes=5, pretrained=True).to(device).eval()

    ds = CachedRetinalDataset(
        ordered_ids=ordered_ids,
        entries_by_id=entries_by_id,
        repo_root=REPO_ROOT,
        preprocess_spec_path=spec_path,
        augment=False,
    )
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)

    t_feat_start = time.perf_counter()
    feats_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            f = model.avgpool(model.features(x)).flatten(1).cpu().numpy().astype(np.float32)
            feats_list.append(f)
            labels_list.append(y.numpy())
    features_all = np.concatenate(feats_list, axis=0)
    labels_all = np.concatenate(labels_list, axis=0)
    feat_elapsed = time.perf_counter() - t_feat_start

    id_to_idx = {cid: i for i, cid in enumerate(ordered_ids)}

    oof_logits = np.zeros((len(ordered_ids), 5), dtype=np.float64)
    oof_probs = np.zeros((len(ordered_ids), 5), dtype=np.float64)
    oof_folds = np.full(len(ordered_ids), -1, dtype=int)
    fold_metrics: list[dict[str, Any]] = []

    t_cv_start = time.perf_counter()
    for f in folds_manifest["folds"]:
        fold_id = int(f["fold"])
        tr_idx = [id_to_idx[cid] for cid in f["train_ids"]]
        va_idx = [id_to_idx[cid] for cid in f["val_ids"]]

        x_tr, y_tr = features_all[tr_idx], labels_all[tr_idx]
        x_va, y_va = features_all[va_idx], labels_all[va_idx]

        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "logreg",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=seed,
                    ),
                ),
            ]
        )
        clf.fit(x_tr, y_tr)
        va_logits = clf.decision_function(x_va)
        va_probs = clf.predict_proba(x_va)
        max_sm_diff = float(np.max(np.abs(softmax_np(va_logits) - va_probs)))
        if max_sm_diff > 1e-5:
            raise AssertionError(f"LogReg softmax mismatch: {max_sm_diff}")

        oof_logits[va_idx] = va_logits
        oof_probs[va_idx] = va_probs
        oof_folds[va_idx] = fold_id

        p_ref = referable_probs_from_5class(va_probs)
        y_pred = np.argmax(va_probs, axis=1)
        fold_metrics.append(
            {
                "fold": fold_id,
                "train_n": len(tr_idx),
                "val_n": len(va_idx),
                "referable": compute_referable_metrics(y_va, p_ref),
                "multiclass": compute_multiclass_metrics(y_va, y_pred),
            }
        )
    cv_elapsed = time.perf_counter() - t_cv_start

    if np.any(oof_folds < 0):
        raise AssertionError("Not all development samples received OOF predictions")

    oof_p_ref = referable_probs_from_5class(oof_probs)
    oof_y_pred = np.argmax(oof_probs, axis=1)

    pooled_ref = compute_referable_metrics(labels_all, oof_p_ref)
    pooled_mc = compute_multiclass_metrics(labels_all, oof_y_pred)
    bootstrap_ci = stratified_bootstrap_ci(labels_all, oof_probs, n_resamples=2000, seed=seed)

    # Save OOF predictions table
    oof_rows = []
    for i, cid in enumerate(ordered_ids):
        entry = entries_by_id[cid]
        oof_rows.append(
            {
                "canonical_id": cid,
                "source_sha256": entry["source_sha256"],
                "fold": int(oof_folds[i]),
                "true_dr_grade": int(labels_all[i]),
                "logit_0": float(oof_logits[i, 0]),
                "logit_1": float(oof_logits[i, 1]),
                "logit_2": float(oof_logits[i, 2]),
                "logit_3": float(oof_logits[i, 3]),
                "logit_4": float(oof_logits[i, 4]),
                "prob_0": float(oof_probs[i, 0]),
                "prob_1": float(oof_probs[i, 1]),
                "prob_2": float(oof_probs[i, 2]),
                "prob_3": float(oof_probs[i, 3]),
                "prob_4": float(oof_probs[i, 4]),
                "pred_dr_grade": int(oof_y_pred[i]),
                "raw_p_referable": float(oof_p_ref[i]),
                "correct_5class": bool(int(oof_y_pred[i]) == int(labels_all[i])),
                "correct_referable": bool((oof_p_ref[i] >= 0.5) == (int(labels_all[i]) >= 2)),
            }
        )
    oof_csv_path = REPO_ROOT / "results" / "m3_exp_a_oof.csv"
    pd.DataFrame(oof_rows).to_csv(oof_csv_path, index=False)

    w = EfficientNet_B0_Weights.IMAGENET1K_V1
    hub_weight = (
        Path(torch.hub.get_dir()) / "checkpoints" / "efficientnet_b0_rwightman-7f5810bc.pth"
    )
    qwk_vals = [m["multiclass"]["quadratic_weighted_kappa"] for m in fold_metrics]
    report = {
        "experiment": "exp_a_frozen_efficientnet_b0_logreg",
        "seed": seed,
        "feature_extractor": {
            "architecture": "torchvision.models.efficientnet_b0",
            "weights_enum": str(w),
            "weights_url": w.url,
            "weights_sha256": sha256_file(hub_weight) if hub_weight.exists() else "unknown",
            "feature_dim": int(features_all.shape[1]),
            "device": str(device),
            "extraction_seconds": round(feat_elapsed, 3),
        },
        "classifier": {
            "pipeline": (
                "StandardScaler + LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000)"
            ),
            "cv_fit_seconds": round(cv_elapsed, 3),
        },
        "cv_fold_summary": {
            "mean_referable_auroc": float(np.mean([m["referable"]["auroc"] for m in fold_metrics])),
            "std_referable_auroc": float(np.std([m["referable"]["auroc"] for m in fold_metrics])),
            "mean_referable_auprc": float(np.mean([m["referable"]["auprc"] for m in fold_metrics])),
            "std_referable_auprc": float(np.std([m["referable"]["auprc"] for m in fold_metrics])),
            "mean_qwk": float(np.mean(qwk_vals)),
            "std_qwk": float(np.std(qwk_vals)),
            "mean_macro_f1": float(np.mean([m["multiclass"]["macro_f1"] for m in fold_metrics])),
            "std_macro_f1": float(np.std([m["multiclass"]["macro_f1"] for m in fold_metrics])),
        },
        "fold_metrics": fold_metrics,
        "pooled_oof": {
            "referable": pooled_ref,
            "multiclass": pooled_mc,
            "bootstrap_95_ci": bootstrap_ci,
        },
        "caveat": folds_manifest["fellow_eye_caveat"],
    }
    report_path = REPO_ROOT / "results" / "m3_exp_a_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    update_results_manifest(
        manifest_path=REPO_ROOT / "results" / "results_manifest.json",
        run_id="m3_exp_a_frozen_logreg",
        repo_root=REPO_ROOT,
        config_hash=sha256_file(folds_path),
        data_manifest_hash=sha256_file(cache_manifest_path),
        seeds=[seed],
        artifacts=[
            {"path": "results/m3_exp_a_report.json", "sha256": sha256_file(report_path)},
            {"path": "results/m3_exp_a_oof.csv", "sha256": sha256_file(oof_csv_path)},
        ],
        notes=(
            "M3 Experiment A: Frozen ImageNet EfficientNet-B0 features + "
            "5-fold balanced Logistic Regression."
        ),
    )
    print(
        f"Exp A Pooled OOF: ref_auroc={pooled_ref['auroc']:.4f} "
        f"[{bootstrap_ci['intervals']['referable_auroc']['ci_low']:.4f}, "
        f"{bootstrap_ci['intervals']['referable_auroc']['ci_high']:.4f}], "
        f"auprc={pooled_ref['auprc']:.4f}, qwk={pooled_mc['quadratic_weighted_kappa']:.4f}, "
        f"macro_f1={pooled_mc['macro_f1']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
