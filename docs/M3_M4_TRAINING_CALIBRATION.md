# RetinaGate — M3 & M4 Training, Calibration, Selective Prediction & Quality Heuristics

**Date:** 2026-11-30
**Branch:** `feat/m3-m4-training-calibration` (from M2 commit `4a0f68e`)
**Scope:** Development-pool (`N = 403`) 5-fold CV experiments and out-of-fold (OOF) calibration/abstention analysis. **Both held-out test views (`102` primary, `103` sensitivity) remain untouched and locked.**

---

## 1. Data Cache & 5-Fold CV Splits (`configs/cv_folds_403_seed2026.json`)

- **Cache (`cache/idrid_512/cache_manifest.json`, git-ignored):** `403` lossless `512 × 512` RGB PNGs (`100.58 MiB`) generated deterministically from `IDRiDAdapter("effective_train")` using `configs/preprocess_spec.json`. Zero excluded records and zero test images enter the cache.
- **Stratified 5-Fold Splits (`seed=2026`):** Stratified on `dr_grade` (`0–4`), yielding 4 folds of `322/81` and 1 fold of `323/80` (`G0: 133`, `G1: 18`, `G2: 132`, `G3: 72`, `G4: 48`; Referable `252`, Non-referable `151`).
- **Fellow-Eye Caveat:** IDRiD provides no patient IDs or laterality labels. These are image-level folds; fellow-eye correlation cannot be excluded and CV estimates may be optimistic.

---

## 2. M3 Model Comparison (5-Fold Pooled OOF, `N = 403`, Image-Level Bootstrap `2,000` Resamples)

- **Pretrained Backbone:** `torchvision.models.efficientnet_b0` (`EfficientNet_B0_Weights.IMAGENET1K_V1`, SHA-256 `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934`).
- **Experiment A (`results/m3_exp_a_report.json`):** Frozen 1280-d penultimate features + `StandardScaler` + balanced `LogisticRegression(C=1.0, max_iter=2000)`.
- **Experiment B (`results/m3_exp_b_report.json`):** End-to-end fine-tuned EfficientNet-B0 with training-fold inverse-frequency weighted 5-class CE (`AdamW`, `lr=3e-4`, `weight_decay=1e-4`, `CosineAnnealingLR`, `8` epochs, `batch_size=4`, `grad_accum_steps=2`, mild train-only flip/±10° rotation/±10% brightness-contrast).
  - **Hardware Adjustment Logged (`results/m3_exp_b_pilot.json`):** Initial `batch_size=8` swapped 8 GB M1 RAM (`2,703.31 s` for 1 epoch). Switching to `batch_size=4` + `grad_accum_steps=2` reduced epoch time to `171.07 s` in pilot (`4,892.6 s` total across all 5 folds × 8 epochs).

| Metric (Pooled OOF `N=403`) | Exp A (Frozen + LogReg) | Exp B (Fine-Tuned EfficientNet-B0) | Delta (`B - A`) |
|---|---:|---:|---:|
| **Referable AUROC [95% CI]** | `0.9751 [0.9591, 0.9879]` | `0.9768 [0.9641, 0.9879]` | `+0.0017` |
| **Referable AUPRC** | `0.9828` | `0.9874` | `+0.0046` |
| **Referable Sens @ Spec>=0.90** | `0.9405` | `0.9563` | `+0.0159` |
| **Referable Sens / Spec (@0.5)** | `0.9405 / 0.9139` | `0.8929 / 0.9735` | `-0.0476 / +0.0596` |
| **5-Class QWK** | `0.8137 [0.7747, 0.8512]` | `0.8181 [0.7738, 0.8553]` | `+0.0044` |
| **5-Class Macro F1** | `0.5359 [0.4776, 0.5938]` | `0.5252 [0.4722, 0.5765]` | `-0.0108` |
| **5-Class Accuracy** | `0.6452 [0.6030, 0.6874]` | `0.6402 [0.6005, 0.6849]` | `-0.0050` |

- **Honest Assessment:** On `N = 403` images, fine-tuning produced only marginal, non-significant ranking differences (`+0.0017` AUROC with overlapping 95% CIs) and slightly lower 5-class Macro F1 (`-0.0108`), with Grade 1 remaining weak in both (`F1 = 0.2857` vs `0.1818`, `n = 18`). However, Exp B achieved substantially better raw multiclass probability calibration (`NLL 0.8012` vs `1.2131`, `Top-class ECE 0.0806` vs `0.1962`).

---

## 3. M4 Calibration, Selective Prediction & Quality Heuristics (`results/m4_calibration_selective_report.json`)

> **Development-Fit Disclaimer:** OOF calibration and risk–coverage metrics below are model-development analyses, not independent validation. Final independent evaluation occurs once on the locked primary test set.

### 3.1 Temperature Scaling (`softmax(z / T)`, 10 equal-mass ECE bins)
- **Exp A:** Pooled `T = 2.483` (nested fold mean `2.483 ± 0.044`). Multiclass NLL improved (`1.2131 -> 0.8785`, nested `0.8794`) and top-class ECE improved (`0.1962 -> 0.0466`, nested `0.0450`), **but referable binary ECE worsened (`0.0271 -> 0.0608`, nested `0.0658`)** because softening 5-class logits shifts summed referable probabilities toward `0.60`.
- **Exp B:** Pooled `T = 1.135` (nested fold mean `1.134 ± 0.020`). Multiclass NLL (`0.8012 -> 0.7960`, nested `0.7968`), top-class ECE (`0.0806 -> 0.0628`, nested `0.0630`), and referable ECE (`0.0490 -> 0.0484`, nested `0.0498`) all improved or held steady.

### 3.2 Selective Prediction (`uncertainty = 1 - |2 * p_referable - 1|`)
- **Exp A (`AURC = 0.0145`):** At `100%` coverage risk is `0.0670` (`27` errors); at `80.1%` coverage risk drops to `0.0155`. Proposed development threshold (`u <= 0.6086`): `84.4%` coverage (`340` answered, `63` abstained), selective risk `0.0294`, sensitivity `0.9773`, specificity `0.9583`.
- **Exp B (`AURC = 0.0149`):** At `100%` coverage risk is `0.0744` (`30` errors); at `80.1%` coverage risk drops to `0.0310`. Proposed development threshold (`u <= 0.2583`): `76.9%` coverage (`310` answered, `93` abstained), selective risk `0.0290`, sensitivity `0.9590`, specificity `0.9913`.

### 3.3 Image-Quality Signal Heuristics (`results/m4_quality_diagnostics_summary.json`)
Non-learned signal heuristics computed at `512 × 512` inside the eroded FOV (`is_learned_gradability_model: false`, kept separate from uncertainty):
- `blur_laplacian_var`: p05 `476.6`, median `855.3`, p95 `1487.5`
- `exposure_mean_luma`: p05 `61.9`, median `98.3`, p95 `124.4`
- `glare_saturated_fraction`: p05 `0.0`, median `0.0167`, p95 `0.0587`
- `framing_fov_area_ratio`: p05 `0.4672`, median `0.5103`, p95 `0.7220`

Figures: `results/figures/m4_reliability_diagram.png`, `results/figures/m4_confidence_histogram.png`, `results/figures/m4_risk_coverage.png`, `results/figures/m4_quality_distributions.png`.
