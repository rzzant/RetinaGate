# RetinaGate M8 Held-Out Test Evaluation Results (`results/m8/m8_test_report.json`)

> **Research Prototype Only:** This evaluation is a **research-only prototype**, is not medical-device cleared or approved, **does not diagnose** disease, and must never be used for clinical care or diagnosis.

---

## 1. Run Provenance & Frozen Policy

- **Source Artifact:** [m8_test_report.json](../results/m8/m8_test_report.json) (lock: [m8_test_lock.json](../results/m8_test_lock.json), predictions: `results/m8/m8_test_predictions.csv`, SHA-256 preserved untouched).
- **Commit / Seed / Parity:** `git_sha = 8ac2a8be9468e38880fc24da6349cb453d206e25`, `seed = 2026`, `test_partition_accessed = true`, `synthetic_fixture_run = false`, clean PyTorch-vs-ORT-CPU `max_logit_diff = 2.480e-05` (`<= 5e-5`).
- **Model & Frozen Decision Layer (`configs/m6_frozen_policy.json`):**
  - **Model:** Single Fold-3 checkpoint `artifacts/m3_exp_b/fold_3_best.pt` (`M3 Exp B` 5-class weighted cross-entropy, `coral_evaluated = false`, `retrained_on_all_403 = false`).
  - **OOF-Derived Policy (Approximate for Fold 3):** Scalar temperature `T = 1.134606338126036` and `referable_boundary` threshold $\tau = 0.31426977228223696$ were fit from 5-fold pooled/nested OOF logits (`N = 403`) in M6, making them approximate when applied to the single Fold-3 checkpoint.
  - **Conformal Prediction:** **NOT RUN** (`coverage_guarantee_claimed = false`).

---

## 2. Clean Primary (`N = 102`) vs. Official Sensitivity (`N = 103`) Results

All 95% confidence intervals are `2,000`-resample DR-grade-stratified image-level bootstraps (`seed = 2026`). Small sample sizes (`102` / `103`) produce wide intervals.

| Metric (Calibrated `T = 1.1346` unless noted) | `primary_test` (`N = 102`, 63 Ref / 39 Non-Ref) | `official_test_sensitivity` (`N = 103`, +`test/IDRiD_064`) |
|---|---|---|
| **Referable AUROC [95% CI]** | `0.9296 [0.8714, 0.9760]` | `0.9283 [0.8690, 0.9744]` |
| **Referable AUPRC [95% CI]** | `0.9688 [0.9427, 0.9893]` | `0.9681 [0.9413, 0.9884]` |
| **Referable Sens / Spec (`P >= 0.5`)** | `0.8254` (`52/63`) / `1.0000` (`39/39`) | `0.8125` (`52/64`) / `1.0000` (`39/39`) |
| **Sens @ 90% Spec / Spec @ 90% Sens** | `0.8889` / `0.7949` | `0.8750` / `0.7949` |
| **5-Class Accuracy [95% CI]** | `0.6176 [0.5490, 0.6863]` | `0.6117 [0.5437, 0.6893]` |
| **5-Class QWK [95% CI] / Macro F1** | `0.6757 [0.5621, 0.7767]` / `0.5011` | `0.6681 [0.5532, 0.7725]` / `0.4880` |
| **Selective Coverage (`u <= 0.3143`) [95% CI]** | `0.6961 [0.5980, 0.7745]` (`71/102`) | `0.6893 [0.6019, 0.7670]` (`71/103`) |
| **Selective Risk (`u <= 0.3143`) [95% CI]** | `0.0704 [0.0149, 0.1304]` (`5/71` errors) | `0.0704 [0.0152, 0.1370]` (`5/71` errors) |
| **Selective Referable Sens / Spec** | `0.8958` / `1.0000` | `0.8958` / `1.0000` |
| **`referable_boundary` AURC / E-AURC** | `0.0461` / `0.0403` | `0.0479` / `0.0411` |
| **Quality Heuristic Flag Rate / Joint Risk** | `0.1569` (`cov=0.6176`, `risk=0.0794`) | `0.1553` (`cov=0.6117`, `risk=0.0794`) |

- **Dev-to-Test Generalisation Drop:** Compared against M3/M6 pooled OOF development estimates (`AUROC = 0.9768`, `QWK = 0.8181`, `selective_risk = 0.0312` at `0.7940` coverage), clean test discrimination drops sharply (`AUROC = 0.9296`, `QWK = 0.6757`, `selective_risk = 0.0704` at `0.6961` coverage), consistent with small-cohort variance, single-fold deployment, and development CV optimism without patient separation.
- **Quarantined Case Impact:** Including `test/IDRiD_064` (`DR=3`) slightly lowers AUROC (`0.9296 -> 0.9283`), referable sensitivity (`0.8254 -> 0.8125`), and QWK (`0.6757 -> 0.6681`) because that duplicate case was missed at clean screening.

---

## 3. Calibration Trade-offs (`T = 1.0` Raw vs. `T = 1.1346` Calibrated)

| Metric | Primary Raw | Primary Calibrated (`T=1.1346`) | Sensitivity Raw | Sensitivity Calibrated (`T=1.1346`) |
|---|---:|---:|---:|---:|
| **Multiclass NLL** | `1.0631` | `1.0349` | `1.0878` | `1.0571` |
| **Multiclass Brier** | `0.5413` | `0.5370` | `0.5485` | `0.5439` |
| **Top-Class ECE (10 bins)** | `0.1651` | `0.1541` | `0.1679` | `0.1547` |
| **Referable Brier** | `0.0915` | `0.0918` | `0.0959` | `0.0959` |
| **Referable ECE (10 bins)** | `0.0990` | **`0.1043`** (worsened) | `0.0909` | **`0.0964`** (worsened) |

Consistent with M6 development observations, mild multiclass softmax smoothing (`T = 1.1346`) improves multiclass NLL, Brier, and top-class ECE, **but worsens binary referable ECE on both test views** (`0.0990 -> 0.1043` primary; `0.0909 -> 0.0964` sensitivity) and leaves referable discrimination unchanged (`AUROC = 0.9296`).

---

## 4. Multiclass Confusion & Grade 3 / Grade 4 Weakness

On `primary_test_clean` (`N = 102`), 5-class grading shows severe under-staging of advanced proliferative/severe NPDR:
- **Grade 0 (`n = 34`):** precision `0.7333`, recall **`0.9706`** (`33/34`), F1 `0.8354`.
- **Grade 1 (`n = 5`):** precision `0.6667`, recall **`0.4000`** (`2/5`), F1 `0.5000` (very small support).
- **Grade 2 (`n = 32`):** precision `0.5116`, recall **`0.6875`** (`22/32`), F1 `0.5867` (`7/32` under-called as G0).
- **Grade 3 (`n = 18`):** precision `0.5000`, recall **`0.1667`** (`3/18`), F1 `0.2500` — **`13/18` severe NPDR images are under-predicted as Grade 2** (`1` as G0, `1` as G4).
- **Grade 4 (`n = 13`):** precision `0.6000`, recall **`0.2308`** (`3/13`), F1 `0.3333` — **`7/13` proliferative DR cases are under-predicted as Grade 2** and **`2/13` are missed as Grade 0**. (On `official_test_sensitivity`, Grade 3 recall drops further to **`0.1579`**, `3/19`.)

---

## 5. Synthetic Corruptions, Severe Additive-Noise Failure & Heuristic Gap (`50` Conditions × `102`)

> **Qualification:** The 50 corrupted conditions apply controlled synthetic transforms at standardized `512 × 512` resolution. They test model behavior under synthetic pixel degradations and do **not** establish real-world out-of-distribution (OOD) clinical camera robustness.

- **Blur, Contrast, Glare & Compression Regimes:** Across `gaussian_blur_s3..s5`, `defocus_s3..s5`, `motion_blur_s2..s5`, `low_contrast_s5`, `synthetic_glare_s4..s5`, and `jpeg_compression_s4..s5`, uncertainty abstention drops coverage cleanly (`0.0196–0.4020`, `0.0000` answered errors), while clean `p05`/`p95` heuristics flag `68.6%–100%` of inputs. Under `under_exposure_s5` and `over_exposure_s5`, selective risk remains `0.0500`–`0.0667` (`98.0%–100%` heuristic flag rate).
- **Critical Confident Failure Under `additive_noise`:**
  - Referable AUROC collapses to **`0.5024` (`s3`)**, **`0.4497` (`s4`)**, and **`0.4367` (`s5`)**; QWK falls to **`-0.0799` (`s4`)** and **`-0.0797` (`s5`)**, and referable ECE climbs to **`0.2906` (`s5`)**.
  - On `additive_noise_s4`, `sensitivity_at_specificity_90` is **`0.0`** with `threshold_at_specificity_90 = null` (`threshold_at_specificity_90_status = "all_negative_roc_sentinel"`).
  - Instead of monotonically abstaining, coverage **rebounds** from **`0.0000` (`s2`)** to **`0.3725` (`s3`)**, **`0.4706` (`s4`)**, and **`0.3627` (`s5`)**, driving selective risk on answered predictions to **`0.3684` (`s3`)**, **`0.3958` (`s4`)**, and **`0.4595` (`s5`)**.
- **Quality-Heuristic Gap Confirmed on Held-Out Data:** Because high-frequency Gaussian noise inflates Laplacian variance rather than attenuating edges, the non-learned blur/exposure/glare bounds **flag only `8.8%–16.7%` of `additive_noise` captures** (`11.8%` at `s4`, `16.7%` at `s5`). Even joint quality + uncertainty filtering leaves coverage at `0.4216` (`risk = 0.3488`) on `s4` and `0.2941` (`risk = 0.4333`) on `s5`. On clean `primary_test`, joint heuristic filtering lowered coverage (`0.6961 -> 0.6176`) while raising risk slightly (`0.0704 -> 0.0794`), showing those non-learned heuristics are informational indicators only, not reliable error detectors.

---

## 6. Research Limitations

1. **Not Medical-Device Validated & Research-Only:** Evaluated strictly as a research benchmark; **does not diagnose** disease and is unsuitable for clinical decisions or triage.
2. **Small Single-Center Cohort & Fellow-Eye Confounding:** IDRiD (`102`/`103` test) comes from a single Indian clinic and Kowa VX-10 alpha camera (`50°` FOV) with no patient/laterality IDs (`patient_level_separation = false`).
3. **Protocol Deviations & Deferrals Preserved:** Trained with 5-class weighted CE rather than CORAL (`coral_evaluated = false`); shipped un-retrained Fold-3 (`fold_3_best.pt`) using OOF-approximated `T`/`tau`; Conformal Prediction remains **`NOT RUN`**.
4. **Synthetic Post-Downsample Corruptions Only:** Cannot extrapolate directly to optical haze, motion streak, media opacity, or cross-vendor domain shifts.
