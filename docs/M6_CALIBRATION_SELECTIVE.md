# RetinaGate M6: Calibration, Selective Abstention & Quality Diagnostics (`M3 Exp B`)

> **Development-Set Analysis Only (`N = 403` OOF):** All calibration fits, uncertainty thresholds, risk–coverage curves, and quality diagnostics below use strictly the `N = 403` effective training OOF predictions (`results/m3_exp_b_oof.csv`) and clean/M5-corrupted development cache. Both locked test partitions (`102` primary test and `103` official test sensitivity) remain unread (`test_partition_accessed: false`). **Conformal prediction is deferred and marked `NOT RUN`.**

---

## 1. Scalar Temperature Scaling (`raw` vs. `pooled` vs. `nested LOFO`)

Source: `results/m6_calibration_selective_report.json` (`10` equal-mass ECE bins, `2,000`-resample grade-stratified bootstrap at `seed = 2026`).

- **Pooled development-fit temperature:** `T = 1.1346` (`1.134606338126036`).
- **Nested leave-one-fold-out temperatures ($T_f$):** `[1.1400, 1.1162, 1.1603, 1.1479, 1.1077]` (`mean = 1.1344`, `std = 0.0196`).

| Calibration Metric | Raw (`T = 1`) | Pooled Dev-Fit (`T = 1.135`) | Nested LOFO OOF [95% CI] | Nested Delta vs. Raw [95% CI] |
|---|---:|---:|---|---|
| **Multiclass NLL** | `0.8012` | `0.7960` | `0.7968 [0.7296, 0.8660]` | `-0.0042 [-0.0128, +0.0040]` |
| **Multiclass Brier** | `0.4528` | `0.4475` | `0.4479 [0.4075, 0.4878]` | `-0.0049 [-0.0086, -0.0010]` |
| **Referable Brier (`grade >= 2`)** | `0.0624` | `0.0619` | `0.0621 [0.0464, 0.0782]` | `-0.0003 [-0.0015, +0.0008]` |
| **Top-Class ECE (10 bins)** | `0.0806` | `0.0628` | `0.0630 [0.0499, 0.1138]` | `-0.0127 [-0.0312, +0.0100]` |
| **Referable ECE (10 bins)** | `0.0490` | `0.0484` | `0.0498 [0.0347, 0.0719]` | `+0.0010 [-0.0074, +0.0098]` |

- **Calibration assessment:** Nested temperature scaling lowers point estimates of multiclass Brier (`-0.0049`, 95% CI excludes zero), multiclass NLL (`-0.0042`, CI crosses zero), and top-class ECE (`0.0806 -> 0.0630`, CI crosses zero), while **nested referable ECE does not improve** (`0.0490 -> 0.0498`, `delta = +0.0010 [-0.0074, +0.0098]`).
- **Retrain-mismatch limitation:** Because M3 Exp B uses 5-fold checkpoints trained on `322–323` images and M7 ships `fold_3_best.pt` without retraining on all `403` images, `T = 1.1346` preserves the same training-size regime while remaining an OOF estimate evaluated once in M8.

---

## 2. Multi-Score Selective Prediction (Image-Level Nested LOFO Evaluation)

To prevent threshold-selection leakage at the image level, for every fold $f \in \{0..4\}$ both $T_f$ and the abstention threshold $\tau_f$ (`coverage >= 0.60`, `selective_risk <= 0.03`; fallback `0.80`) were selected strictly on the other 4 folds and evaluated out-of-sample on fold $f$. Because IDRiD lacks patient/eye identifiers, folds split by image and patient/fellow-eye separation cannot be guaranteed (`patient_level_separation: false`).

### 2.1 Referable DR (`grade >= 2`, Nested Calibrated OOF `N = 403`)

| Uncertainty Score | AURC | E-AURC | Risk @ 90% | Risk @ 80% | Risk @ 70% | Median Nested $\tau_f$ | Nested OOF Cov [95% CI] | Nested OOF Risk [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`referable_boundary`** (`1 - \|2p - 1\|`, **Primary**) | `0.0150` | `0.0123` | `0.0523` | `0.0310` | `0.0177` | `0.3143` | `0.7940 [0.7568, 0.8337]` | `0.0312 [0.0151, 0.0510]` |
| **`binary_referable_entropy_norm`** | `0.0150` | `0.0123` | `0.0523` | `0.0310` | `0.0177` | `0.6274` | `0.7940 [0.7568, 0.8337]` | `0.0312 [0.0151, 0.0510]` |
| **`predictive_entropy_norm`** (5-class) | `0.0303` | `0.0275` | `0.0689` | `0.0588` | `0.0459` | `0.6696` | `0.7345 [0.6948, 0.7742]` | `0.0608 [0.0348, 0.0873]` |
| **`max_prob_complement`** (`1 - max_k p_k`) | `0.0345` | `0.0317` | `0.0689` | `0.0619` | `0.0565` | `0.5084` | `0.7990 [0.7593, 0.8337]` | `0.0621 [0.0377, 0.0892]` |

- **Optimism gap observed (`pooled` vs `nested`):** Under pooled M4/dev selection (`tau = 0.2583`), in-sample selective risk appeared to be `0.0290` at `0.7692` coverage. Under strict nested LOFO selection (`per-fold taus = [0.2479, 0.3702, 0.3565, 0.2509, 0.3143]`, `median = 0.3143`), true out-of-sample coverage is `0.7940` (`320/403`) and selective risk is `0.0312` (`10/320` errors; `sens = 0.9550`, `spec = 0.9917`).
- **5-class multiclass selective prediction (secondary):** On 5-class grade accuracy (`cov100_risk = 0.3598`), `max_prob_complement` yields `AURC = 0.1638` (`E-AURC = 0.0991`, `cov80_risk = 0.2755`) and `predictive_entropy_norm` yields `AURC = 0.1686` (`E-AURC = 0.1039`, `cov80_risk = 0.2724`). Because 5-class entropy and `1 - max_prob` conflate within-referable grade ambiguity (`G2` vs `G3`) with `G1`/`G2` boundary uncertainty, `referable_boundary` produces roughly half the referable AURC (`0.0150` vs `0.0303–0.0345`).

---

## 3. Quality Diagnostics & Corrupted Probe (`results/m6_quality_corruption_probe.csv`)

Non-learned signal heuristics (`is_learned_gradability_model: false`) were computed on clean `N = 403` and across a deterministic grade-stratified probe of `80` dev images × `51` M5 conditions (`4,080` rows), joined with `m5_predictions_oof.csv.gz` (`calibrated_nested_primary`, threshold `0.31427`). Using clean `p05`/`p95` bounds (`blur_laplacian_var < 476.61`, `exposure_mean_luma` outside `[61.91, 124.41]`, `glare_saturated_fraction > 0.0587`):

- **Clean slice (`80` images):** Quality flag rate `0.1875`; uncertainty-only coverage `0.8250` (`risk = 0.0303`) vs. joint coverage `0.7125` (`risk = 0.0351`).
- **Corrupted probe (`4,000` rows across `10` families × `5` severities):** Uncertainty-only coverage `0.5075` (`risk = 0.0296`) vs. joint quality+uncertainty coverage `0.1638` (`risk = 0.0336`, quality flag rate `0.7303`).
- **Failure modes documented transparently:**
  1. Across `gaussian_blur_s5`, `motion_blur_s5`, `defocus_s5`, `under_exposure_s5`, `low_contrast_s5`, and `synthetic_glare_s5`, the clean `p05`/`p95` bounds flag `98.8%–100%` of images (`joint_coverage = 0.0`).
  2. However, under **`additive_noise_s5`**, `blur_laplacian_var` spikes from ~`855` (clean median) to `50,154.9` rather than dropping, so the blur/exposure/glare rule flags only `12.5%` of noisy images (`uncertainty_only_risk = 0.3684` vs `joint_risk = 0.2941` at `0.2125` coverage). Therefore, the `p05`/`p95` quality diagnostics are frozen strictly as transparent **informational signal indicators**, not hard clinical rejection gates.

---

## 4. Conformal Prediction Status & Frozen Configuration

- **Conformal prediction:** **NOT RUN** (deferred in M6 fast-path scope per `docs/PROTOCOL.md` `2026-12-01` addendum; `conformal_prediction.status = "NOT_RUN"`, no conformal guarantees claimed).
- **Frozen policy:** [configs/m6_frozen_policy.json](../configs/m6_frozen_policy.json) (`temperature = 1.134606338126036`, `primary_score = referable_boundary`, `frozen_threshold_nested_median = 0.31426977228223696`, selected deployment checkpoint `artifacts/m3_exp_b/fold_3_best.pt` SHA-256 `da96918412150b7d47222c1f6add5bca6801588b1b795a0ff2c2e451d5be89f6`).
- **Artifacts:** `results/m6_calibration_selective_report.json`, `results/m6_oof_predictions.csv`, `results/m6_quality_corruption_probe.csv`, `results/figures/m6_calibration_selective.png`, registered in `results/results_manifest.json` (`run_id: m6_calibration_selective`).
