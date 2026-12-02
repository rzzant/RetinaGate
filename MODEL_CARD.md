# RetinaGate Model Card (`M3 Exp B Fold-3 FP32`)

> **Research Prototype Only:** RetinaGate is a research evaluation system for retinal image quality uncertainty and selective abstention. It **does not diagnose** disease, is not cleared or approved for patient care, and must not be used for clinical decisions or triage.

---

## 1. Model Details

- **Model Name / Checkpoint:** `retinagate_exp_b_fold3_fp32` (`artifacts/m3_exp_b/fold_3_best.pt` -> `artifacts/m7_final/retinagate_exp_b_fold3_fp32.onnx`)
- **Checkpoint SHA-256:** `da96918412150b7d47222c1f6add5bca6801588b1b795a0ff2c2e451d5be89f6`
- **ONNX SHA-256 & Size:** `723b4e59f18d2915a0a8185d4c88480ce606c5fe1a80cdca6ebe4f9aee6d8156` (`16,609,116` bytes / `15.840 MiB`, opset 18, FP32)
- **Backbone & Objective:** `torchvision.models.efficientnet_b0` fine-tuned for 8 epochs (`batch_size=4`, `grad_accum=2`, `lr=3e-4`, Apple MPS) with 5-class inverse-frequency weighted cross-entropy over ICDR DR grades `[0, 1, 2, 3, 4]`. Note: `docs/PROTOCOL.md` originally planned CORAL ordinal regression; weighted cross-entropy (`coral_evaluated: false`) is the implemented and evaluated M3/M5/M6/M7 model per the dated protocol addendum.
- **Outputs & Decision Layer:**
  - Model outputs: raw 5-class `logits [1, 5]` and exact linear `cam_maps [1, 5, 16, 16]`.
  - Calibration (`configs/m6_frozen_policy.json`): scalar temperature `T = 1.134606338126036` (pooled OOF fit across all 5 folds; approximate when applied to single-fold Fold-3 checkpoint).
  - Referable estimate (`grade >= 2`): $P_{\mathrm{ref}} = \sum_{k=2}^{4} p_k$.
  - Selective abstention score: `referable_boundary` ($u = 1 - |2 P_{\mathrm{ref}} - 1|$), abstaining (`ABSTAIN`) when $u > \tau = 0.31426977228223696$ (median of nested LOFO fold thresholds across all 5 folds; approximate for standalone Fold 3).

## 2. Intended Research Use & Out-of-Scope Uses

- **Intended Use:** Offline research demonstration and empirical benchmark of controlled synthetic degradation testing (`512 × 512` transforms, not real-world OOD optical validation), calibration behaviour, and selective abstention on publicly shared fundus images (`IDRiD`, `CC BY 4.0`).
- **Out-of-Scope Uses:** Screening patients, replacing eye exams, clinical workflow triage, pathology grading for medical records, or extrapolating without domain-shift validation beyond Kowa VX-10 alpha `50°` FOV photography from Nanded, India (`IDRiD`).

## 3. Training & Development Data (`effective_train`, `N = 403`)

- **Dataset & Gallery Attribution:** IDRiD — Indian Diabetic Retinopathy Image Dataset (Porwal et al., DOI `10.21227/H25W98`, Zenodo record `17219542`, License `CC BY 4.0`). All development gallery examples in `results/m7_gallery/` and web UI derive exclusively from IDRiD `effective_train` Fold 3 under `CC BY 4.0` attribution.
- **Split & Exclusions (`configs/idrid_exclusion_manifest.json`):** From `413` train and `103` official test images, `10` visually inspected overlap/duplicate pairs within train (`9`) and `1` near-duplicate/duplicate link (`train-test`) yielded `403` `effective_train` images, `102` `primary_test` images, and `103` `official_test_sensitivity` images.
- **Shipped Fold-3 Regime & Selection Criterion:** Selected checkpoint `fold_3_best.pt` was chosen strictly from development 5-fold CV data only by the pre-registered criterion (`lowest_val_ce_loss = 0.74248`, `best_epoch = 5`, trained on `323` images with `80` held out in Fold 3) with zero test access. Per `docs/PROTOCOL.md` (`2026-12-01` addendum), no retraining on all `403` images was performed in M7.
- **Test Status & M8 Lock Safeguards:** Both `primary_test` (`102`) and `official_test_sensitivity` (`103`) remain **locked** (`test_partition_accessed: false`). The M8 pipeline (`src/retinagate/evaluation/m8_eval.py`, `scripts/evaluate_test.py`) is implemented and verified solely on synthetic image fixtures; it enforces all six independently pinned SHA-256 hashes, read-only preflight, and an exclusive `O_CREAT | O_EXCL` one-shot lock (`results/m8_test_lock.json`) with zero self-authorizing resume or rerun flags.

## 4. Development Cross-Validation Performance (`N = 403` Pooled/Nested OOF Only)

> These `N = 403` OOF numbers summarize the 5-fold M3 Exp B cross-validation procedure (`results/m6_calibration_selective_report.json` / Evidence page) and are **not** standalone metrics of the shipped single-fold Fold-3 checkpoint (`fold_3_best.pt`), nor are they held-out test metrics. Both `T = 1.1346` and `tau = 0.3143` come from pooled/nested OOF logits across all 5 folds and are approximate for single-fold Fold 3. M3 model selection and M5/M6 analyses reused the `403`-image development pool.

- **Clean Discrimination (M3 Exp B / M5 `raw_primary`):** Referable AUROC `0.9768 [0.9641, 0.9879]`, AUPRC `0.9874`, 5-class accuracy `0.6402 [0.6005, 0.6849]`, QWK `0.8181 [0.7738, 0.8553]`, Macro F1 `0.5252`.
- **Clean Calibration (M6, raw -> nested LOFO `T_f`):** Multiclass NLL `0.8012 -> 0.7968 [0.7296, 0.8660]`, Multiclass Brier `0.4528 -> 0.4479 [0.4075, 0.4878]`, Top-Class ECE `0.0806 -> 0.0630 [0.0499, 0.1138]`, Referable ECE `0.0490 -> 0.0498 [0.0347, 0.0719]`.
- **Image-Level Nested LOFO Selective Prediction (M6 `referable_boundary`, median `tau = 0.3143`):** AURC `0.0150` (`E-AURC = 0.0123`), coverage `0.7940 [0.7568, 0.8337]`, selective risk `0.0312 [0.0151, 0.0510]`, selective sensitivity `0.9550`, specificity `0.9917` (nested at image level; patient/fellow-eye separation cannot be guaranteed because IDRiD lacks patient IDs).
- **Conformal Prediction:** **NOT RUN** (deferred in M6; no distribution-free finite-sample coverage guarantee is claimed).
- **Controlled Corruption Stress (`N = 20,553` OOF predictions, M5):**
  - Clean `s0` referable AUROC `0.9768` drops to `0.5061` (`additive_noise_s4`), `0.7682` (`motion_blur_s5`), `0.7686` (`jpeg_compression_s5`), `0.8771` (`defocus_s5`), `0.8896` (`low_contrast_s5`), and `0.8948` (`gaussian_blur_s5`).
  - Under `additive_noise_s3..s5`, uncertainty abstention fails reliably: coverage rebounds from `0.0223` (`s2`) to `0.1787` (`s5`) with `0.4722` selective risk.

## 5. Explainability, Runtime Parity & Caveats

- Exact CAM maps (`16 × 16`) passed the M7 parameter-randomisation sanity check (`|r|`: `1.000 -> 0.361` head randomised, `0.099` full randomised), showing coarse supporting regions rather than lesion segmentations.
- Python PyTorch vs. ORT-Python CPU parity passes `<= 5e-5` (`max 1.895e-05`) on all M7 probes. Following `_split_spatial_reducemean_2d` decomposition of 2D Squeeze-and-Excitation `ReduceMean` ops, Chrome ORT-Web (`1.31.1`) passes strict `<= 1e-4` raw-logit parity on **every** probe (`dev_g0 = 1.097e-05`, `dev_g2 = 5.782e-06`, `dev_g4 = 5.484e-06`, `synthetic_noise = 1.901e-05`; `197–246 ms` inference) and rejects `+1e-3` perturbations (`1.384e-02`). Extreme `additive_noise_s4` (`train/IDRiD_140`) exhibits `0.0276` ORT-Python vs. PyTorch logit difference due to high-variance pixel inputs.
- See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) for all data, algorithmic, and deployment constraints.
