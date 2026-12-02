# RetinaGate Known Limitations & Failure Modes (M1–M7)

This document consolidates every verified technical, statistical, dataset, and browser limitation discovered across Milestones M1–M7 so none are overlooked during M8 evaluation or public inspection.

---

## 1. Dataset & Cohort Limitations (M1, M3)

- **Single-clinic demographic & device homogeneity:** IDRiD (`413` train, `103` test) was captured in a single eye clinic in Nanded, India using a Kowa VX-10 alpha camera (`50°` FOV, `4288 × 2848` JPEG). Generalisation across ethnicities, mydriatic vs. non-mydriatic protocols, handheld cameras, and other FOV cameras is untested.
- **No patient identifiers (`patient_level_separation: false`):** IDRiD does not supply patient IDs or laterality, so left and right eyes from the same patient may straddle folds in our image-level 5-fold CV (`configs/cv_folds_403_seed2026.json`) or between train and test splits.
- **Extreme class imbalance & rare Mild NPDR:** In `effective_train` (`N = 403`), Grade 1 (`Mild NPDR`) has only `18` examples (versus `133` G0, `132` G2, `72` G3, `48` G4 per `configs/idrid_exclusion_manifest.json`), driving modest 5-class Macro F1 (`0.5252`) despite high referable AUROC (`0.9768`).
- **Locked test partitions remain unmeasured (`test_partition_accessed: false`):** Until explicit `APPROVE M8 TEST UNLOCK`, all performance numbers are development-set OOF estimates.

## 2. Model & Training Design Limitations (M3, M5, M6, M7)

- **Protocol deviation (`coral_evaluated: false`):** `docs/PROTOCOL.md` originally specified CORAL ordinal regression, whereas `M3 Exp B` implemented five-class weighted cross-entropy (`docs/PROTOCOL.md` addendum `2026-12-01`).
- **Selection optimism on `N = 403`:** `M3 Exp B` checkpoint selection and M5/M6 OOF analyses share the same `403` development examples; nested LOFO mitigates threshold overfitting (`tau = 0.3143` -> `risk = 0.0312` vs. optimistic pooled `0.0290`) but cannot eliminate model-level selection bias before M8.
- **Single-checkpoint retrain mismatch (`fold_3_best.pt`):** M7 ships Fold-3's checkpoint (trained on `323` images, `best_val_ce_loss = 0.74248`) rather than retraining on all `403` images, avoiding retrain drift while leaving one fold unused for M7 parameters (`results/m6_calibration_selective_report.json`).
- **Referable calibration & conformal deferral:** Nested temperature scaling (`T_f` ~ `1.134`) improves 5-class Brier (`-0.0049`), NLL (`-0.0042`), and top-class ECE (`0.0806 -> 0.0630`) but **does not improve referable ECE** (`0.0490 -> 0.0498`, `delta = +0.0010 [-0.0074, +0.0098]`). Conformal prediction (`M6` optional component) is **`NOT_RUN`**.

## 3. Shift, Abstention & Signal-Heuristic Failures (M5, M6)

- **Synthetic post-downsample degradation testing (`M5`):** Corruptions are controlled synthetic transforms applied at `512 × 512` after FOV cropping—a synthetic degradation test suite rather than real-world OOD optical validation or full-resolution camera captures; mild `s1` blur/contrast/exposure changes are partly attenuated by `512 px` downsampling, and `partial_occlusion_s5` peripheral bands barely affect AUROC (`0.9726` vs. `0.9768`).
- **Over-confident mispredictions under `additive_noise` (`M5` + `M7` Gallery):** Under `additive_noise_s3..s5`, referable AUROC collapses to near-random (`0.5061` at `s4`), yet confidence **rebounds** (`coverage` rises from `0.0223` at `s2` to `0.1787` at `s5`, producing `0.4722` selective risk). The Fold-3 failure case `train/IDRiD_140` (`additive_noise_s4`) illustrates an over-confident misprediction under noise.
- **Signal heuristics blind to Gaussian noise (`M6`):** Non-learned quality heuristics (`is_learned_gradability_model = false`) detect `98.8%–100%` of `s5` blur/defocus/exposure/contrast/glare corruptions, but **flag only `12.5%` of `additive_noise_s5`** because high-frequency noise spikes Laplacian variance (`median ~ 855 -> 50,154.9`). Quality bounds are therefore non-gating informational diagnostics only.

## 4. Explainability & Browser Runtime Limitations (M7)

- **Coarse `16 × 16` CAM maps:** CAM overlays are `32×` downsampled linear class activation maps (`results/m7_explainability_report.json`) showing coarse spatial attribution, not pixel-level lesion segmentation or causal proof.
- **Extreme additive noise numerical sensitivity & Canvas resizing (`M7`):** Decomposing joint 2D `ReduceMean([-1, -2])` nodes into sequential axis-2 and axis-3 1D reductions eliminated the earlier `8.70e-04`–`1.01e-03` WebAssembly SIMD logit drift on real fundus probes (all 4 M7 probes now pass `<= 1.90e-05 <= 1e-4` in Chrome ORT-Web `1.31.1`, while ORT-Python CPU passes `<= 1.895e-05 <= 5e-5`). However, extremely high-variance `additive_noise_s4` (`train/IDRiD_140`) still amplifies float32 depthwise-conv rounding to `0.0276` (`0.162` CAM diff vs. `<= 1.60e-05` clean/blur), and Canvas bilinear interpolation for uploaded PNGs/JPEGs may differ sub-pixel from OpenCV `cv2.INTER_LINEAR`.
- **Canvas bilinear vs. OpenCV resize:** Browser `OffscreenCanvas`/`Canvas2D` interpolation kernels can differ sub-pixel from `cv2.INTER_LINEAR` on real user JPEGs/PNGs compared to the raw binary float32 audit tensors (`reference_io.json`).
- **Desktop Chrome verified only:** E2E verification (`results/m7_browser_e2e_report.json`) ran on Google Chrome `158.0.8127.37` (`darwin arm64`); mobile Safari/Android WASM memory pressure (`~16.6 MB` model + `~14.8 MB` WASM) is unbenchmarked.
