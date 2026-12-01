# RetinaGate M7: Final FP32 ONNX Export, Exact CAM Explainability & Browser Application

> **Development-Build Documentation:** All ONNX weights, calibration parameters ($T = 1.1346$), and uncertainty thresholds ($\tau = 0.3143$) documented here are frozen from development cross-validation (`effective_train`, `N = 403`). Both locked IDRiD test sets (`102` primary, `103` official sensitivity) remain unread (`test_partition_accessed: false`).

---

## 1. Phase A — Single-Checkpoint FP32 ONNX Export (`results/m7_onnx_report.json`)

Per `docs/PROTOCOL.md` (`2026-12-01` addendum), M7 exports the existing M3 Exp B checkpoint (`artifacts/m3_exp_b/fold_3_best.pt`) without retraining on all `403` images, preserving training-regime fidelity while using Fold-3 dev examples as clean gallery references and keeping clean test partitions untouched:

- **Checkpoint (`fold=3`):** `artifacts/m3_exp_b/fold_3_best.pt`, SHA-256 `da96918412150b7d47222c1f6add5bca6801588b1b795a0ff2c2e451d5be89f6`, `best_val_ce_loss = 0.74248`.
- **Dual-Output Architecture (`EfficientNetB0WithCAM`):** Emits `logits [1, 5]` (ICDR DR grades `[0, 1, 2, 3, 4]`) and exact `cam_maps [1, 5, 16, 16]` via `1 × 1` convolution using the linear head weights over the `16 × 16` backbone feature map (`mean(cam_maps, (-2, -1)) + bias == logits` within `<= 1.43e-6`).
- **Exported Binary:** `artifacts/m7_final/retinagate_exp_b_fold3_fp32.onnx`, **opset `18`**, self-contained (`external_data=False`), **`16,609,116` bytes (`15.840 MiB <= 25 MiB` Cloudflare Pages static limit)**, SHA-256 `723b4e59f18d2915a0a8185d4c88480ce606c5fe1a80cdca6ebe4f9aee6d8156`. FP16/INT8 quantization was deferred because FP32 fits within `25 MiB`.
- **2D Spatial `ReduceMean` Numerical Precision Fix (`_split_spatial_reducemean_2d`):** Initial Chrome WASM audits measured `8.70e-04`–`1.01e-03` raw-logit drift on real retinal images (vs. `5.94e-05` on `synthetic_noise`), isolated by layer-by-layer tracing to `node_mean` (the first `256 × 256` Squeeze-and-Excitation `ReduceMean([-1, -2])` op jumping from `1.67e-05` to `4.52e-03` under linear 65,536-term WebAssembly float32 summation). Decomposing joint 2D `ReduceMean` nodes into consecutive axis-`2` then axis-`3` 1D reductions (`<= 256` sequential additions per accumulator) keeps weights and unmodified PyTorch reference outputs identical while reducing Chrome WASM drift by `~100×` into strict `1e-4` parity without weakening any tolerance.
- **Python PyTorch vs. ORT-Python CPU Parity (`tol = 5e-5`):**
  - `dev_g0` (`train/IDRiD_139`, G0): `max_abs_logit_diff = 1.073e-05` (**Passed**)
  - `dev_g2` (`train/IDRiD_003`, G2): `max_abs_logit_diff = 5.484e-06` (**Passed**)
  - `dev_g4` (`train/IDRiD_005`, G4): `max_abs_logit_diff = 5.603e-06` (**Passed**)
  - `synthetic_noise`: `max_abs_logit_diff = 1.895e-05` (**Passed**)
  - `+1e-3` negative control on `synthetic_noise`: `max_abs_diff = 1.385e-02 > 1e-4` (**Rejected as required**)

---

## 2. Phase B — Exact CAM Explainability & Failure Gallery (`results/m7_explainability_report.json`)

- **Parameter Randomisation Sanity Check (`n = 8` Fold-3 images):**
  - Baseline trained CAM self-correlation: `|r| = 1.000`.
  - Classifier head randomised: `mean |r| = 0.361`, `mean Spearman |rho| = 0.273`, `mean top-20% IoU = 0.303`.
  - Full network randomised: `mean |r| = 0.099`, `mean Spearman |rho| = 0.083`, `mean top-20% IoU = 0.155`.
  - Result: **`sanity_check_passed = true`**.
- **Scope Caveat:** `16 × 16` spatial resolution (`32×` downsampling of `512 × 512`) visualizes coarse image regions supporting the predicted logit; it is an attention map, not lesion-level microaneurysm or exudate localisation.
- **Development Gallery (`results/m7_gallery/`, `results/figures/m7_failure_gallery.png`):** `8` clean and M5-corrupted Fold-3 examples (`train/IDRiD_*` IDRiD CC BY 4.0) covering clean G0/G2/G4 successes (`train/IDRiD_255`, `train/IDRiD_048`, `train/IDRiD_392`), clean borderline abstention (`success_clean_abstained` on `train/IDRiD_153`, `u = 0.9520`), blur caught abstention (`failure_gaussian_blur_s4` on `train/IDRiD_300`, `u = 0.3587`), clean referable FP (`train/IDRiD_203`), clean multiclass FN caught by abstention (`train/IDRiD_311`, `u = 0.4141`), and an over-confident misprediction under `additive_noise_s4` (`train/IDRiD_140`, `u = 0.0`, where severe high-frequency pixel variance still produced `0.0276` PyTorch-vs-ORT CPU logit drift vs. `<= 1.60e-05` across all other 7 gallery examples).

---

## 3. Phase C — Four-Page Browser Application (`web/`, `results/m7_browser_e2e_report.json`)

- **Stack & Offline Architecture:** React 19 + TypeScript + Vite `8.4.0` + `onnxruntime-web 1.31.1` (`ort-wasm-simd-threaded.wasm`, `numThreads = 1`) running inside a module Web Worker (`web/src/worker/inferenceWorker.ts`) backed by a same-origin static Service Worker (`web/public/sw.js`) and strict security headers (`web/public/_headers`, CSP meta in `web/index.html`).
- **Four Pages:** Home (`#/`), Try it (`#/try` — local canvas FOV crop/pad/normalize, calibrated softmax probabilities, non-learned signal quality badges, `referable_boundary` abstention gate, interactive `16 × 16` CAM toggle, recoverable invalid-file error alert), Evidence (`#/evidence` — M5 51-condition family selector & 16 attributed Fold-3 gallery cards), and Method, Data & Limitations (`#/method`).
- **Automated Playwright E2E Verification (`npm --prefix web run verify`, Google Chrome `158.0.8127.37`, `darwin arm64`):**
  - `e2e_passed: true`
  - **Privacy & Network:** `42` online GET requests, `0` external requests, `0` non-GET requests, `0` failed requests, `0` HTTP errors, `0` console/page errors; `localStorage = 0`, `sessionStorage = 0`, `indexedDB = 0`.
  - **UI & Inference Flows:** CSP verified, disclaimer verified, keyboard (`Tab`/`Enter`) & route navigation verified, `16/16` gallery PNGs loaded, Grade 4 PNG upload inferred (`P_ref = 98.3%`, `ANSWER u = 0.0349`, CAM canvas rendered), Grade 0 sample inferred (`P_ref = 6.0%`), corrupted payload triggered accessible `[role="alert"]`, offline Service Worker reload + sample inference succeeded (`ANSWER u = 0.1195`).
  - **Strict Browser Parity Audit (`?audit=1`, `tolerance = 1e-4`):**
    - `dev_g0` (`246.2 ms`): Chrome WASM vs PyTorch `1.097e-05 <= 1e-4`, vs ORT-Py `2.116e-06 <= 1e-4` (**Strict `1e-4` Passed**).
    - `dev_g2` (`210.1 ms`): Chrome WASM vs PyTorch `5.782e-06 <= 1e-4`, vs ORT-Py `5.007e-06 <= 1e-4` (**Strict `1e-4` Passed**).
    - `dev_g4` (`211.5 ms`): Chrome WASM vs PyTorch `5.484e-06 <= 1e-4`, vs ORT-Py `3.681e-06 <= 1e-4` (**Strict `1e-4` Passed**).
    - `synthetic_noise` (`197.2 ms`): Chrome WASM vs PyTorch `1.901e-05 <= 1e-4`, vs ORT-Py `6.825e-06 <= 1e-4` (**Strict `1e-4` Passed**).
    - `+1e-3` perturbation negative control on `synthetic_noise`: `vsCleanPyTorch = 1.384e-02 > 1e-4` (**Rejected as required**, `vsPerturbedPyTorch = 1.442e-05`).
    - All calibrated probabilities agree within `<= 3.65e-06` (`P_ref` `<= 1.99e-06`), with `100%` grade and abstention decision agreement across every probe.
