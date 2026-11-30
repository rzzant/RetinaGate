# RetinaGate — Experiment Log (`EXPERIMENTS.md`)

All metrics and timings below trace directly to JSON artifacts in `results/` and `results/results_manifest.json`.

| Run ID | Milestone | Status | Key Recorded Evidence | Artifact |
|---|---|---|---|---|
| `m1_idrid_verification` | M1 | Verified | Zenodo `17219542` (`cc-by-4.0`), `516` images (`413` train / `103` test) | `results/m1_idrid_verification.json` |
| `m1_canonical_check` | M1 | Verified | IEEE DataPort `10.21227/H25W98` SHA-256 identical to Zenodo (`8a9f4752...e4d8c`) | `results/m1_canonical_check.json` |
| `m1_duplicate_inspection` | M1 | Verified | Effective train `403`, primary test `102`, sensitivity official test `103` | `results/m1_exclusion_summary.json` |
| `m2_onnx_smoke_export` | M2 (Phase C/D) | Passed (Random Init) | EfficientNet-B0 `[1,3,512,512]` -> `[1,5]`, opset 18, `15.703 MiB`, PyTorch vs ORT `max_abs_diff=0.0` (see parity audit for `~2e-14` attenuation note) | `results/m2_onnx_smoke_report.json` |
| `m2_browser_onnx_smoke` | M2 (Phase E/F) | Passed (Random Init) | Chrome `158.0.8127.37`, `onnxruntime-web 1.31.1` (published `2026-10-26`) WASM (`numThreads=1`), load `3872.7 ms`, cold `635.3 ms`, median `470.8 ms`, P95 `921.7 ms`, `0` external requests | `results/m2_browser_smoke_report.json` |
| `m2_parity_audit` | M2 (Audit) | Passed | 3 inputs (`noise`, `gradient`, `synthetic_disc`), 1280-d features & O(1) logits (`max_abs <= 3.46e-6` across PyTorch/ORT-Py/Chrome), `+1e-3` negative control fails (`8.43e-4 > 1e-4`) | `results/m2_parity_audit.json` |
| `m2_training_smoke` | M2 (Phase G) | Pipeline Smoke Only | `8` effective train images, `1` epoch, `mps`, `2` finite steps in `52.098 s` (not a model performance experiment) | `results/m2_training_smoke_report.json` |
| `m3_dev_cache_512` | M3 (Phase A) | Verified | `403` lossless `512x512` RGB PNGs (`100.58 MiB`) from `effective_train` | `results/m3_cache_summary.json` |
| `m3_cv_folds` | M3 (Phase B) | Verified | 5-fold stratified CV on `403` images (`seed=2026`, image-level, fellow-eye caveat) | `results/m3_cv_folds_summary.json` |
| `m3_exp_a_frozen_logreg` | M3 (Exp A) | Complete (OOF) | Frozen ImageNet EfficientNet-B0 + balanced LogReg: `ref_auroc=0.9751 [0.9591, 0.9879]`, `auprc=0.9828`, `qwk=0.8137`, `macro_f1=0.5359` | `results/m3_exp_a_report.json` |
| `m3_exp_b_finetuned_efficientnet_b0` | M3 (Exp B) | Complete (OOF) | Fine-tuned ImageNet EfficientNet-B0 (`bs=4, accum=2, 8 ep, mps, 4892.6s`): `ref_auroc=0.9768 [0.9641, 0.9879]`, `auprc=0.9874`, `qwk=0.8181`, `macro_f1=0.5252` | `results/m3_exp_b_report.json` |
| `m4_calibration_selective` | M4 (Phase E–G) | Dev-Fit Analysis | Exp A `T=2.483` (`ece_ref 0.0271->0.0608`, `AURC=0.0145`, `84.4%` cov @ `0.0294` risk); Exp B `T=1.135` (`ece_ref 0.0490->0.0484`, `AURC=0.0149`, `76.9%` cov @ `0.0290` risk) | `results/m4_calibration_selective_report.json` |
| `m4_quality_diagnostics` | M4 (Phase H) | Verified (Heuristics) | Non-learned blur/exposure/glare/framing percentiles across `403` cached images (`is_learned_gradability_model=false`) | `results/m4_quality_diagnostics_summary.json` |
