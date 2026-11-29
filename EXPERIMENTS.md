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
