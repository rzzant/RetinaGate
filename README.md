# RetinaGate

**Trustworthy retinal screening research under image-quality uncertainty.**

RetinaGate investigates whether a retinal screening research model can recognize when an image is too degraded or uncertain for a reliable research estimate, and abstain rather than confidently producing a misleading prediction. Diabetic retinopathy (DR) severity estimation on IDRiD is the example task.

> **Research Disclaimer:** RetinaGate is a research prototype. It **does not diagnose** disease and must not be used for care decisions or treatment guidance.

## Project Status

- **M1 (Data Integrity & Provenance):** Complete (`ac0d5f9`). Verified IDRiD (`10.21227/H25W98`, CC BY 4.0) with effective splits: `403` train (`413 - 10`), `102` primary test, `103` official test sensitivity (`configs/idrid_exclusion_manifest.json`). Both test sets remain **locked** (`test_partition_accessed: false`).
- **M2 (Model Foundation + Browser ONNX Smoke):** Verified (`4a0f68e`) on randomly initialized EfficientNet-B0 (`results/m2_browser_smoke_report.json`, `results/m2_parity_audit.json`).
- **M3 & M4 (5-Fold CV Training, Dev OOF Fit & Quality Heuristics on `N = 403`):** Exp B (`EfficientNet-B0`, 5-class weighted CE, 8 epochs) achieved OOF Referable AUROC `0.9768 [0.9641, 0.9879]`, AUPRC `0.9874`, QWK `0.8181`, Macro F1 `0.5252` (`results/m3_exp_b_report.json`).
- **M5 (Controlled Corruptions `403 × 51 = 20,553` OOF Predictions):** Complete (`c0f49f3`). Full 10-family × 5-severity sweep passed `403/403` clean MPS parity (`max 4.77e-6 <= 1e-4`), showing blur/contrast/glare abstention drops vs. critical over-confident failure under heavy `additive_noise` (`AURC = 0.4723` at `s4`, `docs/M5_RESULTS.md`).
- **M6 (Calibration & Leak-Free Nested Selective Prediction):** Complete. Nested LOFO temperature scaling ($T \approx 1.134$) slightly improves 5-class Brier (`0.4528 -> 0.4479`), does **not** improve referable ECE (`0.0490 -> 0.0498`), and freezes `referable_boundary` median threshold $\tau = 0.3143$ (`coverage = 0.7940`, `selective_risk = 0.0312`; `configs/m6_frozen_policy.json`, `docs/M6_CALIBRATION_SELECTIVE.md`). Conformal prediction: **NOT RUN** (deferred).
- **M7 (Final FP32 ONNX, Exact CAM & Four-Page Offline Browser App):** Complete. Exported Fold-3 FP32 dual-output ONNX (`15.840 MiB <= 25 MiB`, Python ORT CPU `<= 1.895e-05 <= 5e-5`), verified exact `16 × 16` CAM parameter-randomisation sanity check (`|r|: 1.000 -> 0.361 -> 0.099`) & failure gallery, and verified 4-page Vite/React/TS/ORT-Web app offline in Chrome `158` (`e2e_passed: true`, `0` external requests, `0` storage writes, strict `<= 1e-4` parity across all 4 probes, [MODEL_CARD.md](file:///Users/zoroluffy/RetinaGate/MODEL_CARD.md), [M7_MODEL_ONNX_WEB.md](file:///Users/zoroluffy/RetinaGate/docs/M7_MODEL_ONNX_WEB.md), [LIMITATIONS.md](file:///Users/zoroluffy/RetinaGate/docs/LIMITATIONS.md), [DEPLOY.md](file:///Users/zoroluffy/RetinaGate/DEPLOY.md)).
- **M8 (Test Unlock):** **Preflight prepared only — LOCKED** pending explicit user approval (`results/m8_preflight_report.json`).

## Repository Layout

- `src/retinagate/`: Data adapters, preprocessing, EfficientNet-B0 + CAM wrapper, calibration, metrics, corruption suite, quality diagnostics, explainability, selective abstention, and ONNX export.
- `configs/`: Exclusion manifest, preprocessing spec, CV folds (`N=403`), M3/M4/M5 configs, and frozen policy (`configs/m6_frozen_policy.json`).
- `scripts/`: Disk/language checks, IDRiD verification, training, M5 evaluation, M6 calibration/selective pipeline, M7 ONNX/CAM/asset prep & browser E2E verifier, and M8 preflight generator.
- `web/`: Four-page React + TypeScript + Vite + ONNX Runtime Web WASM browser app (`web/src/pages/`), static Service Worker (`web/public/sw.js`), and security headers (`web/public/_headers`).
- `tests/`: Unit, leakage, parity, M5 fail-closed, M6 nested selective, and M7 export/explainability/E2E checks.
- `results/`: Verified JSON/CSV reports, inspection figures, Fold-3 development gallery, and `results/results_manifest.json`.
- `docs/`: Rules, protocol + addenda, datasheet, M2–M7 milestone reports, and `LIMITATIONS.md` (plus root `MODEL_CARD.md`, `DEPLOY.md`, `EXPERIMENTS.md`).

## Reproduction Commands

```bash
uv sync --dev
uv run python scripts/check_disk.py
uv run python scripts/check_language.py
uv run ruff check src scripts tests
uv run pytest -q
npm --prefix web test
npm --prefix web run build
npm --prefix web run verify
```
