# RetinaGate

**Trustworthy retinal screening research under image-quality uncertainty.**

RetinaGate investigates whether a retinal screening research model can recognize when an image is too degraded or uncertain for a reliable research estimate, and abstain rather than confidently producing a misleading prediction. Diabetic retinopathy (DR) severity estimation on IDRiD is the example task.

> **Research Disclaimer:** RetinaGate is a research prototype. It **does not diagnose** disease and must not be used for care decisions or treatment guidance.

## Project Status

- **M1 (Data Integrity & Provenance):** Complete (`ac0d5f9`). Verified IDRiD (Porwal et al., DOI `10.21227/H25W98`, License `CC BY 4.0`) with effective splits: `403` train (`413 - 10`), `102` primary test, `103` official test sensitivity (`configs/idrid_exclusion_manifest.json`). Both test partitions remained **locked** (`test_partition_accessed: false`) through M7 preflight until the single M8 unlock below. All Fold-3 development gallery images in `results/m7_gallery/` carry IDRiD (`Porwal et al.`, `DOI 10.21227/H25W98`, `CC BY 4.0`) attribution.
- **M2 (Model Foundation + Browser ONNX Smoke):** Verified (`4a0f68e`) on randomly initialized EfficientNet-B0 (`results/m2_browser_smoke_report.json`, `results/m2_parity_audit.json`).
- **M3 & M4 (5-Fold CV Training, Dev OOF Fit & Quality Heuristics on `N = 403`):** Exp B (`EfficientNet-B0`, 5-class weighted CE, 8 epochs) achieved OOF Referable AUROC `0.9768 [0.9641, 0.9879]`, AUPRC `0.9874`, QWK `0.8181`, Macro F1 `0.5252` (`results/m3_exp_b_report.json`).
- **M5 (Controlled Corruptions `403 × 51 = 20,553` OOF Predictions):** Complete (`c0f49f3`). Full 10-family × 5-severity sweep passed `403/403` clean MPS parity (`max 4.77e-6 <= 1e-4`), showing blur/contrast/glare abstention drops vs. critical over-confident failure under heavy `additive_noise` (`AURC = 0.4723` at `s4`, `docs/M5_RESULTS.md`).
- **M6 (Calibration & Image-Level Nested LOFO Selective Prediction):** Complete. Nested image-level LOFO temperature scaling ($T \approx 1.134$; patient/fellow-eye separation cannot be guaranteed) slightly improves 5-class Brier (`0.4528 -> 0.4479`), does **not** improve referable ECE (`0.0490 -> 0.0498`), and freezes `referable_boundary` median threshold $\tau = 0.3143$ (`coverage = 0.7940`, `selective_risk = 0.0312`; `configs/m6_frozen_policy.json`, `docs/M6_CALIBRATION_SELECTIVE.md`). Conformal prediction: **NOT RUN** (deferred).
- **M7 (Final FP32 ONNX, Exact CAM & Four-Page Offline Browser App):** Complete. Exported Fold-3 FP32 dual-output ONNX (`15.840 MiB <= 25 MiB`, Python ORT CPU `<= 1.895e-05 <= 5e-5`), verified exact `16 × 16` CAM parameter-randomisation sanity check (`|r|: 1.000 -> 0.361 -> 0.099`) & failure gallery, and verified 4-page Vite/React/TS/ORT-Web app offline in Chrome `158` (`e2e_passed: true`, `0` external requests, `0` storage writes, strict `<= 1e-4` parity across all 4 probes, [MODEL_CARD.md](MODEL_CARD.md), [docs/M7_MODEL_ONNX_WEB.md](docs/M7_MODEL_ONNX_WEB.md), [docs/LIMITATIONS.md](docs/LIMITATIONS.md), [DEPLOY.md](DEPLOY.md)).
- **M8 (Held-Out Test Evaluation — Completed, One-Shot Locked):** Completed once under [results/m8_test_lock.json](results/m8_test_lock.json) (`git_sha = 8ac2a8be9468e38880fc24da6349cb453d206e25`, `T = 1.1346`, `seed = 2026`, `max_clean_pytorch_vs_onnx_diff = 2.480e-05`, conformal prediction `NOT RUN`; full summary in [docs/M8_TEST_RESULTS.md](docs/M8_TEST_RESULTS.md), preflight record in [docs/M8_PREFLIGHT.md](docs/M8_PREFLIGHT.md)):
  - **Clean Held-Out Performance:** Primary test (`N = 102`): referable AUROC `0.9296` (`[0.8714, 0.9760]`), AUPRC `0.9688` (`[0.9427, 0.9893]`), sensitivity `0.8254` (`52/63`), specificity `1.0000` (`39/39`), `sensitivity@spec90 = 0.8889`, QWK `0.6757`, accuracy `0.6176`, Macro F1 `0.5011`; sensitivity partition (`N = 103`, adding `test/IDRiD_064`): referable AUROC `0.9283` (`[0.8690, 0.9744]`), AUPRC `0.9681` (`[0.9413, 0.9884]`), sensitivity `0.8125` (`52/64`), specificity `1.0000`, `sensitivity@spec90 = 0.8750`, QWK `0.6681`, accuracy `0.6117`, Macro F1 `0.4880`.
  - **Key Limitations & Failure Modes:** Temperature scaling (`T = 1.1346`) improved multiclass NLL (`1.0631 -> 1.0349` on `N = 102`, `1.0878 -> 1.0571` on `N = 103`) and top-class ECE (`0.1651 -> 0.1541`), but worsened binary referable ECE (`0.0990 -> 0.1043` primary; `0.0909 -> 0.0964` sensitivity). Multiclass recall remained low on Grade 3 (`0.1667`, `3/18` primary; `0.1579`, `3/19` sensitivity) and Grade 4 (`0.2308`, `3/13` both). Selective deferral (`referable_boundary`) achieved `0.6961` coverage (`71/102`) with `0.0704` risk (`5/71`) on clean primary images, whereas under 50 synthetic corruption settings (`primary_test_corrupted`), `additive_noise` (`s3`–`s5`) collapsed referable AUROC (`0.4367`–`0.5024`), rebounded selective coverage (`0.3627`–`0.4706`) with `0.3684`–`0.4595` risk while the quality heuristic flagged only `8.8%`–`16.7%` of `additive_noise` images (and `s4` hit an all-negative ROC sentinel `sensitivity@spec90 = 0.0`, serialized as `null` threshold with `"all_negative_roc_sentinel"`). Synthetic corruptions test specific perturbation axes and do not establish real-world out-of-distribution robustness.
  - **Research-Only Notice:** RetinaGate is a research-only machine-learning engineering demonstration; it is **not** medical-device validated, does **not** diagnose disease, and must **not** be used for clinical diagnosis, screening, or patient care.

## Deferred Scope (Not Implemented / Not Run in v1)

- **CORAL Ordinal Regression (`coral_evaluated: false`):** Registered as Head A in [docs/PROTOCOL.md](docs/PROTOCOL.md) §3 (`P(grade >= k)` for `k in {1..4}`), but deferred and never implemented, trained, or swept. All shipped v1 checkpoints (`M3 Exp B`), controlled-corruption sweeps (M5), calibration/selective policies (M6), ONNX exports (M7), and held-out evaluations (M8) use the 5-class inverse-frequency weighted cross-entropy head (`configs/m3_exp_b_finetune.json`, `docs/PROTOCOL.md` `2026-11-30` addendum).
- **Conformal Prediction (`NOT_RUN`):** Registered in [docs/PROTOCOL.md](docs/PROTOCOL.md) §§2, 4 (`alpha = 0.10` class-conditional Mondrian and contiguous ordinal sets), but explicitly deferred in M6–M8 ([src/retinagate/conformal/__init__.py](src/retinagate/conformal/__init__.py) is an `IMPLEMENTED = False` placeholder; `conformal_prediction.status = "NOT_RUN"` in `configs/m6_frozen_policy.json` and `results/m8/m8_test_report.json`). No conformal set sizes or finite-sample coverage guarantees are claimed.

## Repository Layout

- `src/retinagate/`: Data adapters, preprocessing, EfficientNet-B0 + CAM wrapper, calibration, metrics, corruption suite, quality diagnostics, explainability, selective abstention, M8 evaluator, and ONNX export.
- `configs/`: Exclusion manifest, preprocessing spec, CV folds (`N=403`), M3/M4/M5 configs, and frozen policy (`configs/m6_frozen_policy.json`).
- `scripts/`: Disk/language checks, IDRiD verification, training, M5 evaluation, M6 calibration/selective pipeline, M7 ONNX/CAM/asset prep & browser E2E verifier, M8 preflight generator (`prepare_m8_preflight.py`), and locked M8 evaluator (`evaluate_test.py`).
- `web/`: Four-page React + TypeScript + Vite + ONNX Runtime Web WASM browser app (`web/src/pages/`), static Service Worker (`web/public/sw.js`), and security headers (`web/public/_headers`).
- `tests/`: Unit, leakage, parity, M5 fail-closed, M6 nested selective, M7 export/explainability/E2E checks, and M8 lock/preflight/strict-JSON checks (`tests/test_m8_preflight_and_lock.py`).
- `results/`: Verified JSON/CSV reports, inspection figures, Fold-3 development gallery, `results/results_manifest.json`, and M8 lock + test artifacts (`results/m8_test_lock.json`, `results/m8/`).
- `docs/`: Rules, protocol + addenda, datasheet, M2–M8 milestone reports (`docs/M8_PREFLIGHT.md`, `docs/M8_TEST_RESULTS.md`), and `LIMITATIONS.md` (plus root `MODEL_CARD.md`, `DEPLOY.md`, `EXPERIMENTS.md`).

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
