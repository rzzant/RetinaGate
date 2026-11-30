# RetinaGate

**Trustworthy retinal screening research under image-quality uncertainty.**

RetinaGate investigates whether a retinal screening research model can recognize when an image is too degraded or uncertain for a reliable research estimate, and abstain rather than confidently producing a misleading prediction. Diabetic retinopathy (DR) severity estimation on IDRiD is the example task.

> **Research Disclaimer:** RetinaGate is a research prototype. It **does not diagnose** disease, is not a medical device, and must not be used for clinical decision-making or treatment guidance.

## Project Status

- **M1 (Data Integrity & Provenance):** Complete (`ac0d5f9`). Verified IDRiD (`10.21227/H25W98`, CC BY 4.0) with effective splits: `403` train (`413 - 10`), `102` primary test, `103` secondary official sensitivity test (`configs/idrid_exclusion_manifest.json`). Both test sets remain **locked**.

- **M2 (Model Foundation + Browser ONNX Proof):** Verified (`4a0f68e`) with **randomly initialised** EfficientNet-B0 (`pretrained=False`, opset 18, `[1, 3, 512, 512]` -> `[1, 5]`, `15.703 MiB`):
  - Google Chrome `158.0.8127.37` (`onnxruntime-web 1.31.1`, WASM `numThreads=1`): load `3,872.7 ms`, first inference `635.3 ms`, warm median `470.8 ms`, P95 `921.7 ms` (`results/m2_browser_smoke_report.json`).
  - Multi-input (`noise`, `gradient`, `synthetic_disc`) 1280-d feature and O(1)-calibrated logit parity across PyTorch `2.15.0`, ORT Python `1.32.0`, and Chrome ORT Web `1.31.1` (`max_abs <= 3.46e-6`, tolerance `1e-4`), plus `+1e-3` browser negative control failing as expected (`8.43e-4 > 1e-4`, `results/m2_parity_audit.json`).
  - See `docs/M2_MODEL_FOUNDATION.md` and `EXPERIMENTS.md`.

- **M3 & M4 (5-Fold CV Training, Calibration & Selective Prediction on N=403 development images):**
  - **Exp A (Frozen ImageNet EfficientNet-B0 + Balanced LogReg):** Referable AUROC `0.9751` (95% CI `[0.9591, 0.9879]`), AUPRC `0.9828`, QWK `0.8137`, Macro F1 `0.5359` (`results/m3_exp_a_report.json`).
  - **Exp B (Fine-tuned ImageNet EfficientNet-B0, Weighted CE, 8 epochs):** Referable AUROC `0.9768` (95% CI `[0.9641, 0.9879]`), AUPRC `0.9874`, QWK `0.8181`, Macro F1 `0.5252` (`results/m3_exp_b_report.json`).
  - **Calibration & Abstention (development out-of-fold results):** Exp B `T=1.135` (`ece_ref=0.0484`, `AURC=0.0149`, proposed `u <= 0.2583` -> `76.9%` coverage at `0.0290` selective risk); Exp A `T=2.483` (`ece_ref=0.0608`, `AURC=0.0145`, proposed `u <= 0.6086` -> `84.4%` coverage at `0.0294` selective risk).
  - These are development cross-validation / out-of-fold results, **not** results on either locked test set and not evidence of clinical validation.
  - See `docs/M3_M4_TRAINING_CALIBRATION.md` and `EXPERIMENTS.md`.

## Repository Layout

- `src/retinagate/`: Data adapters, preprocessing, shared EfficientNet-B0 model, calibration, metrics, quality, selective prediction, and training components.
- `configs/`: Exclusion manifest, preprocessing specification, cross-validation folds, and experiment configurations.
- `scripts/`: Disk/language guardrails, IDRiD audits, ONNX export, parity audit, browser verification, and M3/M4 training and evaluation scripts.
- `tests/`: Unit, leakage, parity, browser report, and M3/M4 pipeline checks.
- `results/`: Generated JSON/CSV metrics, inspection figures, and `results_manifest.json`.
- `docs/`: Project rules, protocol, dataset documentation, and model/training reports.
- `web/onnx-smoke/`: Minimal Vite + ONNX Runtime Web WASM browser proof application.

## Reproduction Commands

```bash
uv sync --dev
uv run python scripts/check_disk.py
uv run python scripts/check_language.py
uv run ruff check src scripts tests
uv run pytest -v
npm --prefix web/onnx-smoke run verify
```
```
