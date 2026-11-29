# RetinaGate

**Trustworthy retinal screening research under image-quality uncertainty.**

RetinaGate investigates whether a retinal screening research model can recognize when an image is too degraded or uncertain for a reliable research estimate, and abstain rather than confidently producing a misleading prediction. Diabetic retinopathy (DR) severity estimation on IDRiD is the example task.

> **Research Disclaimer:** RetinaGate is a research prototype. It **does not diagnose** disease, is not a medical device, and must not be used for clinical decision-making or treatment guidance.

## Project Status

- **M1 (Data Integrity & Provenance):** Complete (`ac0d5f9`). Verified IDRiD (`10.21227/H25W98`, CC BY 4.0) with effective splits: `403` train (`413 - 10`), `102` primary test, `103` secondary official sensitivity test (`configs/idrid_exclusion_manifest.json`).
- **M2 (Model Foundation + Browser ONNX Proof):** Verified with **randomly initialised** EfficientNet-B0 (`pretrained=False`, opset 18, `[1, 3, 512, 512]` -> `[1, 5]`, `15.703 MiB`):
  - Google Chrome `158.0.8127.37` (`onnxruntime-web 1.31.1`, published `2026-10-26`, WASM `numThreads=1`, same-origin only): load `3,872.7 ms`, first inference `635.3 ms`, warm median `470.8 ms`, P95 `921.7 ms` (`results/m2_browser_smoke_report.json`).
  - Multi-input (`noise`, `gradient`, `synthetic_disc`) 1280-d feature & O(1)-calibrated logit parity across PyTorch `2.15.0`, ORT Python `1.32.0`, and Chrome ORT Web `1.31.1` (`max_abs <= 3.46e-6`, tolerance `1e-4`), plus `+1e-3` browser negative control failing as expected (`8.43e-4 > 1e-4`, `results/m2_parity_audit.json`).
  - See [docs/M2_MODEL_FOUNDATION.md](docs/M2_MODEL_FOUNDATION.md) and [EXPERIMENTS.md](EXPERIMENTS.md).

## Repository Layout

- `src/retinagate/`: Data adapters, preprocessing, shared EfficientNet-B0 model, ONNX export/parity, and training foundation.
- `configs/`: Exclusion manifest (`idrid_exclusion_manifest.json`), preprocessing spec (`preprocess_spec.json`), and smoke configs.
- `scripts/`: Disk/language guardrails, IDRiD audits, ONNX export, parity audit, browser verification, and training smoke scripts.
- `tests/`: M0, M1, and M2 unit, leakage, parity, and browser report checks.
- `results/`: Generated JSON/CSV metrics, inspection figures, and `results_manifest.json`.
- `docs/`: `AGENT_RULES.md`, `PROTOCOL.md`, `DATASHEET.md`, `M2_MODEL_FOUNDATION.md`.
- `web/onnx-smoke/`: Minimal Vite + ONNX Runtime Web WASM browser proof application.

## Reproduction Commands

```bash
uv sync --dev
uv run python scripts/check_disk.py
uv run python scripts/check_language.py
uv run ruff check src scripts tests
uv run pytest -v
uv run python scripts/export_onnx_smoke.py
uv run python scripts/prepare_onnx_smoke_web.py
uv run python scripts/audit_onnx_parity.py
npm --prefix web/onnx-smoke run verify
```
