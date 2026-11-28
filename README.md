# RetinaGate

**Trustworthy retinal screening research under image-quality uncertainty.**

RetinaGate investigates whether a retinal screening research model can recognize when an image is too degraded or uncertain for a reliable research estimate, and abstain rather than confidently producing a misleading prediction. Diabetic retinopathy (DR) severity estimation on IDRiD is the example task.

> **Research Disclaimer:** RetinaGate is a research prototype. It **does not diagnose** disease, is not a medical device, and must not be used for clinical decision-making or treatment guidance.

## Project Status

- **Milestone M0 (Setup & Guardrails):** In progress / initialized.
- **Dataset:** IDRiD (Indian Diabetic Retinopathy Image Dataset, CC BY 4.0, Porwal et al. 2018, DOI `10.21227/H25W98`).

## Repository Layout

- `src/retinagate/`: Core ML, quality diagnostics, calibration, conformal, selective prediction, metrics, and ONNX export code.
- `configs/`: Experiment and frozen pipeline configurations.
- `scripts/`: Operational guardrails, data verification, training, and evaluation runners.
- `tests/`: Unit, leakage, parity, and QA tests.
- `results/`: Generated JSON/CSV metrics, figures, and `results_manifest.json`.
- `docs/`: `AGENT_RULES.md`, `PROTOCOL.md`, `RESULTS.md`, `MODEL_CARD.md`, `DATASHEET.md`, `LIMITATIONS.md`, `FUTURE_WORK.md`.
- `web/`: Static React + Vite + TypeScript + ONNX Runtime Web application (client-side inference only).

## Environment Setup

```bash
uv sync --dev
uv run pytest
uv run python scripts/check_disk.py
uv run python scripts/check_language.py
```
