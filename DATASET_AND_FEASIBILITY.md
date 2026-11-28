# RetinaGate — Phase 0: Dataset & Environment Feasibility Report

**Date:** 2026-11-28  
**Project Root:** `~/RetinaGate` (`/Users/zoroluffy/RetinaGate`)  
**Status:** Phase 0 Complete (No datasets downloaded yet; no training started)

---

## 1. Executive Summary

RetinaGate is feasible as a research prototype on the local machine using **IDRiD** (CC BY 4.0) for diabetic retinopathy (DR) severity research and **non-learned signal-processing diagnostics** for retinal image quality checks, provided key hardware and scientific constraints are respected:

1. **Disk space is tight (`5.2 GiB` available on `/System/Volumes/Data`).** We must keep dependencies lean in a single project `.venv` and download only the IDRiD Disease Grading archive (`~212.4 MB`), cleaning up temporary archives after extraction.
2. **PyTorch is not yet installed** in any local Python environment; it will need to be installed into `~/RetinaGate/.venv` (with Apple Silicon MPS support).
3. **IDRiD contains only adequate-quality images and no patient-level IDs.** It **cannot** be used to train a supervised gradability/ungradable-image classifier, and intra-split fellow-eye correlation cannot be ruled out.
4. **mBRSET provides patient IDs and image-quality labels (`final_quality`, `final_artifacts`),** making it valuable for future gradability, subgroup, and cross-dataset validation—**however, it is PhysioNet Credentialed Health Data** and must **not** be downloaded or used without verified credentialed access and DUA compliance.

---

## 2. Local Development Environment & Hardware

Inspected on `2026-11-28`:

| Component | Observed Value | Feasibility Notes |
|---|---|---|
| **OS** | macOS 26.3.1 (Build `25D771280a`, Darwin 25.3.0 `arm64`) | Supported |
| **Hardware** | Apple M1, **8 GB** unified memory (`8,589,934,592` bytes) | Supports PyTorch MPS; keep training batch sizes small (16–32) and use lightweight backbones (e.g., EfficientNet-B0 / MobileNetV3) |
| **Disk Space** | `228 GiB` total, `192 GiB` used, **`5.2 GiB` available (98% full)** | **Critical constraint.** Avoid multi-GB downloads; avoid duplicate Python environments; monitor free space closely |
| **Python (Primary)** | Python 3.13.7 (`/Library/Frameworks/Python.framework/Versions/3.13/bin/python3`) | Has `onnxruntime 1.31.1`, `scikit-learn 1.8.0`, `numpy 2.4.1`, `pandas 3.0.0`, `Pillow 12.1.0`, `matplotlib 3.10.8`, `scipy 1.17.0` |
| **Other Pythons** | Python 3.13.5 (Homebrew), Python 3.11.4, Python 3.13.7 (`/usr/local`), Anaconda | None currently have `torch` installed |
| **PyTorch / Vision / ONNX** | `torch`, `torchvision`, `timm`, `onnx`, `cv2` **not installed** | Will install into isolated `~/RetinaGate/.venv` via `uv` (checking Python 3.11 vs 3.13 wheel compatibility for `torch` + `onnx` + `onnxruntime`) |
| **Node.js & npm** | Node `v24.8.0`, npm `11.6.0` | Ready for React + Vite + ONNX Runtime Web frontend |
| **Tooling** | `git 2.39.5`, `uv`, `brew` | Clean Git repository initialized at `~/RetinaGate` |

---

## 3. Dataset Investigation

### 3.1 IDRiD (Indian Diabetic Retinopathy Image Dataset)

| Attribute | Details |
|---|---|
| **Citation** | Porwal, P. et al. (2018), *Indian Diabetic Retinopathy Image Dataset (IDRiD)*, IEEE DataPort, DOI: `10.21227/H25W98` |
| **Licence** | **Creative Commons Attribution 4.0 International (CC BY 4.0)** — permits sharing, adaptation, and research use with attribution |
| **Access** | Open Access on IEEE DataPort (requires free IEEE account login); original CC BY 4.0 ZIP files are also mirrored on Zenodo. **Not restricted health data.** |
| **Disease Grading Archive** | `B. Disease Grading.zip` (~212.4 MB) |
| **Acquisition** | Kowa VX-10 alpha digital fundus camera, 50° FOV, macula-centered, mydriatic, `4288 × 2848` px JPGs, Nanded, Maharashtra, India |
| **Total Images (Grading)** | **516 images** |
| **Official Split** | **413 Training (~80%)** / **103 Testing (~20%)**, stratified by severity |

#### Available Labels (`Retinopathy grade` & `Risk of macular edema`)

Published class distribution for DR Severity Grading (ICDR scale 0–4):

| DR Grade | Description | Train (`N = 413`) | Test (`N = 103`) | Total (`N = 516`) | Share |
|---|---|---|---|---|---|
| **0** | No apparent DR | 134 | 34 | 168 | 32.6% |
| **1** | Mild NPDR | 20 | 5 | 25 | 4.8% |
| **2** | Moderate NPDR | 136 | 32 | 168 | 32.6% |
| **3** | Severe NPDR | 74 | 19 | 93 | 18.0% |
| **4** | Proliferative DR | 49 | 13 | 62 | 12.0% |

Additional label column in the grading CSVs:
- `Risk of macular edema` (`0` = No DME, `1` = Mild/moderate risk, `2` = Severe DME).

#### Patient-Level Grouping Identifiers
- **Not available.** The official Disease Grading CSVs identify rows by `Image no` (de-identified image identifier, e.g., `IDRiD_001`–`IDRiD_516`) without a `Patient ID` or eye laterality (`OD`/`OS`) field.
- **Leakage & Evaluation Impact:**
  - The official 413 / 103 train/test split **must be strictly preserved** and never merged.
  - Because patient IDs are absent, cross-validation splits inside the 413 training images **cannot verify or enforce patient-level separation** (left and right eyes from the same patient may exist across folds).
  - This limitation must be reported explicitly in `MODEL_CARD.md`, `EXPERIMENT_REPORT.md`, and the UI evaluation dashboard.
  - Furthermore, **Grade 1 has only 20 training images and 5 test images**, meaning per-class metrics on Grade 1 will have wide confidence intervals. We will evaluate both 5-class DR grading and clinically relevant grouped formulations (e.g., Referable DR ≥ 2 vs. Non-referable ≤ 1) honestly with bootstrap confidence intervals.

#### Image-Quality Labels in IDRiD
- **None for ungradable images.** Porwal et al. (2018) explicitly filtered clinical examinations to curate **516 adequate-quality images**.
- **Scientific Rule:** IDRiD **cannot** be used to train or claim a learned gradability classifier.
- **Phase 1–4 Plan:** Implement transparent, deterministic **image-processing quality diagnostics** (sharpness/blur via Laplacian variance, luminance/under-overexposure ratios, and circular fundus FOV framing/clipping checks), explicitly labelled as **heuristic technical quality checks**, not clinical gradability predictions.

---

### 3.2 mBRSET (Mobile Brazilian Retinal Dataset v1.0)

| Attribute | Details |
|---|---|
| **Source** | PhysioNet (`mBRSET`, Mobile Brazilian Retinal Dataset) |
| **Licence & Tier** | **PhysioNet Restricted / Credentialed Health Data License (DUA v1.5.0+)** |
| **Access Requirements** | 1. Credentialed PhysioNet account (identity verification)<br>2. Approved human-subjects protection training (e.g., CITI *Data or Specimens Only Research*)<br>3. Signed Data Use Agreement |
| **Restrictions** | - Strictly no re-identification attempts<br>- Strictly no redistribution or sharing of raw data<br>- Physical/electronic security required<br>- Open-access release of analysis code if results are disseminated<br>- Derived model weights must not be published publicly without verifying DUA compliance and explicit owner approval |
| **Scale & Camera** | **5,164** fundus images from **1,291 patients**, captured via portable handheld camera (Phelcom Eyer) in Itabuna, Bahia, Brazil |
| **Available Columns** | `file`, `patient` (unique patient ID), `laterality`, `age`, `sex`, `final_icdr` (DR 0–4), `final_edema`, `final_quality` (`yes`/`no`), `final_artifacts` (`yes`/`no`), plus clinical/demographic metadata |

#### Feasibility Verdict for mBRSET
- **Do NOT download automatically.** We do not have verified PhysioNet credentialed access in this environment, and disk space (`5.2 GiB`) is currently insufficient for multi-GB raw downloads alongside PyTorch + frontend dependencies.
- **Role in RetinaGate:** Keep dataset loaders and evaluation scripts modular so that if the user obtains PhysioNet credentialed access later (and frees disk space), mBRSET can be evaluated locally for:
  - True patient-grouped validation (`patient` column)
  - Supervised image-quality / artifact assessment (`final_quality`, `final_artifacts`)
  - Cross-dataset generalization (tabletop Kowa VX-10 in India vs. handheld Phelcom Eyer in Brazil)
  - Demographic subgroup fairness evaluation (`age`, `sex`)
- **Public Demo Compliance:** Even if mBRSET is later used in local experiments, no mBRSET images or unauthorized derived weights will be included in the public Cloudflare Pages deployment.

---

## 4. Phase 0 Checklist & Next Steps Before Phase 1

- [x] Inspect local OS, Python, Node.js, npm, PyTorch, and hardware (`Apple M1`, `8 GB RAM`, `5.2 GiB free disk`).
- [x] Create independent project directory `~/RetinaGate` and initialize clean Git repository.
- [x] Investigate IDRiD access, CC BY 4.0 licence, label schema, class distribution, absence of patient IDs, and absence of ungradable-image labels.
- [x] Investigate mBRSET credentialed access requirements, DUA restrictions, and available labels.
- [x] Document findings in `~/RetinaGate/DATASET_AND_FEASIBILITY.md`.

### Gate Before Beginning Phase 1 (ML Research Pipeline)
1. **Confirm disk space:** `5.2 GiB` is tight for PyTorch (`~1–1.5 GiB` in `.venv`) + IDRiD (`~212 MB` zip + extracted JPGs) + Vite `node_modules` (`~200–300 MB`). Recommend ensuring at least `3–5 GiB` remains free if possible, or proceeding carefully with lean installs and immediate archive cleanup.
2. **Confirm IDRiD download source:** Because IDRiD is CC BY 4.0 Open Access (not restricted health data), confirm whether you want us to download `B. Disease Grading.zip` from the CC BY 4.0 Zenodo mirror (or if you will place your IEEE DataPort download inside `~/RetinaGate/data/raw/idrid/`).
3. **Confirm mBRSET status:** Confirm whether you hold PhysioNet credentialed access for mBRSET or if Phase 1–3 should proceed strictly on IDRiD + heuristic quality diagnostics.
