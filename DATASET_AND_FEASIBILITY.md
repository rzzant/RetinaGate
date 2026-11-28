# RetinaGate — Dataset & Environment Feasibility Report

**Last Updated:** 2026-11-28 (M1 Verification Complete — Pending GATE 1)  
**Project Root:** `~/RetinaGate` (`/Users/zoroluffy/RetinaGate`)

---

## 1. Local Environment & Hardware

Verified in M0 (`results/m0_environment.json`, `uv.lock` pinned):

| Component | Observed Value | Feasibility Notes |
|---|---|---|
| **OS & Arch** | macOS 26.3.1 (Darwin 25.3.0, `arm64`) | Supported |
| **Hardware** | Apple M1, **8 GB** unified memory | `torch 2.15.0` MPS built & available; use batch size `8–16` at `512 px`, `num_workers 0–2`, `PYTORCH_ENABLE_MPS_FALLBACK=1` |
| **Disk Space** | `3.82 GiB` free after IDRiD extraction and `.zip` removal | Threshold `1.50 GiB` enforced via `scripts/check_disk.py` |
| **Python Env** | `~/RetinaGate/.venv` (Python `3.13.7` via `uv`) | `torch 2.15.0`, `torchvision 0.29.2`, `timm 1.0.31`, `onnx 1.23.2`, `onnxruntime 1.32.0`, `onnxscript 0.7.2`, `scikit-learn 1.9.1`, `opencv-python-headless 4.14.0`, `pandas 3.1.1`, `matplotlib 3.10.9`, `pytest 9.2.0`, `ruff 0.17.6` |
| **Frontend Toolchain** | Node `v24.8.0`, npm `11.6.0` | Ready for M3/M9 Vite + React + ORT Web |

---

## 2. IDRiD Acquisition & Verification (Milestone M1)

All provenance and verification outputs are recorded in `results/m1_idrid_verification.json` and `results/m1_idrid_audit.json`.

### 2.1 Source Provenance & Licence
- **Canonical Dataset:** Porwal, P., Pachade, S., Kamble, R., Kokare, M., Deshmukh, G., Sahasrabuddhe, V., & Meriaudeau, F. (2018), *Indian Diabetic Retinopathy Image Dataset (IDRiD)*, IEEE DataPort, DOI: `10.21227/H25W98`.
- **Downloaded Mirror:** Zenodo record `17219542`
  - **Record DOI:** `10.5281/zenodo.17219542` (Concept DOI: `10.5281/zenodo.17219541`, Revision: `4`, Created/Updated: `2025-09-29T15:22:38+00:00`, Version field: `None`)
  - **Licence:** Explicit `cc-by-4.0` (CC BY 4.0) with Porwal et al. attribution and IEEE DataPort link.
- **Archive Verified & Removed:** `B. Disease Grading.zip`
  - **Size:** `212,405,123` bytes
  - **MD5:** `b9239a4b956021a1cf0225522f11f58f` (matched Zenodo API metadata)
  - **SHA-256:** `8a9f4752b35d74cc35ff48b21ad44f295a6f800110ec218fc2d1c264803e4d8c`
  - Archive deleted after extraction and verification to conserve disk space.

### 2.2 File Structure & Label Verification
- **Directory Layout (`data/raw/idrid/B. Disease Grading/`):**
  - `1. Original Images/a. Training Set/`: `413` `.jpg` files (`4288 × 2848` px)
  - `1. Original Images/b. Testing Set/`: `103` `.jpg` files (`4288 × 2848` px)
  - `2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv` (`413` rows)
  - `2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv` (`103` rows)
- **CSV Columns:** `Image name`, `Retinopathy grade`, `Risk of macular edema` (raw header has trailing space, stripped on load; training CSV also contains empty trailing `Unnamed: 3..11` columns).
- **Verified DR Grade Counts (`Retinopathy grade`, 0–4):**

| DR Grade | Description | Train (`N = 413`) | Test (`N = 103`) | Total (`N = 516`) |
|---|---|---:|---:|---:|
| `0` | No apparent DR | 134 | 34 | 168 |
| `1` | Mild NPDR | 20 | 5 | 25 |
| `2` | Moderate NPDR | 136 | 32 | 168 |
| `3` | Severe NPDR | 74 | 19 | 93 |
| `4` | Proliferative DR | 49 | 13 | 62 |

- **Verified DME Counts (`Risk of macular edema`, 0–2):**
  - Train: `{0: 177, 1: 41, 2: 195}`
  - Test: `{0: 45, 1: 10, 2: 48}`
- **EXIF Metadata:** Every raw image contains `9` EXIF tags (must be stripped before bundling any sample images in `web/`).

### 2.3 Critical Data-Integrity Findings (GATE 1 Notice)

1. **No Patient-Level Identifiers & No Quality Labels (Expected):**
   - `patient_id_column_present: false` — fellow-eye correlation within splits cannot be excluded.
   - `quality_label_column_present: false` — IDRiD contains only expert-curated adequate-quality images and cannot train a supervised gradability classifier.
2. **Filename Numbering Reuse Across Splits:**
   - Both `a. Training Set/` and `b. Testing Set/` start numbering at `IDRiD_001.jpg` (`IDRiD_001..IDRiD_103` exist in both folders for distinct images). Canonical sample IDs in RetinaGate must include the split prefix (`train/IDRiD_xxx` and `test/IDRiD_xxx`).
3. **Six Byte-Identical Duplicate Image Pairs Found (`results/m1_idrid_audit.json`):**
   - Out of `516` files, there are `510` unique SHA-256 hashes and `6` exact byte-identical pairs:
     - **Cross-split overlap (1 pair, conflicting labels):**
       - `train/IDRiD_118.jpg` (`DR=0, DME=0`) == `test/IDRiD_064.jpg` (`DR=3, DME=0`), SHA-256 `505330878f4d4186a71b8001570100b82b6b05cb431e81e2c259d8c584314708`.
     - **Within-train duplicates (5 pairs, 3 with conflicting labels):**
       - `train/IDRiD_021.jpg` (`DR=1, DME=0`) == `train/IDRiD_391.jpg` (`DR=2, DME=0`)
       - `train/IDRiD_028.jpg` (`DR=4, DME=2`) == `train/IDRiD_327.jpg` (`DR=3, DME=2`)
       - `train/IDRiD_045.jpg` (`DR=2, DME=0`) == `train/IDRiD_333.jpg` (`DR=2, DME=1`)
       - `train/IDRiD_073.jpg` (`DR=2, DME=1`) == `train/IDRiD_375.jpg` (`DR=2, DME=1`)
       - `train/IDRiD_079.jpg` (`DR=1, DME=0`) == `train/IDRiD_279.jpg` (`DR=1, DME=0`)
   - **Recommended Protocol Action (pending GATE 1 decision):** Either compare against a manual IEEE DataPort download (`10.21227/H25W98`), or—if this is an upstream artifact in the original 2018 release—keep the test set intact (`103` images), **exclude `train/IDRiD_118` from training/CV** so `test/IDRiD_064` never leaks, and **group/deduplicate the 5 within-train pairs** when constructing CV folds in M2.

---

## 3. mBRSET Status (Deferred)

mBRSET (`5,164` images, `1,291` patients, PhysioNet Credentialed Health Data License v1.5.0+) remains **deferred** and is **not downloaded**. `DatasetAdapter` in `src/retinagate/data/` will support future external evaluation if authorized local access is provided.
