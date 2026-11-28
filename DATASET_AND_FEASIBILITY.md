# RetinaGate — Dataset & Environment Feasibility Report

**Last Updated:** 2026-11-28 (M1 Complete — Canonical Source Verified)
**Project Root:** `~/RetinaGate` (`/Users/zoroluffy/RetinaGate`)

---

## 1. Local Environment & Hardware

Verified in M0 (`results/m0_environment.json`, `uv.lock` pinned):

| Component | Observed Value | Feasibility Notes |
|---|---|---|
| **OS & Arch** | macOS 26.3.1 (Darwin 25.3.0, `arm64`) | Supported |
| **Hardware** | Apple M1, **8 GB** unified memory | `torch 2.15.0` MPS built & available; use batch size `8–16` at `512 px`, `num_workers 0–2`, `PYTORCH_ENABLE_MPS_FALLBACK=1` |
| **Disk Space** | Checked before every operation via `scripts/check_disk.py` | Threshold `1.50 GiB` minimum free enforced |
| **Python Env** | `~/RetinaGate/.venv` (Python `3.13.7` via `uv`) | `torch 2.15.0`, `torchvision 0.29.2`, `timm 1.0.31`, `onnx 1.23.2`, `onnxruntime 1.32.0`, `onnxscript 0.7.2`, `scikit-learn 1.9.1`, `opencv-python-headless 4.14.0`, `pandas 3.1.1`, `matplotlib 3.10.9`, `pytest 9.2.0`, `ruff 0.17.6` |
| **Frontend Toolchain** | Node `v24.8.0`, npm `11.6.0` | Ready for M3/M9 Vite + React + ORT Web |

---

## 2. IDRiD Acquisition & Canonical Verification (Milestone M1)

All provenance and verification outputs are recorded in `results/m1_idrid_verification.json`, `results/m1_canonical_check.json`, `results/m1_idrid_audit.json`, `results/m1_near_duplicate_audit.json`, `results/m1_exclusion_summary.json`, `configs/idrid_exclusion_manifest.json`, and `results/results_manifest.json`.

### 2.1 Source Provenance, Licence & Archive Verification
- **Canonical Source:** Porwal, P., Pachade, S., Kamble, R., Kokare, M., Deshmukh, G., Sahasrabuddhe, V., & Meriaudeau, F. (2018), *Indian Diabetic Retinopathy Image Dataset (IDRiD)*, IEEE DataPort, DOI: `10.21227/H25W98`.
  - Manually downloaded archive: `data/raw/ieee/B. Disease Grading.zip` (`212,405,123` bytes, retained untouched per Day 1 closeout).
  - **IEEE Archive SHA-256:** `8a9f4752b35d74cc35ff48b21ad44f295a6f800110ec218fc2d1c264803e4d8c`
- **Verified Mirror:** Zenodo record `17219542` (Record DOI `10.5281/zenodo.17219542`, Concept DOI `10.5281/zenodo.17219541`, Revision `4`, Created/Updated `2025-09-29T15:22:38+00:00`).
  - **Zenodo Archive Size / MD5 / SHA-256:** `212,405,123` bytes | `b9239a4b956021a1cf0225522f11f58f` | `8a9f4752b35d74cc35ff48b21ad44f295a6f800110ec218fc2d1c264803e4d8c`
- **Licence Evidence:** Creative Commons Attribution 4.0 International (`CC BY 4.0`), confirmed both on the canonical IEEE DataPort record (`10.21227/H25W98`) and the Zenodo record metadata (`license.id: cc-by-4.0`) with Porwal et al. attribution.
- **Verification Method & Status (`results/m1_canonical_check.json`):** `scripts/check_ieee_canonical.py` hashed the IEEE DataPort ZIP directly and verified `archive_sha256_identical: true` (`verification_status: verified_identical`). Because the canonical IEEE archive and Zenodo archive are byte-for-byte identical, all observed duplicates and near-duplicates are confirmed to exist in the canonical 2018 IEEE DataPort distribution.

### 2.2 File Structure & Original Label Verification
- **Directory Layout (`data/raw/idrid/B. Disease Grading/`):**
  - `1. Original Images/a. Training Set/`: `413` `.jpg` files (`4288 × 2848` px)
  - `1. Original Images/b. Testing Set/`: `103` `.jpg` files (`4288 × 2848` px)
  - `2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv` (`413` rows)
  - `2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv` (`103` rows)
- **Original DR Grade Counts (`Retinopathy grade`, 0–4):**
  - Train (`N = 413`): `{0: 134, 1: 20, 2: 136, 3: 74, 4: 49}` (Non-referable `154`, Referable `259`)
  - Test (`N = 103`): `{0: 34, 1: 5, 2: 32, 3: 19, 4: 13}` (Non-referable `39`, Referable `64`)
- **Original DME Counts (`Risk of macular edema`, 0–2):**
  - Train: `{0: 177, 1: 41, 2: 195}` | Test: `{0: 45, 1: 10, 2: 48}`
- **EXIF Metadata:** Every raw image contains `9` EXIF tags (must be stripped before bundling any sample images in `web/`).

### 2.3 Factual Duplicate & Near-Duplicate Findings

1. **Missing Metadata:** `patient_id_column_present: false`, `quality_label_column_present: false`.
2. **Filename Numbering Reuse:** Both training and testing folders use `IDRiD_001..IDRiD_103` for distinct files. RetinaGate indexes images by byte SHA-256 and `<split>/<Image name>`.
3. **Exact Byte-Identical Pairs (`6` pairs across `516` files, `510` unique SHA-256 hashes; `0` within-test duplicates):**
   - Cross-split (`1` pair, conflicting DR grades): `train/IDRiD_118` (`DR=0, DME=0`) == `test/IDRiD_064` (`DR=3, DME=0`), SHA-256 `505330878f4d4186a71b8001570100b82b6b05cb431e81e2c259d8c584314708`.
   - Within-train conflicting DR (`2` pairs): `train/IDRiD_021` (`DR=1`) == `train/IDRiD_391` (`DR=2`); `train/IDRiD_028` (`DR=4`) == `train/IDRiD_327` (`DR=3`).
   - Within-train matching DR (`3` pairs): `train/IDRiD_045` (`DR=2, DME=0`) == `train/IDRiD_333` (`DR=2, DME=1`); `train/IDRiD_073` (`DR=2, DME=1`) == `train/IDRiD_375` (`DR=2, DME=1`); `train/IDRiD_079` (`DR=1, DME=0`) == `train/IDRiD_279` (`DR=1, DME=0`).
4. **Original-Resolution Near-Duplicate Pair (`1` within-train pair, `0` cross-split pairs):**
   - `train/IDRiD_013` (`DR=3, DME=0`, EXIF DateTime `2015:12:02 12:16:27`) and `train/IDRiD_397` (`DR=2, DME=0`, EXIF DateTime `2015:12:02 12:16:23`) show matching retinal landmarks and vessel structure (`central_fov_green_ncc = 0.96305`, `central_fov_vessel_hp_ncc = 0.71384`, `pixel_mae_uint8 = 38.9274`; visual comparison in `results/figures/m1_idrid_013_vs_397.png`).

### 2.4 Effective Counts Under Protocol (`configs/idrid_exclusion_manifest.json`)

- **Effective Training Set (`N = 403`, `10` excluded):** `{0: 133, 1: 18, 2: 132, 3: 72, 4: 48}` (Non-referable `151`, Referable `252`).
- **Primary Test Set (`N = 102`, excluding `test/IDRiD_064`):** `{0: 34, 1: 5, 2: 32, 3: 18, 4: 13}` (Non-referable `39`, Referable `63`).
- **Secondary Sensitivity Test Set (Official `N = 103`):** `{0: 34, 1: 5, 2: 32, 3: 19, 4: 13}` (Non-referable `39`, Referable `64`).

---

## 3. mBRSET Status (Deferred)

mBRSET (`5,164` images, `1,291` patients, PhysioNet Credentialed Health Data License v1.5.0+) remains **deferred** and is **not downloaded**. `DatasetAdapter` (`src/retinagate/data/adapter.py`) supports future external evaluation if authorized local access is provided.
