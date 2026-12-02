# RetinaGate M8 Test Evaluation Preflight (LOCKED)

> **STOP GATE ACTIVE:** Neither locked test partition (`primary_test`: `102`, `official_test_sensitivity`: `103`) has been unlocked, read from image/CSV labels, or evaluated (`test_partition_accessed: false`). Test execution requires explicit user authorization typing exact **`APPROVE M8 TEST UNLOCK`**.

---

## 1. Read-Only Preflight Verification & Pinned SHA-256 Registry

To prevent tracked-file mutation and Git clean-tree circularity, `scripts/prepare_m8_preflight.py` runs strictly **read-only** by default: it verifies clean Git status (with `--require-clean-tree`), disk space (`>= 1.50 GiB`), live CPU PyTorch-vs-ONNX parity (`<= 5e-5`), independent M6/M7 report contents/provenance, and all **six** independently pinned SHA-256 checksums directly in `src/retinagate/evaluation/m8_eval.py` without writing to tracked reports or `results/results_manifest.json`:

- **Selected Model Checkpoint:** `artifacts/m3_exp_b/fold_3_best.pt`
  - Pinned SHA-256: `da96918412150b7d47222c1f6add5bca6801588b1b795a0ff2c2e451d5be89f6` (`fold=3`, `retrained_on_all_403=false`)
- **Final FP32 ONNX Export:** `artifacts/m7_final/retinagate_exp_b_fold3_fp32.onnx` (`16609116` bytes, opset `18`)
  - Pinned SHA-256: `723b4e59f18d2915a0a8185d4c88480ce606c5fe1a80cdca6ebe4f9aee6d8156`
- **Frozen Decision Policy:** `configs/m6_frozen_policy.json`
  - Pinned SHA-256: `6aa1b9fa8455bde2ed9a1214df0bb01554276ad92542c83ca3b9380d6c8bc61e`
  - Temperature `T`: `1.134606338126036` (pooled OOF fit; approximate for Fold 3)
  - Primary score: `referable_boundary` (`tau = 0.31426977228223696`; median nested LOFO fit, approximate for Fold 3)
  - Conformal status: `NOT_RUN`
- **Preprocessing Spec:** `configs/preprocess_spec.json`
  - Pinned SHA-256: `c98c74dabb00fe3ed2cab00e3242c3048652f2ee3e213c534acac000a92ef669`
- **CV Folds Specification:** `configs/cv_folds_403_seed2026.json`
  - Pinned SHA-256: `9121a8424ac3eaa49d403a3edb812ed5a367c4497a894df4289b91d6d55bd869`
- **Dataset Exclusion Manifest:** `configs/idrid_exclusion_manifest.json`
  - Pinned SHA-256: `eacc3d71c2285e4f01d4a0f84b2bbb010ace77b2440b0a07e2b8bf4d30682720`
  - Effective train: `403` (`10` excluded per M1 visual overlap inspection)
  - Locked `primary_test`: `102`
  - Locked `official_test_sensitivity`: `103`

## 2. Read-Only Preflight & Planned One-Time M8 Commands

Read-only verification (after final clean commit, modifies zero files):

```bash
uv run python scripts/prepare_m8_preflight.py --require-clean-tree
```

Authorized one-time M8 execution (ONLY after explicit **`APPROVE M8 TEST UNLOCK`**):

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python scripts/evaluate_test.py \
  --unlock-phrase 'APPROVE M8 TEST UNLOCK' \
  --dataset-root data/raw/idrid \
  --seed 2026 \
  --batch-size 4
```

## 3. Startup Preflight & Exclusive One-Shot Lock Architecture (`scripts/evaluate_test.py`)

1. Re-runs `verify_m8_preflight(...)` and metadata-only dataset structure validation (`verify_dataset_structure_metadata_only`, checking expected root/directories/CSV paths with zero CSV reads, test enumeration, or test hashing) at startup before creating a lock or opening any test record. If `--dataset-root` (default `data/raw/idrid`) is missing or invalid, execution exits nonzero before lock creation.
2. Acquires `results/m8_test_lock.json` atomically using **`os.open(..., os.O_CREAT | os.O_EXCL | os.O_WRONLY)`** (create-if-absent semantics) before reading `primary_test` or `official_test_sensitivity`.
3. Provides **zero** self-authorizing `--resume` or `--rerun` flags. Any existing lock file (`RUNNING`, `INTERRUPTED`, `COMPLETED`, `UNKNOWN`, or `CORRUPT`/partial) fails closed immediately and is never automatically deleted, overwritten, or reset.
4. Evaluates clean `primary_test` (`N = 102`), 10×5 controlled corruptions (`seed = 2026`), and clean `official_test_sensitivity` (`N = 103`), persists results atomically, and transitions the exclusively held lock to `COMPLETED` (or `INTERRUPTED` on exception/`KeyboardInterrupt`).
