# RetinaGate M8 Test Evaluation Preflight (LOCKED)

> **STOP GATE ACTIVE:** Neither locked test partition (`primary_test`: `102`, `official_test_sensitivity`: `103`) has been unlocked, read from image/CSV labels, or evaluated (`test_partition_accessed: false`). Test execution requires explicit user authorization typing exact **`APPROVE M8 TEST UNLOCK`**.

---

## 1. Repository, Disk & Artifact Checksums

- **Git `HEAD` SHA at preflight:** `c0f49f3a715ef0ac17ca1f7e57fcb76ae96f4a3d` (`working_tree_dirty: True` — pending final M6/M7/M8-preflight commit before unlock).
- **Free disk space:** `14.22 GiB` (`>= 1.50 GiB` policy floor).
- **Selected Model Checkpoint:** `artifacts/m3_exp_b/fold_3_best.pt`
  - SHA-256: `da96918412150b7d47222c1f6add5bca6801588b1b795a0ff2c2e451d5be89f6` (`fold=3`, `retrained_on_all_403=false`)
- **Final FP32 ONNX Export:** `artifacts/m7_final/retinagate_exp_b_fold3_fp32.onnx` (`16609116` bytes, opset `18`)
  - SHA-256: `723b4e59f18d2915a0a8185d4c88480ce606c5fe1a80cdca6ebe4f9aee6d8156`
- **Frozen Decision Policy:** `configs/m6_frozen_policy.json`
  - SHA-256: `6aa1b9fa8455bde2ed9a1214df0bb01554276ad92542c83ca3b9380d6c8bc61e`
  - Temperature `T`: `1.134606338126036`
  - Primary score: `referable_boundary` (`tau = 0.31426977228223696`)
  - Conformal status: `NOT_RUN`
- **Preprocessing Spec:** `configs/preprocess_spec.json` (`sha256 = c98c74dabb00fe3ed2cab00e3242c3048652f2ee3e213c534acac000a92ef669`)
- **Dataset Exclusion Manifest:** `configs/idrid_exclusion_manifest.json` (`sha256 = eacc3d71c2285e4f01d4a0f84b2bbb010ace77b2440b0a07e2b8bf4d30682720`)
  - Effective train: `403` (`10` excluded per M1 visual overlap inspection)
  - Locked `primary_test`: `102`
  - Locked `official_test_sensitivity`: `103`

## 2. M6 & M7 Gate Readiness

- `m6_complete`: `True`
- `m7_onnx_export_passed`: `True`
- `m7_explainability_passed`: `True`
- `m7_browser_e2e_passed`: `True`

## 3. Planned One-Time M8 Command & Lock Rules

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python scripts/evaluate_test.py --unlock-phrase 'APPROVE M8 TEST UNLOCK' --policy configs/m6_frozen_policy.json --onnx artifacts/m7_final/retinagate_exp_b_fold3_fp32.onnx --primary-partition primary_test --sensitivity-partition official_test_sensitivity --seed 2026
```

1. Require explicit exact user phrase `APPROVE M8 TEST UNLOCK` and a clean Git tree.
2. Re-verify SHA-256 checksums of the checkpoint, FP32 ONNX binary, policy, preprocess spec, and exclusion manifest.
3. Evaluate `primary_test` (`N = 102`, clean + controlled corruptions) and `official_test_sensitivity` (`N = 103`, clean) **exactly once**.
4. Record a fail-closed one-shot lock (`results/m8_test_lock.json`) preventing repeated test runs.
