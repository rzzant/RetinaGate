# RetinaGate M5 Verification Notes & Architecture Traceability

**Branch:** `feat/m5-controlled-corruptions`  
**Scope:** M5 deterministic corruption library and evaluation runner verification prior to full `403 × 51` sweep approval. Both held-out test partitions (`primary_test`, `official_test_sensitivity`) remain locked and untouched.

---

## 1. `ProtocolDiscrepancyNote` Contents & Resolution

Stored verbatim in `src/retinagate/evaluation/m5_corruptions.py` (`ProtocolDiscrepancyNote`, `PROTOCOL_DISCREPANCY_NOTE`) and embedded in `results/m5/m5_smoke_report.json`:

- **Registered primary head (`docs/PROTOCOL.md` Section 3):** Ordinal CORAL-style head (shared linear feature vector + `4` ordered biases yielding `P(grade >= k)` for `k in {1, 2, 3, 4}`) plus 5-class cross-entropy baseline.
- **Evaluated M3 model (`M3 Exp B`):** `torchvision.models.efficientnet_b0` fine-tuned with inverse-frequency weighted 5-class cross-entropy (`artifacts/m3_exp_b/fold_{0..4}_best.pt`), outputting 5 raw ICDR logits `[0..4]` where referable probability is `sum(softmax(logits)[2:])`. `M3 Exp A` (frozen ImageNet features + `LogisticRegression`) is excluded as out of scope.
- **Which project rule is followed:** `docs/AGENT_RULES.md` Rules 1 & 2 (truthfulness and transparent reporting without retrospective protocol edits). Original Sections 1–7 of `docs/PROTOCOL.md` remain verbatim; a dated **Protocol-Deviation Addendum (2026-11-30)** appended to `docs/PROTOCOL.md` resolves the discrepancy formally, and M5 reports (`m5_smoke_report.json`, `m5_robustness_report.json`) explicitly label the CE robustness experiment (`experiment: "m5_exp_b_5class_weighted_ce_robustness"`, `coral_evaluated: false`).
- **Effect on scientific validity:** Evaluating M3 Exp B does **not** introduce leakage, metric distortion, or unverified claims—the 5-class CE + summed-referable robustness measurements are scientifically valid for the actually trained Exp B model. However, it leaves the pre-registered CORAL ordinal architecture unimplemented and untested on controlled corruptions, which must remain disclosed wherever M5 results appear.

---

## 2. Pre-Registered Parity Tolerance, Nested Temperature Limitation & Exploratory Abstention Status

- **Clean OOF parity tolerance (frozen prior to full sweep):** `1.0e-4` on `mps` and `5.0e-5` on `cpu` (`derive_clean_parity_tolerance`), derived from IEEE-754 `float32` unit roundoff (`eps = 1.192e-7`), cross-batch reduction differences (`val_batch_size=8` in M3 vs `batch_size=4` in M5), M2 cross-runtime empirical parity (`3.46e-6` vs `+1e-3` negative control `8.43e-4`), and M5 MPS smoke diff (`1.192e-6`), paired with a strict `100%` predicted-grade match requirement. This threshold will not be adjusted after observing full-sweep results.
- **Nested-temperature (`T_f`) limitation:** Each validation fold `f` uses `T_f` fit via leave-one-fold-out temperature scaling on the clean OOF logits of the other `4` folds (`[1.1400, 1.1162, 1.1603, 1.1479, 1.1077]` from `results/m4_calibration_selective_report.json`). While this avoids direct in-fold clean calibration leakage for `T_f`, nested temperatures still depend on clean IDRiD OOF predictions from folds whose images share unknown patient/fellow-eye structure (`patient_level_separation: false`) and are not re-fitted per corruption condition. Pooled `T = 1.134606338126036` is fit across all `403` clean OOF logits and reported strictly as a secondary descriptive reference.
- **Exploratory abstention policy status:** The uncertainty threshold `0.2583426937421007` (`configs/m4_frozen_dev_policy.json`, status `development_oof_proposed_policy_not_test_tuned`) is reported strictly as an exploratory development operating point, not independent validation and not a clinical cut-off. Joint quality-plus-uncertainty abstention remains explicitly deferred (`joint_quality_uncertainty_status: "deferred_no_frozen_selection_rule"`).
- **Synthetic `512 px` corruption scope:** Corruptions are applied post-FOV-crop and post-downsampling at the standardized `512 × 512` stage rather than pre-downsampling raw optical capture (`4288 × 2848`), and do not substitute for real ungradable fundus photographs.

---

## 3. Requirement-to-Test Traceability (M5 Sections A–E)

| Section / Requirement | Exact Test Name(s) | Status / Untested Notes |
|---|---|---|
| **A. Smoke exact 51 rows, 0 fail, 1 parity row** | `tests/test_m5_evaluation.py::test_evaluate_single_image_conditions_contracts_and_calibration`, `test_fail_closed_smoke_and_partial_full_never_register_manifest` | Verified (plus live `IDRiD_006` smoke run) |
| **A. Full exact 403×51=20,553 rows, 0 fail** | `tests/test_m5_evaluation.py::test_atomic_fold_persistence_stale_rejection_and_full_resume` *(micro `N=10×51`)* | Exact `403×51=20,553` full sweep **not run** (awaiting approval) |
| **A. Fail closed on fail/dup/missing/NaN logits & CLI exit != 0** | `test_validate_predictions_df_rejects_duplicates_missing_and_nonfinite`, `test_fail_closed_smoke_and_partial_full_never_register_manifest`, `test_full_mode_all_images_fail_fails_closed_and_preserves_manifest`, `test_cli_exits_nonzero_on_failure` | Verified (both partial and full-mode all-fail fail closed with exit != 0) |
| **A. Never register failed run; `results_manifest.json` SHA unchanged** | `test_fail_closed_smoke_and_partial_full_never_register_manifest`, `test_full_mode_all_images_fail_fails_closed_and_preserves_manifest`, `test_wrong_fold_checkpoint_fails_clean_parity_and_preserves_manifest`, `test_full_mode_refuses_dirty_git_tree_while_smoke_allows_it` | Verified (raw bytes & `sha256_file` before == after) |
| **A. Empty parity fails closed** | `test_empty_parity_and_tolerance_enforcement` | Verified (`passed=False`, `empty_clean_rows`) |
| **B. Atomic per-fold write & stale/corrupt resume rejection** | `test_atomic_fold_persistence_stale_rejection_and_full_resume`, `test_atomic_persistence_crash_injection_and_recovery`, `test_resume_with_all_five_finished_folds_skips_inference_to_combine_and_bootstrap` | Verified (includes mid-`os.replace` crash injection and all-5-fold skip straight to combine + bootstrap) |
| **B. Never accumulate all image tensors in RAM** | Checked via code structure & empirical smoke / 5-image benchmarks (`peak_heap <= 42.77 MiB`) | **Untested as a formal memory-cap pytest assertion** |
| **C. Full-mode 2,000 bootstrap default & explicit `--skip-bootstrap`** | `test_atomic_fold_persistence_stale_rejection_and_full_resume`, `test_cli_subprocess_bootstrap_default_and_skip_flag` | Verified via Python API and live `scripts/run_m5_corruption_eval.py` subprocess CLI |
| **C. Identical sampled IDs, 16 raw + 16 nested metrics, exact equivalence, JSON-safe `None`** | `test_paired_stratified_bootstrap_all_metrics_and_paired_identity`, `test_fast_exact_bootstrap_helpers_match_reference_modules`, `test_json_safe_nan_and_undefined_metric_handling` | Verified |
| **D. Wrong-fold / parity failure, dirty Git refusal (full only), provenance caveats** | `test_wrong_fold_checkpoint_fails_clean_parity_and_preserves_manifest`, `test_empty_parity_and_tolerance_enforcement`, `test_full_mode_refuses_dirty_git_tree_while_smoke_allows_it`, `test_atomic_fold_persistence_stale_rejection_and_full_resume` | Verified *(all-403 clean parity awaits full sweep)* |
| **D. Zero test-partition access** | `test_m5_evaluation_never_touches_test_partitions_and_rejects_bad_mode` | Verified *(`< 1.5 GiB` disk abort inside `run_m5_evaluation` shares `check_disk` logic tested in `tests/test_m0_guardrails.py`, not fault-injected inside M5)* |
| **E. Corruptions API, paired seeds, RGB order, immutability, empty FOV, mask match** | `tests/test_m5_corruptions.py` (`test_registered_families_severities_and_spec_hash`, `test_derive_corruption_seed_is_paired_deterministic_and_sensitive`, `test_fov_aware_all_black_returns_unchanged_fresh_copy`, `test_partial_occlusion_non_rectangular_fov_preserves_outside_pixels`, `test_foreground_mask_matches_preprocess_fov_semantics`, `test_cached_image_file_never_modified_if_present`, etc.) | Verified |
