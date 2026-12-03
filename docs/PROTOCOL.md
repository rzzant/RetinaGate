# RetinaGate — Experimental Protocol (`PROTOCOL.md`)

**Status:** Finalized in M1 closeout; scheduled to be frozen with git tag `protocol-v1` in M2 prior to any model training.
**Research Question:** Can a retinal screening research model recognise when an image is too degraded or uncertain for a reliable research estimate, and abstain rather than confidently producing a misleading one? Diabetic retinopathy (DR) severity estimation on IDRiD is the example task.

---

## 1. Data Usage, Deduplication, and Leakage Controls

- **Canonical Dataset:** IDRiD (`B. Disease Grading`, DOI `10.21227/H25W98`, CC BY 4.0). Original images and labels are never modified.
- **Canonical Image Identifier:** `SHA-256` of image bytes alongside `<split>/<Image name>` (because `IDRiD_001..IDRiD_103` filenames are reused across train and test folders).
- **Exclusion Manifest (`configs/idrid_exclusion_manifest.json`):** Enforced by `IDRiDAdapter` across all training, cross-validation, and calibration loaders:
  - **Effective Training Set (`N = 403`, derived as `413 - 10 = 403` from official `413`):**
    - `413` official training images minus `10` excluded records = **`403` effective training images**:
      1. `-1` cross-split exact duplicate with conflicting DR grade: `train/IDRiD_118` (`DR=0`), byte-identical to `test/IDRiD_064` (`DR=3`).
      2. `-4` from two within-train exact byte-identical pairs with conflicting DR grades (both copies excluded): `train/IDRiD_021` (`1`) & `train/IDRiD_391` (`2`); `train/IDRiD_028` (`4`) & `train/IDRiD_327` (`3`).
      3. `-2` from one within-train original-resolution near-duplicate pair with conflicting DR grades (both copies excluded): `train/IDRiD_013` (`3`) & `train/IDRiD_397` (`2`).
      4. `-3` redundant byte-identical copies from three within-train pairs with matching DR grades (one canonical copy kept per pair): kept `train/IDRiD_045` (`2`), `train/IDRiD_073` (`2`), `train/IDRiD_079` (`1`); excluded `train/IDRiD_333` (`2`), `train/IDRiD_375` (`2`), `train/IDRiD_279` (`1`).
    - Total excluded: `1 + 4 + 2 + 3 = 10` (`413 - 10 = 403`).
    - Effective training DR counts: G0 `133`, G1 `18`, G2 `132`, G3 `72`, G4 `48` (Non-referable `151`, Referable `252`).
  - **Primary Test Evaluation (`N = 102`, excluding `test/IDRiD_064`):**
    - Excludes `test/IDRiD_064` due to its conflicting cross-split label with `train/IDRiD_118` (`DR=3` vs `0`).
    - Primary test DR counts: G0 `34`, G1 `5`, G2 `32`, G3 `18`, G4 `13` (Non-referable `39`, Referable `63`).
  - **Secondary Sensitivity Analysis (`N = 103`, Official Test Split):**
    - Preserves all `103` original official test images (including `test/IDRiD_064`) for a secondary sensitivity evaluation in Milestone 8.
    - Official test DR counts: G0 `34`, G1 `5`, G2 `32`, G3 `19`, G4 `13` (Non-referable `39`, Referable `64`).
- **Test-Split Lock:** Both `primary_test` (`102`) and `official_test_sensitivity` (`103`) remain locked until GATE 3 approval in Milestone 8, and are evaluated once by `scripts/evaluate_test.py` (which writes a lock file).
- **Partition Relationships (Disjoint vs. Nested Views):**
  - **Leakage-Prevention Disjointness (`dev` vs. `test`):** All development partitions (`effective_train`, `cv_dev`, `calibration`, `N = 403`) are strictly disjoint from both held-out test views (`primary_test` and `official_test_sensitivity`) by both `canonical_id` (`0` overlap) and byte `sha256` (`0` overlap), and contain zero excluded images (`verify_dev_records_clean`, `verify_partition_disjointness`).
  - **Nested Evaluation Views (`primary_test` ⊂ `official_test_sensitivity`):** `primary_test` (`N = 102`) is intentionally a strict subset of `official_test_sensitivity` (`N = 103`). They overlap on exactly `102` images and differ solely by `test/IDRiD_064`; therefore, pairwise disjointness is **never** asserted between those two test views (`verify_test_view_relationship` enforces this subset relationship instead).
- **Development CV & Fellow-Eye Leakage Caveat:** Stratified 5-fold CV on the `403` effective training images (fixed seed). Because IDRiD has no patient IDs or laterality metadata, fellow-eye correlation across folds cannot be excluded; CV estimates must be treated as potentially optimistic and this limitation stated prominently wherever CV results appear.
- **OOF Discipline:** Calibration, conformal quantiles, and abstention thresholds use out-of-fold (OOF) predictions only. Automated leakage tests verify disjoint manifests and zero SHA-256 overlap across splits.

---

## 2. Tasks, Metrics, and Uncertainty Intervals

- **Headline Task:** Referable DR (`grade >= 2`). Metrics: AUROC, AUPRC, sensitivity at fixed specificity (`0.90` and `0.95`), specificity at fixed sensitivity (`0.90`).
- **Secondary Task:** 5-grade ordinal severity (`0–4`): quadratic weighted kappa (QWK), accuracy, per-class recall. Grade 1 has only `18` effective training images and `5` test images; report it without strong claims.
- **Calibration:** Negative log-likelihood (NLL), Brier score, Expected Calibration Error (ECE with equal-mass bins, bin count reported, plus reliability diagram).
- **Selective Prediction:** Risk–coverage curves, Area Under the Risk–Coverage curve (AURC), selective risk at fixed coverages (`100%`, `90%`, `80%`, `70%`), and coverage at fixed target risk.
- **Conformal Prediction:** Empirical coverage and set size / abstention rate.
- **Confidence Intervals:** Stratified bootstrap (`2,000` resamples, fixed seed) for every test metric; for CV report fold mean and SD plus pooled-OOF bootstrap CIs. State plainly that `N = 102` (`103` sensitivity) yields wide intervals.

---

## 3. Models and Ablations

All models share the exact 5-fold CV split and `preprocess_spec.json` (`512 × 512` FOV-cropped RGB input):
- **Backbone:** EfficientNet-B0 (`timm`, ImageNet-pretrained; source & licence recorded in M5).
- **Head A (Primary):** Ordinal CORAL-style head (shared linear feature weight vector + `4` ordered biases), yielding `P(grade >= k)` for `k in {1,2,3,4}` and referable probability `P(grade >= 2)`. Exact Class Activation Map (CAM) over pooled spatial features is exported in the ONNX graph.
- **Baseline B:** Standard 5-class cross-entropy head.
- **Augmentation Ablation:**
  1. Standard geometric + mild photometric augmentation.
  2. Plus synthetic-corruption augmentation (using seeds and severity ranges disjoint from evaluation corruptions).
- Hyperparameters (epochs, learning rate, early stopping) are selected strictly by CV.

---

## 4. Calibration, Conformal Prediction, and Selective Uncertainty

- **Temperature Scaling:** Scalar temperature `T` fitted on pooled OOF ordinal logits. Limitation: the shipped model is retrained on all `403` effective training images, so OOF-derived `T` is an approximation; this mismatch is evaluated on test in M8.
- **Conformal Prediction:** Class-conditional (Mondrian) split conformal for binary referable DR at `alpha = 0.10` (primary), calibrated on OOF scores; abstain region is `{0, 1}` (both classes) or `{}` (empty set). Secondary: contiguous-interval conformal sets for 5-grade ordinal outputs. Exchangeability is violated (fellow-eye correlation, retrain mismatch, corruption shift), so coverage is described as **approximate and empirically evaluated**, never "guaranteed".
- **Uncertainty Scores Compared:** Max-probability, predictive entropy, conformal set size, `|p_referable - 0.5|`, and optional flip-TTA variance (noting `2x` browser cost) / Mahalanobis pooled-feature distance (with clear caveats).

---

## 5. Image-Quality Diagnostics & Controlled-Corruption Study

- **Image-Quality Diagnostics (Heuristics Only):** Transparent non-learned signal heuristics inside the fundus FOV: blur (variance of Laplacian and gradient energy at `512 px`), exposure (luminance percentiles and clipped fractions), glare (saturated-pixel fraction), and framing (FOV area ratio and border-touch). Thresholds are empirical percentiles of the effective training reference distribution and corruption sweeps—never clinical cut-offs.
- **Controlled Corruptions (10 families × 5 width-relative severity levels, deterministic per-image seeds):** Gaussian blur, motion blur, defocus, under-exposure, over-exposure, low contrast, synthetic glare, additive noise, JPEG compression, partial occlusion band, applied at the standardised `512 px` stage (documenting that real camera degradation precedes downsampling).
- **Development vs. Confirmatory:** Thresholds and quality-aware abstention policy are frozen on OOF in M6 (`configs/final.yaml`, tag `config-frozen`), then evaluated once on locked test data in M8.
- **Circularity Warning:** Because heuristic diagnostics are designed to respond to synthetic corruptions, detecting corruptions is partly by construction; the scientific question is whether diagnostics add predictive value about *model errors* at matched coverage beyond model uncertainty alone.

---

## 6. Pre-Registered Hypotheses (Reported as Supported / Not Supported / Inconclusive)

- **H1:** Referable AUROC and accuracy decrease with corruption severity.
- **H2:** Model confidence falls less than accuracy under corruption (calibration degrades, ECE rises).
- **H3:** Uncertainty-based abstention lowers selective risk on clean test data at matched coverage.
- **H4:** Combining quality diagnostics with uncertainty lowers selective risk on corrupted data vs. uncertainty alone, at matched coverage.
- **H5:** Corruption-augmented training improves robustness but may harm clean performance or calibration.

---

## 7. Explainability

- CAM visualisation only, labelled *"attention map, not lesion localisation"*.
- Must pass a parameter-randomisation sanity check (attention maps degrade when model weights are randomised).

---

## Protocol-Deviation Addendum (2026-11-30): Section 3 Head vs. M3 Exp B & M5 Scope

The original protocol specification in Sections 1–7 above is preserved verbatim and unmodified.

- **Pre-registered Section 3 architecture:** Section 3 originally registered an ordinal CORAL head (shared linear feature vector with 4 ordered biases yielding $P(\text{grade} \ge k)$ for $k \in \{1,2,3,4\}$) as the primary head and a 5-class cross-entropy head as Baseline B.
- **Actual M3 and M4 implementation:** M3 did not implement or train a CORAL ordinal head. Instead, M3 trained `M3 Exp A` (frozen ImageNet EfficientNet-B0 features + `LogisticRegression`, `results/m3_exp_a_report.json`) and `M3 Exp B` (`torchvision.models.efficientnet_b0` fine-tuned with inverse-frequency weighted 5-class cross-entropy over ICDR grades `[0, 1, 2, 3, 4]`, deriving referable probability as $P(\text{grade} \ge 2) = \sum_{c=2}^{4} \text{softmax}(\text{logits})_c$, `results/m3_exp_b_report.json`). Zero CORAL checkpoints or CORAL OOF results exist in the repository; consequently, no OOF empirical comparison between CORAL and 5-class weighted CE was ever generated.
- **Why the swept model is the 5-class weighted-CE model (`M3 Exp B`, `coral_evaluated=false`):** Between the two models actually trained in M3 (`N = 403` pooled 5-fold OOF development pool in `results/m3_model_comparison.json`, `results/m3_exp_a_report.json`, `results/m3_exp_b_report.json`, `results/m4_calibration_selective_report.json`, `configs/m4_frozen_dev_policy.json`, and `docs/M3_M4_TRAINING_CALIBRATION.md`):
  - **Headline development metrics (`results/m3_model_comparison.json`, `results/m4_calibration_selective_report.json`):** `M3 Exp A` (frozen features + `LogisticRegression`) recorded referable AUROC `0.9751 [0.9591, 0.9879]`, AUPRC `0.9828`, sensitivity at 90% specificity `0.9405`, 5-class QWK `0.8137 [0.7747, 0.8512]`, macro F1 `0.5359`, accuracy `0.6452`, raw multiclass NLL `1.2131`, raw top-class ECE `0.1962`, and raw referable ECE `0.0271` (rising after scalar temperature scaling `T = 2.483` to `0.0608`, nested `0.0658`). `M3 Exp B` (fine-tuned EfficientNet-B0, 5-class weighted CE) recorded referable AUROC `0.9768 [0.9641, 0.9879]`, AUPRC `0.9874`, sensitivity at 90% specificity `0.9563`, 5-class QWK `0.8181 [0.7738, 0.8553]`, macro F1 `0.5252`, accuracy `0.6402`, raw multiclass NLL `0.8012`, raw top-class ECE `0.0806`, and raw referable ECE `0.0490` (after temperature scaling `T = 1.135`: `0.0484`, nested `0.0498`).
  - **Selection criterion and optimism note:** With overlapping 95% CIs on headline referable AUROC and 5-class QWK (`delta = +0.0017` AUROC, `+0.0044` QWK, `-0.0108` macro F1) and lower raw referable ECE on `Exp A` (`0.0271` vs `0.0490`), `M3 Exp B` was chosen on the criterion of multiclass probability calibration (raw NLL `0.8012` vs `1.2131`; raw top-class ECE `0.0806` vs `0.1962`) together with stable post-temperature referable ECE (`0.0490 -> 0.0484` vs `Exp A` `0.0271 -> 0.0608`), and serves as the basis for the exploratory M4 policy (`configs/m4_frozen_dev_policy.json`, threshold `0.2583`). Because model selection and M5 OOF reporting use the same `N = 403` development OOF pool, this selection is mildly optimistic rather than independent validation.
- **Pre-test-access provenance:** Selection of `M3 Exp B` (`coral_evaluated=false`) for the M5 controlled-corruption sweep was decided strictly from the `N = 403` development OOF pool before any access to either held-out test partition (`102` primary test and `103` official test sensitivity recorded locked in `configs/dataset_exclusions.json` and `results/m1_exclusion_summary.json`; `test_partition_accessed: false`).
- **M5 controlled-corruption evaluation scope:** The M5 controlled-corruption evaluation (`scripts/run_m5_corruption_eval.py`, `src/retinagate/evaluation/m5_corruptions.py`) evaluates strictly the actual five-class weighted cross-entropy `M3 Exp B` fold checkpoints (`artifacts/m3_exp_b/fold_{0..4}_best.pt`). M5 does **not** evaluate the originally specified CORAL ordinal model (`coral_evaluated=false`), which remains unimplemented and untested under controlled corruptions.
- **Reporting discipline:** M5 reports (`results/m5/m5_smoke_report.json`, `results/m5/m5_robustness_report.json`) explicitly label the experiment as the 5-class weighted-CE (`M3 Exp B`) robustness evaluation (`coral_evaluated: false`), embed `ProtocolDiscrepancyNote` in provenance, and never describe `M3 Exp B` as CORAL.

---

## Protocol-Deviation Addendum (2026-12-01): M6 Conformal Deferral & Fast-Path Model Selection

The original Sections 1–7 and `2026-11-30` addendum above remain preserved verbatim.

- **Conformal prediction deferred (`NOT RUN`):** In the M6–M8 fast-path execution scope, class-conditional (Mondrian) and ordinal conformal prediction (`Section 2 & 4`) are deferred and explicitly marked **NOT RUN** (`src/retinagate/conformal/__init__.py`, `configs/m6_frozen_policy.json`, `results/m6_calibration_selective_report.json`).
  - **Implications:** No empirical conformal prediction set sizes, conformal abstention rates, or coverage bounds were calibrated or validated; no finite-sample or approximate conformal coverage guarantees are claimed. Selective abstention relies on calibrated probabilities (`temperature_scaling`) and deterministic uncertainty score thresholding (`referable_boundary` primary, `max_prob_complement` and `predictive_entropy_norm` documented).
- **Single-checkpoint fast-path selection without retrain (`Section 4`):** Consistent with preserving trained `M3 Exp B` checkpoints without retraining on all `403` images, M7 exports `artifacts/m3_exp_b/fold_3_best.pt` (`best_val_ce_loss = 0.74248`, `best_epoch = 5`, SHA-256 `da9691841215...`), selected solely by the pre-registered checkpoint selection criterion (`lowest_val_cross_entropy_loss` in `configs/m3_exp_b_finetune.json`). No test-partition images were touched.
- **Frozen policy path convention:** Consistent with existing repository configs (`configs/*.json`), the frozen development policy is persisted as `configs/m6_frozen_policy.json` (instead of `configs/final.yaml` referenced in Section 5).
- **Conformal status clarification (`not run`):** Conformal prediction was not implemented and was **not run** (`src/retinagate/conformal/__init__.py` is an explicitly labeled `IMPLEMENTED = False` placeholder).
- **Single-checkpoint approximation & Evidence-page interpretation:** Because `fold_3_best.pt` (`fold=3`, trained on `323` development images) is shipped without retraining while `T = 1.1346` (`pooled OOF`) and `tau = 0.3143` (`median nested LOFO`) originate from 5-fold pooled/nested OOF logits across all `403` examples, those calibration/threshold parameters are **approximate** for the single Fold-3 model. Likewise, `N = 403` OOF metrics shown on the web Evidence page characterize the 5-fold M3 Exp B procedure and are **not** the standalone performance of the shipped Fold-3 model.

---

## Protocol-Implementation Note (2026-12-02): M8 Pipeline & Exclusive `O_CREAT | O_EXCL` Lock

The original Sections 1–7 and `2026-11-30` / `2026-12-01` addenda above remain preserved verbatim.

- **Implemented M8 Pipeline (`src/retinagate/evaluation/m8_eval.py`, `scripts/evaluate_test.py`):** Evaluates frozen Fold-3 (`fold_3_best.pt` + verified FP32 ONNX CPU clean cross-check), frozen `configs/m6_frozen_policy.json` (`T = 1.1346`, `referable_boundary` $\tau = 0.3143$), `N = 102` `primary_test` (clean + 10×5 controlled corruptions at `512 px`), `N = 103` `official_test_sensitivity` (clean), and `2,000`-resample stratified bootstrap CIs (`seed = 2026`). Conformal prediction remains **NOT RUN**.
- **Exclusive One-Shot Lock & Read-Only Preflight:** `acquire_m8_lock_exclusive` uses OS-level create-if-absent `O_CREAT | O_EXCL` with no `--resume` or `--rerun` bypass arguments; any existing lock state (`RUNNING`, `INTERRUPTED`, `COMPLETED`, `UNKNOWN`, `CORRUPT`) fails closed. `scripts/prepare_m8_preflight.py` runs strictly read-only without mutating tracked files, while `scripts/evaluate_test.py` re-runs all preflight, clean-tree, six-pinned-hash, report-provenance, and live parity checks at startup prior to lock acquisition. M8 remains locked (`test_partition_accessed: false`).

---

## Final v1 Closeout Note (2026-12-03): Executed M8 Evaluation & Deferred Scope

The original Sections 1–7 and `2026-11-30` / `2026-12-01` / `2026-12-02` addenda above are preserved verbatim at their respective dates.

- **One-Shot M8 Execution Completed & Permanently Sealed:** Following explicit unlock approval, `scripts/evaluate_test.py` executed once on `2026-12-02` against `git_sha = 8ac2a8be9468e38880fc24da6349cb453d206e25`, producing [results/m8_test_lock.json](results/m8_test_lock.json) (`status = "COMPLETED"`), [results/m8/m8_test_report.json](results/m8/m8_test_report.json) (post-run strict-JSON serialization fix applied only to represent two `additive_noise_s4` `all_negative_roc_sentinel` thresholds as JSON `null` with unchanged metrics), and [results/m8/m8_test_predictions.csv](results/m8/m8_test_predictions.csv), summarized in [docs/M8_TEST_RESULTS.md](docs/M8_TEST_RESULTS.md). Any subsequent preflight or evaluation attempt against the completed lock fails closed. No model weights, `T`, or `tau` were tuned or retrained after test access.
- **v1 Deferred Scope Confirmation:** Both originally registered protocol components remain deferred in RetinaGate v1:
  1. **CORAL Ordinal Regression (`coral_evaluated = false`):** Deferred after M3; v1 evaluates 5-class weighted CE (`M3 Exp B` / `fold_3_best.pt`) only.
  2. **Conformal Prediction (`conformal_prediction.status = "NOT_RUN"`):** Deferred in M6–M8 (`src/retinagate/conformal/__init__.py` placeholder `IMPLEMENTED = False`); no empirical conformal coverage bounds or prediction sets are claimed.
