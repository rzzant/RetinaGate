export interface BootstrapCI {
  mean: number;
  std: number;
  ci_low: number;
  ci_high: number;
}

export interface EvidenceMetricPointCI {
  point: number;
  ci_low: number;
  ci_high: number;
  delta_point?: number;
  delta_ci_low?: number;
  delta_ci_high?: number;
  n_valid_resamples?: number;
  n_undefined_resamples?: number;
}

export interface GalleryItem {
  slot: string;
  group: 'success' | 'failure';
  canonical_id: string;
  source_sha256: string;
  dataset_attribution: string;
  corruption_family: string;
  severity: number;
  true_dr_grade: number;
  true_referable: boolean;
  pred_dr_grade: number;
  calibrated_p_referable: number;
  pred_referable: boolean;
  uncertainty_referable: number;
  abstained: boolean;
  referable_correct: boolean;
  attention_label: string;
  orig_url: string;
  cam_url: string;
  max_logit_diff_vs_onnx: number;
  max_cam_diff_vs_onnx: number;
}

export interface SelectiveCurveInfo {
  aurc: number;
  e_aurc: number;
  threshold_median: number;
  nested_oof_coverage: number;
  nested_oof_selective_risk: number;
  coverage_ci: BootstrapCI;
  selective_risk_ci: BootstrapCI;
  sensitivity_answered: number | null;
  specificity_answered: number | null;
  curve: Array<{ coverage: number; selective_risk: number; threshold: number }>;
}

export interface EvidenceBundle {
  schema_version: number;
  scope_disclaimer: string;
  dataset: {
    source: string;
    official_train_count: number;
    excluded_train_count: number;
    effective_train_count: number;
    primary_test_count: number;
    official_test_sensitivity_count: number;
    test_partitions_locked: boolean;
    m8_evaluation_status?: string;
  };
  frozen_policy: {
    model: {
      architecture: string;
      num_classes: number;
      head_type: string;
      coral_evaluated: boolean;
      selected_checkpoint_path: string;
      selected_checkpoint_sha256: string;
      selected_checkpoint_fold: number;
      selected_checkpoint_val_ce_loss: number;
      retrained_on_all_403: boolean;
    };
    calibration: {
      frozen_temperature_T: number;
      nested_oof_temperature_mean: number;
      nested_oof_temperatures_per_fold: number[];
    };
    selective_prediction: {
      primary_score: string;
      frozen_threshold_nested_median: number;
      pooled_dev_fit_threshold_reference: number;
    };
    quality_diagnostics: {
      is_learned_gradability_model: boolean;
      is_clinical_cutoff: boolean;
      clean_403_reference_bounds_p05_p95: {
        blur_laplacian_var_p01: number;
        blur_laplacian_var_p05: number;
        exposure_mean_luma_p05: number;
        exposure_mean_luma_p95: number;
        glare_saturated_fraction_p95: number;
        glare_saturated_fraction_p99: number;
      };
    };
    conformal_prediction: {
      status: string;
      coverage_guarantee_claimed: boolean;
    };
  };
  m3_comparison: {
    exp_a_frozen_logreg: {
      referable_auroc: number;
      referable_auroc_ci95: BootstrapCI;
      referable_auprc: number;
      qwk: number;
      macro_f1: number;
      accuracy: number;
    };
    exp_b_finetuned_efficientnet_b0: {
      referable_auroc: number;
      referable_auroc_ci95: BootstrapCI;
      referable_auprc: number;
      qwk: number;
      macro_f1: number;
      accuracy: number;
    };
  };
  m6_calibration: {
    pooled_temperature_T: number;
    nested_temperatures_per_fold: number[];
    raw: {
      nll_multiclass: number;
      brier_multiclass: number;
      brier_referable: number;
      ece_top_class: { ece: number };
      ece_referable: { ece: number };
    };
    nested_calibrated_oof: {
      nll_multiclass: number;
      brier_multiclass: number;
      brier_referable: number;
      ece_top_class: { ece: number };
      ece_referable: { ece: number };
    };
    bootstrap_2000_ci: {
      nested_calibrated?: Record<string, BootstrapCI>;
      calibrated_nested: Record<string, BootstrapCI>;
      raw: Record<string, BootstrapCI>;
      delta_nested_minus_raw: Record<string, BootstrapCI>;
    };
    conformal_prediction: { status: string; reason: string; coverage_guarantee_claimed: boolean };
  };
  m6_selective_curves: Record<string, SelectiveCurveInfo>;
  m6_quality_probe: {
    n_probe_images: number;
    n_probe_rows: number;
    clean_probe_slice: {
      quality_flag_rate: number;
      uncertainty_only_coverage: number;
      uncertainty_only_risk: number | null;
      joint_coverage: number;
      joint_risk: number | null;
    };
    corrupted_probe_all_50: {
      quality_flag_rate: number;
      uncertainty_only_coverage: number;
      uncertainty_only_risk: number | null;
      joint_coverage: number;
      joint_risk: number | null;
    };
    limitation_note: string;
  };
  m5_summary: {
    image_count_evaluated: number;
    total_condition_rows: number;
    clean_m3_oof_parity: {
      n_compared: number;
      pred_grade_matches: number;
      max_abs_logit_diff: number;
      mean_abs_logit_diff: number;
      tolerance: number;
      passed: boolean;
    };
    conditions: Record<
      string,
      {
        corruption_family: string;
        severity: number;
        raw_primary: Record<string, EvidenceMetricPointCI>;
        calibrated_nested_primary: Record<string, EvidenceMetricPointCI>;
      }
    >;
  };
  m7_onnx: {
    onnx_filename: string;
    onnx_size_bytes: number;
    onnx_size_mib: number;
    onnx_sha256: string;
    opset_version: number;
    fits_25mib_limit: boolean;
    fits_12mib_stretch_target: boolean;
    checkpoint_path: string;
    checkpoint_sha256: string;
  };
  m7_explainability: {
    cam_method: string;
    limitations: string[];
    parameter_randomisation_sanity_check: {
      sanity_check_passed: boolean;
      classifier_head_randomised: {
        n_images: number;
        mean_abs_pearson_r: number;
        mean_abs_spearman_rho: number;
        mean_top20_iou: number;
      };
      full_network_randomised: {
        n_images: number;
        mean_abs_pearson_r: number;
        mean_abs_spearman_rho: number;
        mean_top20_iou: number;
      };
    };
    development_gallery: GalleryItem[];
  };
}

export interface BrowserQualityDiagnostics {
  isLearnedGradabilityModel: false;
  fovAreaRatio: number;
  borderTouchFraction: number;
  meanLuma: number;
  underexposedFraction: number;
  overexposedFraction: number;
  glareSaturatedFraction: number;
  blurLaplacianVarProxy: number;
  warnings: string[];
}

export interface InferenceAnalysisResult {
  logits: number[];
  probsRaw: number[];
  probsCalibrated: number[];
  predGrade: number;
  referableProbCalibrated: number;
  referableUncertainty: number;
  maxProbUncertainty: number;
  predictiveEntropyNorm: number;
  decisionLabel: 'ANSWER' | 'ABSTAIN';
  referableCall: 'Referable (>= Grade 2)' | 'Non-Referable (< Grade 2)';
  camMaps: number[];
  latencyMs: number;
  quality: BrowserQualityDiagnostics;
}
