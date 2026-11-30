"""RetinaGate M5 controlled-corruption evaluation package."""

from retinagate.evaluation.m5_corruptions import (
    PROTOCOL_DISCREPANCY_NOTE,
    SYNTHETIC_512_LIMITATION_NOTE,
    M5EvalConfig,
    M5EvaluationError,
    ProtocolDiscrepancyNote,
    build_condition_schedule,
    compute_condition_metrics,
    derive_clean_parity_tolerance,
    evaluate_single_image_conditions,
    load_verified_fold_checkpoint,
    measure_clean_oof_parity,
    paired_stratified_bootstrap_ci,
    run_m5_evaluation,
    sanitize_json_value,
    validate_predictions_df,
)

__all__ = [
    "M5EvalConfig",
    "M5EvaluationError",
    "PROTOCOL_DISCREPANCY_NOTE",
    "ProtocolDiscrepancyNote",
    "SYNTHETIC_512_LIMITATION_NOTE",
    "build_condition_schedule",
    "compute_condition_metrics",
    "derive_clean_parity_tolerance",
    "evaluate_single_image_conditions",
    "load_verified_fold_checkpoint",
    "measure_clean_oof_parity",
    "paired_stratified_bootstrap_ci",
    "run_m5_evaluation",
    "sanitize_json_value",
    "validate_predictions_df",
]
