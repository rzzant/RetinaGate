"""RetinaGate CV training pipeline."""

from retinagate.training.cached_dataset import CachedRetinalDataset, load_cache_entries
from retinagate.training.dataset import RetinalTrainingDataset
from retinagate.training.smoke_train import (
    SmokeTrainConfig,
    run_training_smoke,
    select_smoke_subset,
)
from retinagate.training.splits import (
    build_stratified_cv_folds,
    save_cv_folds,
    verify_cv_folds,
)

__all__ = [
    "CachedRetinalDataset",
    "RetinalTrainingDataset",
    "SmokeTrainConfig",
    "build_stratified_cv_folds",
    "load_cache_entries",
    "run_training_smoke",
    "save_cv_folds",
    "select_smoke_subset",
    "verify_cv_folds",
]
