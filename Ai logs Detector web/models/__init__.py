"""Models package exposing unified prediction, demo models, and real model adapters."""

from models.predictor import (
    PredictionBatch,
    get_available_models,
    predict_logs,
    predict_sequence_ensemble,
    run_detection_pipeline,
)
from models.real_models import (
    MissingModelArtifactError,
    RealModelIntegrationError,
    check_real_model_artifacts,
    load_real_evaluation_metrics,
)

__all__ = [
    "MissingModelArtifactError",
    "PredictionBatch",
    "RealModelIntegrationError",
    "check_real_model_artifacts",
    "get_available_models",
    "load_real_evaluation_metrics",
    "predict_logs",
    "predict_sequence_ensemble",
    "run_detection_pipeline",
]
