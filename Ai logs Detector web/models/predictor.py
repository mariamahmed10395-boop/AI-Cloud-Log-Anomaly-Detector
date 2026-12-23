"""Unified Prediction Interface for Demo Mode and Real Mode.

Frontend pages and data connectors call `predict_logs` or `run_detection_pipeline`
without needing to know whether predictions come from temporary demo rules or
trained Deep Learning model weights.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from config import DEMO_MODELS, MODEL_MODE, REAL_MODELS
from models.demo_models import run_demo_model
from models.real_models import get_real_model_adapter, run_real_model
from preprocessing.processor import ProcessedLogs, preprocess_logs

logger = logging.getLogger(__name__)


@dataclass
class PredictionBatch:
    """Standardized batch output returned by `predict_logs`."""

    model_name: str
    model_mode: str
    source_name: str
    is_simulated: bool
    predictions: List[Dict[str, Any]] = field(default_factory=list)
    results_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    inference_time_ms: float = 0.0
    threshold: float = 0.5
    stats: Dict[str, Any] = field(default_factory=dict)


def get_available_models(model_mode: Optional[str] = None) -> List[str]:
    """Return selectable model names for the active mode."""
    mode = (MODEL_MODE if model_mode is None else model_mode).strip().lower()
    if mode not in {"demo", "real"}:
        raise ValueError(f"Invalid MODEL_MODE '{mode}'. Expected 'demo' or 'real'.")
    return list(REAL_MODELS) if mode == "real" else list(DEMO_MODELS)


def _predictions_to_dataframe(predictions: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert standardized prediction records into a UI-ready DataFrame."""
    if not predictions:
        return pd.DataFrame(
            columns=[
                "record_id",
                "timestamp",
                "original_log",
                "prediction",
                "anomaly_score",
                "model_name",
                "severity",
                "source",
                "is_simulated",
            ]
        )

    rows = []
    for item in predictions:
        rows.append(
            {
                "record_id": item["record_id"],
                "timestamp": item["timestamp"],
                "timestamp_dt": item.get("timestamp_dt"),
                "original_log": item["original_log"],
                "prediction": item["prediction"],
                "anomaly_score": item["anomaly_score"],
                "model_name": item["model_name"],
                "severity": item.get("severity") if item.get("severity") is not None else "N/A",
                "source": item.get("source", "Unknown"),
                "host": item.get("host", ""),
                "level": item.get("level", ""),
                "is_simulated": item.get("is_simulated", True),
            }
        )
    return pd.DataFrame(rows)


def predict_logs(
    processed_logs: ProcessedLogs,
    model_name: str,
    model_mode: Optional[str] = None,
) -> PredictionBatch:
    """Unified prediction entrypoint used across the entire application.

    Args:
        processed_logs: Output from `preprocessing.processor.preprocess_logs`.
        model_name: Selected model name (Demo or Real depending on mode).
        model_mode: Optional override ('demo' or 'real'); defaults to `config.MODEL_MODE`.
    """
    mode = (MODEL_MODE if model_mode is None else model_mode).strip().lower()
    if mode not in {"demo", "real"}:
        raise ValueError(f"Invalid MODEL_MODE '{mode}'. Expected 'demo' or 'real'.")

    if mode == "demo":
        raw_result = run_demo_model(processed_logs, model_name=model_name)
    else:
        raw_result = run_real_model(processed_logs, model_name=model_name)

    preds = raw_result["predictions"]
    df = _predictions_to_dataframe(preds)

    total = len(df)
    anomalies = int((df["prediction"] == "Anomaly").sum()) if total else 0
    normal = total - anomalies
    rate = round((anomalies / total) * 100.0, 2) if total else 0.0

    stats = {
        "total_records": total,
        "normal_records": normal,
        "anomalous_records": anomalies,
        "anomaly_rate_pct": rate,
        "inference_time_ms": raw_result.get("inference_time_ms", 0.0),
        "threshold": raw_result.get("threshold", 0.5),
        "preprocessing": processed_logs.stats,
    }

    return PredictionBatch(
        model_name=model_name,
        model_mode=mode,
        source_name=processed_logs.source_name,
        is_simulated=bool(raw_result.get("is_simulated", mode == "demo")),
        predictions=preds,
        results_df=df,
        inference_time_ms=float(raw_result.get("inference_time_ms", 0.0)),
        threshold=float(raw_result.get("threshold", 0.5)),
        stats=stats,
    )


def run_detection_pipeline(
    raw_records: List[Dict[str, Any]],
    source_name: str,
    model_name: str,
    model_mode: Optional[str] = None,
) -> PredictionBatch:
    """Execute shared preprocessing followed by unified model prediction.

    In Real Mode, loads the model's matching preprocessing configuration (feature order,
    sequence length, scaler, encoders) before executing `preprocess_logs` so both
    manual uploads and AWS CloudWatch records use identical model-aligned preprocessing.
    """
    mode = (MODEL_MODE if model_mode is None else model_mode).strip().lower()
    if mode not in {"demo", "real"}:
        raise ValueError(f"Invalid MODEL_MODE '{mode}'. Expected 'demo' or 'real'.")

    if mode == "real":
        adapter = get_real_model_adapter(model_name)
        feature_cols, seq_len, scaler, encoders = adapter.get_preprocessing_spec()
        processed = preprocess_logs(
            raw_records=raw_records,
            source_name=source_name,
            pipeline_mode="real",
            sequence_length=seq_len,
            feature_columns=feature_cols,
            scaler=scaler,
            encoders=encoders,
        )
    else:
        processed = preprocess_logs(
            raw_records=raw_records,
            source_name=source_name,
            pipeline_mode="demo",
        )

    return predict_logs(processed_logs=processed, model_name=model_name, model_mode=mode)


def predict_sequence_ensemble(sequences: Any) -> Dict[str, Any]:
    """Run all three trained models on fixed-length event-ID sequences."""
    from model_artifacts.predict_all import LogAnomalyEnsemble

    try:
        result = LogAnomalyEnsemble().predict(sequences)
    except (ImportError, OSError, RuntimeError, TypeError, ValueError):
        logger.exception("Real ensemble sequence inference failed")
        raise
    return {
        **result,
        "model_mode": "real",
        "is_demo": False,
        "is_simulated": False,
    }
