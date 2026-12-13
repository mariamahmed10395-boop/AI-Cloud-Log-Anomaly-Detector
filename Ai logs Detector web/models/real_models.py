"""Real Model Integration & Adapter Layer.

This module defines the production contract for loading trained LSTM, BiLSTM,
and LSTM Autoencoder models supplied by the ML team.

Important Rules:
- Never silently fall back to demo predictions if real model artifacts are missing.
- Never fabricate real-world evaluation metrics.
- Support model-specific input shapes, sequence lengths, scalers, and output adapters.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np

from config import MODEL_ARTIFACTS_DIR, REAL_MODEL_REGISTRY
from preprocessing.processor import ProcessedLogs


class RealModelIntegrationError(Exception):
    """Base exception for Real Mode model loading or inference errors."""


class MissingModelArtifactError(RealModelIntegrationError):
    """Raised when required trained model files or preprocessing artifacts are absent."""


def _resolve_artifact_paths(model_name: str, artifacts_dir: Optional[Path] = None) -> Dict[str, Path]:
    if model_name not in REAL_MODEL_REGISTRY:
        raise RealModelIntegrationError(
            f"Model '{model_name}' is not registered in REAL_MODEL_REGISTRY. "
            f"Registered real models: {list(REAL_MODEL_REGISTRY.keys())}"
        )
    base = Path(artifacts_dir or MODEL_ARTIFACTS_DIR)
    spec = REAL_MODEL_REGISTRY[model_name]
    return {
        "base_dir": base,
        "model": base / spec["model_file"],
        "scaler": base / spec["scaler_file"],
        "encoder": base / spec["encoder_file"],
        "config": base / spec["config_file"],
    }


def check_real_model_artifacts(model_name: str, artifacts_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Inspect whether trained model artifacts exist for the given real model."""
    paths = _resolve_artifact_paths(model_name, artifacts_dir)
    status = {
        "model_name": model_name,
        "artifacts_dir": str(paths["base_dir"]),
        "model_exists": paths["model"].is_file(),
        "config_exists": paths["config"].is_file(),
        "scaler_exists": paths["scaler"].is_file(),
        "encoder_exists": paths["encoder"].is_file(),
        "paths": {k: str(v) for k, v in paths.items() if k != "base_dir"},
    }
    missing_required = []
    if not status["model_exists"]:
        missing_required.append(paths["model"].name)
    if not status["config_exists"]:
        missing_required.append(paths["config"].name)
    status["ready"] = len(missing_required) == 0
    status["missing_required"] = missing_required
    return status


class BaseRealModelAdapter(ABC):
    """Abstract adapter allowing each trained model to use its own shape and output mapping."""

    def __init__(self, model_name: str, artifacts_dir: Optional[Path] = None) -> None:
        self.model_name = model_name
        self.artifacts_dir = Path(artifacts_dir or MODEL_ARTIFACTS_DIR)
        self.paths = _resolve_artifact_paths(model_name, self.artifacts_dir)
        self.config: Dict[str, Any] = {}
        self.scaler: Any = None
        self.encoders: Any = None
        self.model: Any = None

    def load_config_and_preprocessors(self) -> Dict[str, Any]:
        """Load model config JSON and optional scaler/encoder artifacts."""
        status = check_real_model_artifacts(self.model_name, self.artifacts_dir)
        if not status["ready"]:
            raise MissingModelArtifactError(
                f"Cannot run Real Mode for '{self.model_name}'. Missing required artifact(s) in "
                f"'{self.artifacts_dir}': {', '.join(status['missing_required'])}. "
                "See MODEL_INTEGRATION.md for instructions."
            )

        with open(self.paths["config"], "r", encoding="utf-8") as fh:
            self.config = json.load(fh)

        if self.paths["scaler"].is_file():
            self.scaler = joblib.load(self.paths["scaler"])
        if self.paths["encoder"].is_file():
            self.encoders = joblib.load(self.paths["encoder"])
        return self.config

    def load_model(self) -> Any:
        """Load the trained model binary using PyTorch or joblib/custom framework."""
        if not self.config:
            self.load_config_and_preprocessors()

        model_path = self.paths["model"]
        suffix = model_path.suffix.lower()

        if suffix in {".pt", ".pth"}:
            try:
                import torch
            except ImportError as exc:
                raise RealModelIntegrationError("PyTorch is required to load .pt/.pth model artifacts.") from exc

            try:
                # Try TorchScript first (recommended portable deployment format)
                self.model = torch.jit.load(str(model_path), map_location="cpu")
                self.model.eval()
                return self.model
            except Exception:
                loaded = torch.load(str(model_path), map_location="cpu", weights_only=False)
                if hasattr(loaded, "eval"):
                    loaded.eval()
                    self.model = loaded
                    return self.model
                raise RealModelIntegrationError(
                    f"Loaded '{model_path.name}' as a state_dict/object without eval(). "
                    "Export a TorchScript module (`torch.jit.script` / `torch.jit.trace`) or instantiate your "
                    "model architecture inside the adapter in models/real_models.py."
                )

        if suffix in {".joblib", ".pkl"}:
            self.model = joblib.load(model_path)
            return self.model

        raise RealModelIntegrationError(
            f"Unsupported model file extension '{suffix}' for '{model_path.name}'. "
            "Extend BaseRealModelAdapter.load_model() in models/real_models.py for this format."
        )

    def get_preprocessing_spec(self) -> Tuple[Optional[List[str]], int, Any, Any]:
        """Return (feature_columns, sequence_length, scaler, encoders) configured for this model."""
        if not self.config:
            self.load_config_and_preprocessors()
        feature_cols = self.config.get("feature_columns")
        seq_len = int(self.config.get("sequence_length", 10))
        return feature_cols, seq_len, self.scaler, self.encoders

    @abstractmethod
    def prepare_model_input(self, processed_logs: ProcessedLogs) -> np.ndarray:
        """Convert ProcessedLogs into the exact tensor shape expected by this model."""

    @abstractmethod
    def score_batch(self, model_input: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Run inference and return (anomaly_scores_1d, extra_info)."""

    def predict(self, processed_logs: ProcessedLogs) -> Dict[str, Any]:
        """Execute real model inference and format results into the standardized structure."""
        t0 = time.perf_counter()
        if self.model is None:
            self.load_model()

        model_input = self.prepare_model_input(processed_logs)
        scores, extra = self.score_batch(model_input)

        threshold = float(self.config.get("threshold", 0.5))
        records_df = processed_logs.records_df
        features_df = processed_logs.features_df

        predictions: List[Dict[str, Any]] = []
        for idx in range(len(records_df)):
            rec = records_df.iloc[idx]
            score = float(scores[idx])
            label = "Anomaly" if score >= threshold else "Normal"
            feat_row = features_df.iloc[idx].to_dict() if not features_df.empty else {}

            predictions.append(
                {
                    "record_id": str(rec["record_id"]),
                    "original_log": str(rec["original_log"]),
                    "timestamp": str(rec["timestamp"]),
                    "timestamp_dt": rec["timestamp_dt"],
                    "prediction": label,
                    "anomaly_score": round(score, 6),
                    "model_name": self.model_name,
                    "severity": None,  # Do not invent severity unless explicitly returned by model
                    "source": str(rec["source"]),
                    "host": str(rec.get("host", "")),
                    "level": str(rec.get("level", "")),
                    "is_simulated": False,
                    "additional_outputs": {
                        "mode": "real",
                        "threshold": threshold,
                        "sequence_length": processed_logs.sequence_length,
                        "features": feat_row,
                        "metadata": rec.get("metadata", {}),
                        **{k: v[idx] if isinstance(v, (list, np.ndarray)) and len(v) == len(records_df) else v for k, v in extra.items()},
                    },
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "predictions": predictions,
            "inference_time_ms": elapsed_ms,
            "threshold": threshold,
            "is_simulated": False,
        }


class _SequenceClassifierAdapter(BaseRealModelAdapter):
    """Shared sequence inference logic for LSTM and BiLSTM classifiers."""

    def prepare_model_input(self, processed_logs: ProcessedLogs) -> np.ndarray:
        expected_seq = int(self.config.get("sequence_length", processed_logs.sequence_length))
        seq = processed_logs.sequences
        if seq.shape[1] != expected_seq:
            raise RealModelIntegrationError(
                f"Input sequence length mismatch for '{self.model_name}': "
                f"expected {expected_seq}, got {seq.shape[1]}."
            )
        return seq.astype(np.float32)

    def score_batch(self, model_input: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        if len(model_input) == 0:
            return np.array([], dtype=np.float32), {}

        if hasattr(self.model, "predict_proba"):
            flat = model_input.reshape(model_input.shape[0], -1)
            probs = self.model.predict_proba(flat)[:, -1]
            return np.asarray(probs, dtype=np.float32), {"output_type": "probability"}

        import torch

        with torch.no_grad():
            tensor_in = torch.from_numpy(model_input)
            raw_out = self.model(tensor_in)
            if isinstance(raw_out, (tuple, list)):
                raw_out = raw_out[0]
            out_np = raw_out.detach().cpu().numpy()

        if out_np.ndim == 2 and out_np.shape[1] == 2:
            # Two-class logits -> softmax probability of Anomaly class (index 1)
            exp = np.exp(out_np - np.max(out_np, axis=1, keepdims=True))
            probs = (exp / np.sum(exp, axis=1, keepdims=True))[:, 1]
        else:
            probs = 1.0 / (1.0 + np.exp(-np.clip(out_np.reshape(-1), -30, 30)))
            # If output already looks like [0, 1] probability and config marks it so, use directly
            if self.config.get("output_is_probability", False):
                probs = np.clip(out_np.reshape(-1), 0.0, 1.0)
        return np.asarray(probs, dtype=np.float32), {"output_type": "sequence_classifier"}


class LSTMModelAdapter(_SequenceClassifierAdapter):
    """Adapter for the trained unidirectional LSTM model."""


class BiLSTMModelAdapter(_SequenceClassifierAdapter):
    """Adapter for the trained bidirectional BiLSTM model."""


class LSTMAutoencoderAdapter(BaseRealModelAdapter):
    """Adapter for the trained LSTM Autoencoder (computes reconstruction MSE anomaly score)."""

    def prepare_model_input(self, processed_logs: ProcessedLogs) -> np.ndarray:
        expected_seq = int(self.config.get("sequence_length", processed_logs.sequence_length))
        seq = processed_logs.sequences
        if seq.shape[1] != expected_seq:
            raise RealModelIntegrationError(
                f"Input sequence length mismatch for '{self.model_name}': "
                f"expected {expected_seq}, got {seq.shape[1]}."
            )
        return seq.astype(np.float32)

    def score_batch(self, model_input: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        if len(model_input) == 0:
            return np.array([], dtype=np.float32), {}

        import torch

        with torch.no_grad():
            tensor_in = torch.from_numpy(model_input)
            reconstructed = self.model(tensor_in)
            if isinstance(reconstructed, (tuple, list)):
                reconstructed = reconstructed[0]
            recon_np = reconstructed.detach().cpu().numpy()

        if recon_np.shape != model_input.shape:
            raise RealModelIntegrationError(
                f"Autoencoder output shape {recon_np.shape} does not match input shape {model_input.shape}."
            )
        mse = np.mean((model_input - recon_np) ** 2, axis=(1, 2))
        return np.asarray(mse, dtype=np.float32), {"output_type": "reconstruction_mse", "reconstruction_mse": mse}


REAL_MODEL_ADAPTERS = {
    "LSTM": LSTMModelAdapter,
    "BiLSTM": BiLSTMModelAdapter,
    "LSTM Autoencoder": LSTMAutoencoderAdapter,
}


def get_real_model_adapter(model_name: str, artifacts_dir: Optional[Path] = None) -> BaseRealModelAdapter:
    """Instantiate the adapter corresponding to `model_name`."""
    if model_name not in REAL_MODEL_ADAPTERS:
        raise RealModelIntegrationError(
            f"No adapter registered for real model '{model_name}'. "
            f"Available real models: {list(REAL_MODEL_ADAPTERS.keys())}"
        )
    return REAL_MODEL_ADAPTERS[model_name](model_name=model_name, artifacts_dir=artifacts_dir)


def run_real_model(
    processed_logs: ProcessedLogs,
    model_name: str,
    artifacts_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run Real Mode inference via the model-specific adapter."""
    adapter = get_real_model_adapter(model_name, artifacts_dir=artifacts_dir)
    return adapter.predict(processed_logs)


def load_real_evaluation_metrics(artifacts_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Load genuine ML team evaluation metrics from model_artifacts/evaluation_metrics.json.

    Returns None when real evaluation metrics have not been supplied yet.
    Never generates fake real-world metrics.
    """
    base = Path(artifacts_dir or MODEL_ARTIFACTS_DIR)
    metrics_path = base / "evaluation_metrics.json"
    if not metrics_path.is_file():
        return None
    with open(metrics_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    data["is_simulated"] = False
    return data
