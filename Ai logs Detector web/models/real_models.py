"""Real Model Integration & Adapter Layer.

This module defines the production contract for loading trained LSTM, BiLSTM,
and LSTM Autoencoder models supplied by the ML team.

Important Rules:
- Never silently fall back to demo predictions if real model artifacts are missing.
- Never fabricate real-world evaluation metrics.
- Support model-specific input shapes, sequence lengths, scalers, and output adapters.
"""

from __future__ import annotations

import importlib.util
import json
import pickle
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import MODEL_ARTIFACTS_DIR, REAL_MODEL_REGISTRY
from preprocessing.processor import ProcessedLogs


_INT_SEQ_RE = re.compile(r"^[\[\(]?\s*\d+(?:[\s,]+\d+)*\s*[\]\)]?$")
_SYSLOG_HEADER_RE = re.compile(
    r"^[A-Z][a-z]{2}\s+\d+\s+\d{2}:\d{2}:\d{2}\s+\S+\s+[^:]+:\s*"
)
_IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
_AWS_TEXT_RE = re.compile(
    r"^(?:aws:)?AWS\s+(\S+)\s+(\S+).*?\buser=(\S+).*?\bstatus=(\S+)",
    re.IGNORECASE,
)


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
    config_path = base / spec["config_file"]
    if model_name == "LSTM Autoencoder" and not config_path.is_file():
        fallback_config = base / "lstm_ae_config_2.json"
        if fallback_config.is_file():
            config_path = fallback_config
    return {
        "base_dir": base,
        "model": base / spec["model_file"],
        "scaler": base / spec["scaler_file"],
        "encoder": base / spec["encoder_file"],
        "config": config_path,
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

        try:
            with open(self.paths["config"], "r", encoding="utf-8") as fh:
                config = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise RealModelIntegrationError(
                f"Cannot load model configuration '{self.paths['config']}': {exc}"
            ) from exc
        if not isinstance(config, dict):
            raise RealModelIntegrationError(
                f"Model configuration '{self.paths['config']}' must contain a JSON object."
            )
        self.config = config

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
        seq_len = int(self.config.get("sequence_length", self.config.get("seq_len", 10)))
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
        if len(scores) != len(processed_logs.records_df):
            raise RealModelIntegrationError(
                f"'{self.model_name}' returned {len(scores)} scores for "
                f"{len(processed_logs.records_df)} input records."
            )

        threshold = float(self.config.get("threshold", 0.5))
        records_df = processed_logs.records_df
        features_df = processed_logs.features_df

        predictions: List[Dict[str, Any]] = []
        for idx in range(len(records_df)):
            rec = records_df.iloc[idx]
            score = float(scores[idx])
            if "predicted_labels" in extra:
                label = str(extra["predicted_labels"][idx])
            else:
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
                        **{
                            k: v[idx] if isinstance(v, (list, np.ndarray)) and len(v) == len(records_df) else v
                            for k, v in extra.items()
                        },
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


def _clean_event_text(text: str) -> str:
    text = _IP_RE.sub("<IP>", str(text or ""))
    text = _HEX_RE.sub("<HEX>", text)
    return re.sub(r"\s+", " ", text).strip()


def _pad_event_sequence(tokens: List[int], vocab_size: int, seq_len: int) -> List[int]:
    tokens = [int(token) if 0 <= int(token) < vocab_size else 0 for token in tokens][-seq_len:]
    return [0] * (seq_len - len(tokens)) + tokens


def _load_event_vocab(artifacts_dir: Path) -> Dict[str, int]:
    vocab_path = artifacts_dir / "vocab.json"
    if not vocab_path.is_file():
        raise MissingModelArtifactError(
            f"Cannot tokenize raw logs: missing event vocabulary '{vocab_path}'."
        )
    try:
        with vocab_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise RealModelIntegrationError(f"Cannot read event vocabulary '{vocab_path}': {exc}") from exc
    if isinstance(data, dict) and isinstance(data.get("event_to_id"), dict):
        data = data["event_to_id"]
    if not isinstance(data, dict):
        raise RealModelIntegrationError(f"Event vocabulary '{vocab_path}' must contain a JSON object.")
    return {str(key): int(value) for key, value in data.items()}


def _load_drain_miner(artifacts_dir: Path) -> Any:
    miner_path = artifacts_dir / "drain3_miner.pkl"
    if not miner_path.is_file():
        raise MissingModelArtifactError(
            f"Cannot tokenize raw Linux logs: missing Drain parser artifact '{miner_path}'."
        )
    if importlib.util.find_spec("drain3") is None:
        raise RealModelIntegrationError(
            "The Drain3 package is required to tokenize raw logs. Install dependencies from requirements.txt."
        )
    try:
        with miner_path.open("rb") as file:
            return pickle.load(file)
    except (OSError, pickle.UnpicklingError, AttributeError, ImportError) as exc:
        raise RealModelIntegrationError(
            f"Cannot load Drain parser artifact '{miner_path}': {exc}"
        ) from exc


def _map_event_id(value: Any, vocab: Dict[str, int], vocab_size: int) -> Optional[int]:
    if isinstance(value, str):
        key = value.strip()
        if key in vocab:
            return vocab[key]
        if key.isdigit():
            value = int(key)
        else:
            return None
    if isinstance(value, (int, np.integer)):
        token = f"linux:{int(value)}"
        if token in vocab:
            return vocab[token]
        if 0 <= int(value) < vocab_size:
            return int(value)
    return None


def _raw_log_token(
    text: str,
    metadata: Dict[str, Any],
    source_name: str,
    vocab: Dict[str, int],
    miner: Any,
) -> int:
    raw_text = str(text).strip()
    if raw_text in vocab:
        return int(vocab[raw_text])

    if not metadata.get("eventSource") and (
        "aws" in source_name.lower() or "cloudwatch" in source_name.lower()
    ):
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            metadata = {**parsed, **metadata}

    if not metadata.get("eventSource"):
        aws_match = _AWS_TEXT_RE.match(raw_text)
        if aws_match:
            svc, event_name, user_type, status = aws_match.groups()
            token = _clean_event_text(
                f"AWS {svc} {event_name} user={user_type} status={status}"
            )
            return int(vocab.get(f"aws:{token}", 0))

    event_source = str(metadata.get("eventSource", "")).split(".")[0]
    event_name = str(metadata.get("eventName") or "UnknownEvent")
    identity = metadata.get("userIdentity")
    if isinstance(identity, dict):
        identity = identity.get("type")
    user_type = str(identity or "Unknown")
    status = str(metadata.get("errorCode") or "").strip() or "OK"

    if event_source or "aws" in source_name.lower() or "cloudwatch" in source_name.lower():
        token = _clean_event_text(
            f"AWS {event_source or 'unknown'} {event_name} user={user_type} status={status}"
        )
        return int(vocab.get(f"aws:{token}", 0))

    message = _SYSLOG_HEADER_RE.sub("", raw_text)
    message = _clean_event_text(message)
    cluster = miner.match(message, full_search_strategy="fallback")
    token = "linux:unknown" if cluster is None else f"linux:{cluster.cluster_id}"
    return int(vocab.get(token, 0))


def _prepare_event_sequences(
    processed_logs: ProcessedLogs,
    artifacts_dir: Path,
    vocab_size: int,
    seq_len: int,
) -> np.ndarray:
    records = processed_logs.records_df
    if records.empty:
        return np.empty((0, seq_len), dtype=np.int64)

    vocab = _load_event_vocab(artifacts_dir)
    rows: List[List[int]] = []
    history: List[int] = []
    miner = None

    for _, record in records.iterrows():
        metadata_value = record.get("metadata")
        metadata = metadata_value if isinstance(metadata_value, dict) else {}
        original_log = str(record.get("original_log", "")).strip()
        sequence = metadata.get("token_ids")
        if sequence is None:
            sequence = metadata.get("sequence")

        if isinstance(sequence, (list, tuple, np.ndarray)) and len(sequence) > 0:
            rows.append(_pad_event_sequence([int(value) for value in sequence], vocab_size, seq_len))
            continue
        if sequence is not None:
            sequence_id = _map_event_id(sequence, vocab, vocab_size)
            if sequence_id is not None:
                history.append(sequence_id)
                rows.append(_pad_event_sequence(history[-seq_len:], vocab_size, seq_len))
                continue

        event_value = metadata.get("event_id")
        if event_value is None:
            event_value = metadata.get("template")
        token_id = _map_event_id(event_value, vocab, vocab_size)
        if token_id is None and _INT_SEQ_RE.match(original_log):
            raw_ids = [int(value) for value in re.findall(r"\d+", original_log)]
            if len(raw_ids) > 1:
                rows.append(_pad_event_sequence(raw_ids, vocab_size, seq_len))
                continue
            token_id = _map_event_id(raw_ids[0], vocab, vocab_size)

        raw_record_source = str(record.get("source") or "").strip()
        if metadata.get("source_type"):
            row_source = str(metadata["source_type"]).strip()
        elif raw_record_source and not raw_record_source.lower().startswith("manual upload"):
            row_source = raw_record_source
        else:
            row_source = str(processed_logs.source_name or raw_record_source).strip()

        if token_id is None and row_source.lower() == "linux":
            tid = metadata.get("template_id")
            if tid is not None and str(tid).strip() != "":
                tid_str = str(tid).strip()
                tid_key = tid_str if tid_str in vocab else f"linux:{tid_str.split('.')[0]}"
                if tid_key in vocab:
                    token_id = vocab[tid_key]

        if token_id is None:
            if miner is None:
                miner = _load_drain_miner(artifacts_dir)
            token_id = _raw_log_token(
                original_log,
                metadata,
                row_source,
                vocab,
                miner,
            )

        history.append(token_id if 0 <= token_id < vocab_size else 0)
        rows.append(_pad_event_sequence(history[-seq_len:], vocab_size, seq_len))

    return np.asarray(rows, dtype=np.int64)


class _TokenSequenceAdapter(BaseRealModelAdapter):
    """Run a token-window classifier or autoencoder on the shared web pipeline."""

    ensemble_model_name: str

    def load_model(self) -> Any:
        if not self.config:
            self.load_config_and_preprocessors()
        from model_artifacts.predict_all import LogAnomalyEnsemble, ModelArtifactError

        self.model = LogAnomalyEnsemble(artifacts_dir=self.artifacts_dir)
        try:
            self.model.load_model(self.ensemble_model_name)
        except ModelArtifactError as exc:
            raise RealModelIntegrationError(str(exc)) from exc
        return self.model

    def prepare_model_input(self, processed_logs: ProcessedLogs) -> np.ndarray:
        seq_len = int(self.config.get("sequence_length", self.config.get("seq_len", 10)))
        return _prepare_event_sequences(
            processed_logs,
            self.artifacts_dir,
            int(self.config["vocab_size"]),
            seq_len,
        )

    def score_batch(self, model_input: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        if len(model_input) == 0:
            return np.array([], dtype=np.float32), {}
        if self.model is None:
            self.load_model()

        output = self.model.predict(model_input, model_names=[self.ensemble_model_name])
        model_output = output["models"][self.ensemble_model_name]
        labels = model_output["labels"]
        details: Dict[str, Any] = {
            "output_type": (
                "reconstruction_cross_entropy"
                if self.ensemble_model_name == "LSTM Autoencoder"
                else "sequence_classifier"
            ),
            "anomaly_probability": model_output["anomaly_probabilities"],
            "predicted_labels": [
                labels[index] for index in model_output["prediction_ids"]
            ],
            "input_sequence": model_input.tolist(),
        }
        if self.ensemble_model_name == "BiLSTM":
            details["class_probabilities"] = model_output["class_probabilities"]
        if self.ensemble_model_name == "LSTM Autoencoder":
            details["reconstruction_loss"] = model_output["scores"]
            details["per_token_errors"] = model_output["per_token_errors"]
        return np.asarray(model_output["scores"], dtype=np.float32), details


class LSTMModelAdapter(_TokenSequenceAdapter):
    """Adapter for the standalone one-logit LSTM classifier."""

    ensemble_model_name = "LSTM"


class BiLSTMModelAdapter(_TokenSequenceAdapter):
    """Adapter for the bidirectional two-class LSTM classifier."""

    ensemble_model_name = "BiLSTM"


class LSTMAutoencoderAdapter(_TokenSequenceAdapter):
    """Adapter for the token reconstruction LSTM autoencoder."""

    ensemble_model_name = "LSTM Autoencoder"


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
    """Load supplied evaluation metrics or normalize the individual training results.

    Returns None when no real evaluation results have been supplied.
    Never generates fake real-world metrics.
    """
    base = Path(artifacts_dir or MODEL_ARTIFACTS_DIR)
    metrics_path = base / "evaluation_metrics.json"
    if metrics_path.is_file():
        with metrics_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        data["is_simulated"] = False
        return data

    result_files = (
        ("LSTM", "lstm_results.json", "LSTM"),
        ("BiLSTM", "bilstm_results.json", "BiLSTM"),
        ("LSTM Autoencoder", "lstm_ae_results.json", "LSTM_Autoencoder"),
    )
    models: List[Dict[str, Any]] = []
    for model_name, filename, result_key in result_files:
        result_path = base / filename
        if not result_path.is_file():
            continue
        with result_path.open("r", encoding="utf-8") as fh:
            results = json.load(fh)
        if not isinstance(results, dict):
            raise RealModelIntegrationError(
                f"Expected a JSON object in model results file '{result_path}'."
            )
        metrics = results.get(result_key)
        if not isinstance(metrics, dict):
            raise RealModelIntegrationError(
                f"Expected a '{result_key}' metrics object in '{result_path}'."
            )
        models.append(
            {
                "model_name": model_name,
                "precision": metrics.get("anomaly_precision", metrics.get("precision", metrics.get("macro_precision"))),
                "recall": metrics.get("anomaly_recall", metrics.get("recall", metrics.get("macro_recall"))),
                "f1_score": metrics.get("anomaly_f1", metrics.get("f1_score", metrics.get("macro_f1"))),
                "accuracy": metrics.get("accuracy"),
                "roc_auc": metrics.get("roc_auc"),
                "confusion_matrix": metrics.get("confusion_matrix"),
                "inference_time_ms_per_100": None,
            }
        )
    if not models:
        return None
    return {"models": models, "is_simulated": False}