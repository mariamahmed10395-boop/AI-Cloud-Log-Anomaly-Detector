"""Central configuration for AI Cloud Log Anomaly Detector."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

APP_TITLE = "AI Cloud Log Anomaly Detector"
APP_SHORT_TITLE = "CloudLog AI SOC"
APP_SUBTITLE = "Linux & AWS CloudWatch Telemetry Anomaly Detection"
APP_VERSION = "1.0.0"

# Valid modes: "demo" | "real"
DEFAULT_MODEL_MODE = os.getenv("MODEL_MODE", "real").strip().lower()
if DEFAULT_MODEL_MODE not in {"demo", "real"}:
    raise ValueError(
        f"Invalid MODEL_MODE '{DEFAULT_MODEL_MODE}'. Expected 'demo' or 'real'."
    )

# Backward-compatible module constant required by architecture spec
MODEL_MODE: str = DEFAULT_MODEL_MODE

DEMO_MODELS: List[str] = [
    "Demo LSTM",
    "Demo BiLSTM",
    "Demo LSTM Autoencoder",
]

REAL_MODELS: List[str] = [
    "LSTM",
    "BiLSTM",
    "LSTM Autoencoder",
]

SUPPORTED_UPLOAD_EXTENSIONS: List[str] = ["csv", "json", "txt"]
MAX_UPLOAD_SIZE_MB: int = 25

AWS_DEFAULT_REGION: str = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
AWS_REGIONS: List[str] = [
    "us-east-1",
    "us-east-2",
    "us-west-1",
    "us-west-2",
    "eu-west-1",
    "eu-west-2",
    "eu-central-1",
    "ap-southeast-1",
    "ap-southeast-2",
    "ap-northeast-1",
    "me-south-1",
    "ca-central-1",
]

MODEL_ARTIFACTS_DIR: Path = Path(
    os.getenv("MODEL_ARTIFACTS_DIR", str(BASE_DIR / "model_artifacts"))
).resolve()

# Expected artifact layout for Real Mode integration (configurable by ML team)
REAL_MODEL_REGISTRY: Dict[str, Dict[str, str]] = {
    "LSTM": {
        "model_file": "best_lstm_model.pth",
        "scaler_file": "lstm_scaler.joblib",
        "encoder_file": "lstm_encoders.joblib",
        "config_file": "lstm_config.json",
        "framework": "pytorch",
        "description": "Unidirectional sequence classifier for log event streams.",
    },
    "BiLSTM": {
        "model_file": "best_bilstm_model.pth",
        "scaler_file": "bilstm_scaler.joblib",
        "encoder_file": "bilstm_encoders.joblib",
        "config_file": "bilstm_config.json",
        "framework": "pytorch",
        "description": "Bidirectional LSTM capturing forward and backward log context.",
    },
    "LSTM Autoencoder": {
        "model_file": "best_lstm_ae_model.pth",
        "scaler_file": "autoencoder_scaler.joblib",
        "encoder_file": "autoencoder_encoders.joblib",
        "config_file": "lstm_ae_config.json",
        "framework": "pytorch",
        "description": "Reconstruction-error sequence model for unsupervised anomaly scoring.",
    },
}

NAV_PAGES: List[Dict[str, str]] = [
    {"id": "Overview", "label": "Overview", "icon": "🛡️"},
    {"id": "Log Analysis", "label": "Log Analysis", "icon": "🔍"},
    {"id": "Detection Results", "label": "Detection Results", "icon": "📊"},
    {"id": "Anomaly Details", "label": "Anomaly Details", "icon": "🔬"},
    {"id": "Model Performance", "label": "Model Performance", "icon": "📈"},
    {"id": "Settings", "label": "Settings", "icon": "⚙️"},
]
