"""Temporary Deterministic Demo Models (Simulation Only).

IMPORTANT:
These models are deterministic, rule-based simulations intended solely for testing
and demonstrating the end-to-end application before the ML team integrates real
trained LSTM, BiLSTM, and LSTM Autoencoder weights.
They do NOT perform actual Deep Learning inference or confirm malicious attacks.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np

from preprocessing.processor import ProcessedLogs


DEMO_THRESHOLDS: Dict[str, float] = {
    "Demo LSTM": 0.55,
    "Demo BiLSTM": 0.52,
    "Demo LSTM Autoencoder": 0.58,
}


def _compute_rule_signals(feat_row: Dict[str, float], log_text: str) -> Dict[str, Any]:
    """Extract deterministic heuristic indicators from a single preprocessed feature row."""
    low = log_text.lower()
    triggers: List[str] = []

    failed_auth = feat_row.get("has_failed_auth_kw", 0.0) >= 1.0
    failed_burst = feat_row.get("failed_auth_burst_60s", 0.0)
    priv_kw = feat_row.get("has_privilege_kw", 0.0) >= 1.0
    err_kw = feat_row.get("has_error_kw", 0.0) >= 1.0
    probe_kw = feat_row.get("has_network_probe_kw", 0.0) >= 1.0
    burst_60 = feat_row.get("burst_count_60s", 1.0)
    ip_freq = feat_row.get("ip_frequency", 0.0)
    special_ratio = feat_row.get("special_char_ratio", 0.0)

    if failed_auth and failed_burst >= 3.0:
        triggers.append(f"Repeated failed authentication pattern ({int(failed_burst)} events in 60s)")
    elif failed_auth:
        triggers.append("Single failed authentication indicator")

    if priv_kw:
        triggers.append("Privilege or IAM policy modification keyword detected")

    if probe_kw:
        triggers.append("Network probing, blocked traffic, or unusual command keyword detected")

    if err_kw and burst_60 >= 4.0:
        triggers.append(f"Elevated error density ({int(burst_60)} events in 60s)")
    elif err_kw:
        triggers.append("System or service error keyword present")

    if ip_freq >= 6.0 and (failed_auth or probe_kw):
        triggers.append(f"High-frequency repeated IP occurrence ({int(ip_freq)} events)")

    unusual_shell = any(tok in low for tok in ("base64", "encodedcommand", "/etc/shadow", "nc -e", "bash -i"))
    if unusual_shell:
        triggers.append("Unusual shell or sensitive path token pattern")

    if special_ratio > 0.28 and feat_row.get("msg_length", 0.0) > 120:
        triggers.append("High special-character density in long payload")

    return {
        "triggers": triggers,
        "failed_auth": failed_auth,
        "failed_burst": failed_burst,
        "priv_kw": priv_kw,
        "err_kw": err_kw,
        "probe_kw": probe_kw,
        "unusual_shell": unusual_shell,
        "burst_60": burst_60,
        "ip_freq": ip_freq,
        "special_ratio": special_ratio,
    }


def _score_demo_lstm(seq_window: np.ndarray, feat_row: Dict[str, float], signals: Dict[str, Any]) -> float:
    """Simulated LSTM: weights recent sequence momentum and authentication bursts."""
    # Sequence momentum from normalized sequence tensor (last 3 steps weighted higher)
    weights = np.linspace(0.4, 1.0, num=seq_window.shape[0], dtype=np.float32)
    weights /= weights.sum()
    seq_magnitude = float(np.mean(np.abs(seq_window) @ np.ones(seq_window.shape[1]) * 0.04))
    weighted_step = float(np.sum(np.mean(np.abs(seq_window), axis=1) * weights)) * 0.28

    score = 0.08 + min(0.22, weighted_step + seq_magnitude)
    if signals["failed_auth"]:
        score += 0.22 + min(0.32, max(0.0, signals["failed_burst"] - 1.0) * 0.11)
    if signals["priv_kw"]:
        score += 0.30
    if signals["probe_kw"]:
        score += 0.34
    if signals["unusual_shell"]:
        score += 0.38
    if signals["err_kw"]:
        score += 0.16 + (0.14 if signals["burst_60"] >= 4.0 else 0.0)
    if len(signals["triggers"]) >= 2:
        score += 0.12

    return float(np.clip(round(score, 4), 0.02, 0.99))


def _score_demo_bilstm(seq_window: np.ndarray, feat_row: Dict[str, float], signals: Dict[str, Any]) -> float:
    """Simulated BiLSTM: evaluates full window context + IP/burst correlation."""
    window_mean = float(np.mean(np.abs(seq_window))) * 0.24
    window_peak = float(np.max(np.abs(seq_window))) * 0.08

    score = 0.06 + min(0.24, window_mean + window_peak)
    if signals["failed_auth"]:
        score += 0.18 + min(0.36, max(0.0, signals["failed_burst"] - 1.0) * 0.12)
    if signals["priv_kw"]:
        score += 0.33
    if signals["probe_kw"]:
        score += 0.32
    if signals["unusual_shell"]:
        score += 0.38
    if signals["ip_freq"] >= 5.0 and (signals["failed_auth"] or signals["probe_kw"]):
        score += 0.14
    if signals["err_kw"] and signals["burst_60"] >= 3.0:
        score += 0.22
    elif signals["err_kw"]:
        score += 0.12

    return float(np.clip(round(score, 4), 0.02, 0.99))


def _score_demo_autoencoder(normalized_vec: np.ndarray, feat_row: Dict[str, float], signals: Dict[str, Any]) -> float:
    """Simulated LSTM Autoencoder: computes deterministic distance from a baseline normal log profile."""
    # Baseline normal-log normalized vector (short/medium info message, no security/error flags)
    baseline = np.zeros_like(normalized_vec, dtype=np.float32)
    if len(baseline) >= 2:
        baseline[0] = 0.28  # typical normalized msg_length
        baseline[1] = 0.25  # typical normalized token_count

    recon_mse = float(np.mean((normalized_vec - baseline) ** 2))
    score = 0.07 + min(0.45, recon_mse * 0.55)

    if signals["failed_auth"] and signals["failed_burst"] >= 2.0:
        score += 0.28
    elif signals["failed_auth"]:
        score += 0.14
    if signals["priv_kw"]:
        score += 0.28
    if signals["probe_kw"]:
        score += 0.26
    if signals["unusual_shell"]:
        score += 0.34
    if signals["err_kw"] and signals["burst_60"] >= 4.0:
        score += 0.20
    if feat_row.get("msg_length", 0.0) > 160 and signals["special_ratio"] > 0.25:
        score += 0.16

    return float(np.clip(round(score, 4), 0.02, 0.99))


def _derive_rule_severity(prediction: str, score: float, triggers: List[str]) -> str | None:
    """Return rule-derived priority only for anomalies triggered by demo rules."""
    if prediction != "Anomaly":
        return None
    if score >= 0.82 or len(triggers) >= 3:
        return "High (Rule-Based)"
    if score >= 0.65 or len(triggers) >= 2:
        return "Medium (Rule-Based)"
    return "Low (Rule-Based)"


def run_demo_model(processed_logs: ProcessedLogs, model_name: str) -> Dict[str, Any]:
    """Execute deterministic rule-based demo inference on preprocessed logs."""
    t0 = time.perf_counter()
    if model_name not in DEMO_THRESHOLDS:
        raise ValueError(f"Unknown demo model '{model_name}'. Expected one of {list(DEMO_THRESHOLDS.keys())}.")

    threshold = DEMO_THRESHOLDS[model_name]
    records_df = processed_logs.records_df
    features_df = processed_logs.features_df
    sequences = processed_logs.sequences
    norm_matrix = processed_logs.normalized_features

    predictions: List[Dict[str, Any]] = []
    for idx in range(len(records_df)):
        rec = records_df.iloc[idx]
        feat_row = features_df.iloc[idx].to_dict() if not features_df.empty else {}
        orig_log = str(rec["original_log"])
        signals = _compute_rule_signals(feat_row, orig_log)

        if model_name == "Demo LSTM":
            score = _score_demo_lstm(sequences[idx], feat_row, signals)
        elif model_name == "Demo BiLSTM":
            score = _score_demo_bilstm(sequences[idx], feat_row, signals)
        else:
            score = _score_demo_autoencoder(norm_matrix[idx], feat_row, signals)

        label = "Anomaly" if score >= threshold else "Normal"
        severity = _derive_rule_severity(label, score, signals["triggers"])

        predictions.append(
            {
                "record_id": str(rec["record_id"]),
                "original_log": orig_log,
                "timestamp": str(rec["timestamp"]),
                "timestamp_dt": rec["timestamp_dt"],
                "prediction": label,
                "anomaly_score": score,
                "model_name": model_name,
                "severity": severity,
                "source": str(rec["source"]),
                "host": str(rec.get("host", "")),
                "level": str(rec.get("level", "")),
                "is_simulated": True,
                "additional_outputs": {
                    "mode": "demo",
                    "threshold": threshold,
                    "rule_triggers": signals["triggers"],
                    "sequence_length": processed_logs.sequence_length,
                    "features": feat_row,
                    "metadata": rec.get("metadata", {}),
                },
            }
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "predictions": predictions,
        "inference_time_ms": elapsed_ms,
        "threshold": threshold,
        "is_simulated": True,
    }


def get_demo_benchmark_metrics() -> Dict[str, Any]:
    """Return clearly labeled placeholder demonstration metrics for Demo Mode."""
    return {
        "is_simulated": True,
        "note": (
            "Simulated Demonstration Values Only — These metrics are placeholder figures for UI "
            "validation and do not reflect real trained Deep Learning model performance."
        ),
        "models": [
            {
                "model_name": "Demo LSTM",
                "precision": 0.86,
                "recall": 0.83,
                "f1_score": 0.84,
                "accuracy": 0.91,
                "inference_time_ms_per_100": 14.2,
                "confusion_matrix": [[410, 24], [30, 146]],
            },
            {
                "model_name": "Demo BiLSTM",
                "precision": 0.89,
                "recall": 0.87,
                "f1_score": 0.88,
                "accuracy": 0.93,
                "inference_time_ms_per_100": 18.7,
                "confusion_matrix": [[418, 16], [23, 153]],
            },
            {
                "model_name": "Demo LSTM Autoencoder",
                "precision": 0.84,
                "recall": 0.90,
                "f1_score": 0.87,
                "accuracy": 0.90,
                "inference_time_ms_per_100": 16.5,
                "confusion_matrix": [[404, 30], [18, 158]],
            },
        ],
    }
