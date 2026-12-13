"""Centralized Streamlit session state manager."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

import streamlit as st

from config import AWS_DEFAULT_REGION, DEMO_MODELS, MODEL_MODE, REAL_MODELS
from models.predictor import PredictionBatch, get_available_models, run_detection_pipeline
from utils.helpers import generate_sample_demo_logs


def initialize_session_state() -> None:
    """Populate default session state keys on initial app load."""
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Overview"

    if "model_mode" not in st.session_state:
        st.session_state["model_mode"] = MODEL_MODE

    mode = st.session_state["model_mode"]
    available = get_available_models(mode)
    if "selected_model" not in st.session_state or st.session_state["selected_model"] not in available:
        st.session_state["selected_model"] = available[0]

    if "is_initial_sample" not in st.session_state:
        st.session_state["is_initial_sample"] = True

    if "latest_batch" not in st.session_state:
        if mode == "demo":
            sample_logs = generate_sample_demo_logs()
            st.session_state["latest_batch"] = run_detection_pipeline(
                raw_records=sample_logs,
                source_name="Initial Demo Sample",
                model_name=st.session_state["selected_model"],
                model_mode="demo",
            )
            st.session_state["is_initial_sample"] = True
        else:
            st.session_state["latest_batch"] = None
            st.session_state["is_initial_sample"] = False

    if "analysis_history" not in st.session_state:
        batch: Optional[PredictionBatch] = st.session_state.get("latest_batch")
        if batch is not None:
            st.session_state["analysis_history"] = [
                {
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "source": batch.source_name,
                    "model": batch.model_name,
                    "mode": batch.model_mode,
                    "total": batch.stats.get("total_records", 0),
                    "anomalies": batch.stats.get("anomalous_records", 0),
                    "rate_pct": batch.stats.get("anomaly_rate_pct", 0.0),
                }
            ]
        else:
            st.session_state["analysis_history"] = []

    if "selected_record_id" not in st.session_state:
        st.session_state["selected_record_id"] = None

    # Manual upload state
    if "manual_parsed_records" not in st.session_state:
        st.session_state["manual_parsed_records"] = []
    if "manual_parse_meta" not in st.session_state:
        st.session_state["manual_parse_meta"] = {}

    # AWS CloudWatch state
    if "aws_region" not in st.session_state:
        st.session_state["aws_region"] = AWS_DEFAULT_REGION
    if "aws_status" not in st.session_state:
        st.session_state["aws_status"] = None
    if "aws_log_groups" not in st.session_state:
        st.session_state["aws_log_groups"] = []
    if "aws_fetched_records" not in st.session_state:
        st.session_state["aws_fetched_records"] = []
    if "aws_fetch_meta" not in st.session_state:
        st.session_state["aws_fetch_meta"] = {}


def navigate_to(page_name: str, record_id: Optional[str] = None) -> None:
    """Switch active page and optionally select a record for Anomaly Details."""
    st.session_state["current_page"] = page_name
    if record_id is not None:
        st.session_state["selected_record_id"] = record_id


def get_active_batch() -> Optional[PredictionBatch]:
    """Return the most recent PredictionBatch in session state."""
    return st.session_state.get("latest_batch")


def record_analysis_result(batch: PredictionBatch) -> None:
    """Persist a newly completed analysis batch and append to run history."""
    st.session_state["latest_batch"] = batch
    st.session_state["is_initial_sample"] = False

    # Select first anomaly automatically for Anomaly Details convenience
    anomalies = [p["record_id"] for p in batch.predictions if p["prediction"] == "Anomaly"]
    st.session_state["selected_record_id"] = anomalies[0] if anomalies else (
        batch.predictions[0]["record_id"] if batch.predictions else None
    )

    history = st.session_state.get("analysis_history", [])
    history.insert(
        0,
        {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "source": batch.source_name,
            "model": batch.model_name,
            "mode": batch.model_mode,
            "total": batch.stats.get("total_records", 0),
            "anomalies": batch.stats.get("anomalous_records", 0),
            "rate_pct": batch.stats.get("anomaly_rate_pct", 0.0),
        },
    )
    st.session_state["analysis_history"] = history[:25]


def switch_model_mode(new_mode: str) -> None:
    """Switch between 'demo' and 'real' model mode and reset incompatible model selection."""
    mode = new_mode.strip().lower()
    if mode not in {"demo", "real"}:
        return
    st.session_state["model_mode"] = mode
    allowed = REAL_MODELS if mode == "real" else DEMO_MODELS
    if st.session_state.get("selected_model") not in allowed:
        st.session_state["selected_model"] = allowed[0]
