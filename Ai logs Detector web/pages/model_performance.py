"""Model Performance Page — Compare LSTM, BiLSTM, and LSTM Autoencoder."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import MODEL_MODE
from models.demo_models import get_demo_benchmark_metrics
from models.real_models import load_real_evaluation_metrics
from utils.helpers import render_page_header
from utils.visualization import (
    chart_confusion_matrix,
    chart_inference_time,
    chart_model_comparison_bars,
)


def render() -> None:
    """Render the Model Performance comparison page."""
    render_page_header(
        "Model Performance Comparison",
        "Evaluate Precision, Recall, F1-Score, Accuracy, Confusion Matrix, and Inference Latency.",
    )

    mode = st.session_state.get("model_mode", MODEL_MODE)

    if mode == "demo":
        payload = get_demo_benchmark_metrics()
        st.warning(f"⚠️ **Simulated Placeholder Metrics (Demo Mode):** {payload['note']}")
    else:
        payload = load_real_evaluation_metrics()
        if payload is None:
            st.error(
                "Real Mode is active, but no real evaluation results were found in `model_artifacts/`."
            )
            st.info(
                "Add the model-specific `*_results.json` files or export combined test-set metrics to "
                "`model_artifacts/evaluation_metrics.json` following the schema in `MODEL_INTEGRATION.md`. "
                "The dashboard intentionally refuses to fabricate real-world evaluation numbers."
            )
            return

    metrics_list = payload.get("models", [])
    is_sim = bool(payload.get("is_simulated", mode == "demo"))

    if not metrics_list:
        st.info("No model evaluation records found.")
        return

    # Summary Table
    table_rows = []
    for m in metrics_list:
        table_rows.append(
            {
                "Model": m["model_name"],
                "Precision": f"{m['precision']:.3f}" if m.get("precision") is not None else "N/A",
                "Recall": f"{m['recall']:.3f}" if m.get("recall") is not None else "N/A",
                "F1-Score": f"{m['f1_score']:.3f}" if m.get("f1_score") is not None else "N/A",
                "Accuracy": f"{m['accuracy']:.3f}" if m.get("accuracy") is not None else "N/A",
                "ROC-AUC": f"{m['roc_auc']:.3f}" if m.get("roc_auc") is not None else "N/A",
                "Inference (ms / 100 events)": (
                    f"{m['inference_time_ms_per_100']:.1f}"
                    if m.get("inference_time_ms_per_100") is not None
                    else "N/A"
                ),
                "Data Origin": "Simulated Placeholder" if is_sim else "Real Test Evaluation",
            }
        )
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    # Metric Comparison & Latency Charts
    c_left, c_right = st.columns([1.35, 1.0])
    with c_left:
        st.plotly_chart(chart_model_comparison_bars(metrics_list, is_simulated=is_sim), use_container_width=True)
    with c_right:
        st.plotly_chart(chart_inference_time(metrics_list, is_simulated=is_sim), use_container_width=True)

    # Confusion Matrices
    cm_models = [m for m in metrics_list if m.get("confusion_matrix")]
    if cm_models:
        st.subheader("Confusion Matrices")
        cols = st.columns(len(cm_models))
        for col, m in zip(cols, cm_models):
            with col:
                st.plotly_chart(
                    chart_confusion_matrix(m["confusion_matrix"], m["model_name"], is_simulated=is_sim),
                    use_container_width=True,
                )

    # Live Session Comparison (Observed Runtime Across User Runs)
    history = st.session_state.get("analysis_history", [])
    if history:
        st.subheader("Session Analysis Run History")
        st.caption("Observed anomaly counts and detection rates from analyses executed in this session:")
        st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
