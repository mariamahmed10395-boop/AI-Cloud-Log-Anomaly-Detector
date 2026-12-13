"""Anomaly Details Page — Deep Investigation View for Flagged Log Events."""

from __future__ import annotations

import html
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from utils.helpers import render_kpi_card, render_page_header
from utils.session_manager import get_active_batch, navigate_to


def _find_related_events(
    predictions: List[Dict[str, Any]],
    target_idx: int,
    window: int = 4,
) -> pd.DataFrame:
    """Return neighboring events in sequence and any matching host events for context."""
    target = predictions[target_idx]
    target_host = target.get("host", "")

    related_indices = set(range(max(0, target_idx - window), min(len(predictions), target_idx + window + 1)))
    if target_host:
        for i, p in enumerate(predictions):
            if p.get("host") == target_host and abs(i - target_idx) <= 15:
                related_indices.add(i)

    related_indices.discard(target_idx)
    rows = []
    for i in sorted(related_indices):
        item = predictions[i]
        rows.append(
            {
                "Record ID": item["record_id"],
                "Timestamp": item["timestamp"],
                "Prediction": "🔴 Anomaly" if item["prediction"] == "Anomaly" else "🟢 Normal",
                "Score": round(float(item["anomaly_score"]), 3),
                "Host/Stream": item.get("host") or "-",
                "Log Message": str(item["original_log"])[:150],
            }
        )
    return pd.DataFrame(rows)


def render() -> None:
    """Render the Anomaly Details investigation page."""
    render_page_header(
        "Anomaly Investigation Details",
        "Inspect extracted features, surrounding log context, and model outputs for a specific event.",
    )

    batch = get_active_batch()
    if batch is None or not batch.predictions:
        st.info("No analyzed records are loaded. Run an analysis in **Log Analysis** first.")
        if st.button("Go to Log Analysis", type="primary"):
            navigate_to("Log Analysis")
            st.rerun()
        return

    predictions = batch.predictions
    anom_records = [p for p in predictions if p["prediction"] == "Anomaly"]

    c_filter, c_select = st.columns([1.1, 2.4])
    with c_filter:
        scope = st.radio(
            "Record Scope",
            ["Anomalies Only", "All Analyzed Records"],
            horizontal=True,
            index=0 if anom_records else 1,
        )

    candidates = anom_records if (scope == "Anomalies Only" and anom_records) else predictions
    if scope == "Anomalies Only" and not anom_records:
        st.success("No anomalies were detected in the active batch. Showing all records instead.")

    option_labels = {
        p["record_id"]: f"{p['record_id']} | {p['prediction']} (Score: {p['anomaly_score']:.3f}) | {p['timestamp']}"
        for p in candidates
    }
    candidate_ids = list(option_labels.keys())

    default_id = st.session_state.get("selected_record_id")
    default_idx = candidate_ids.index(default_id) if default_id in candidate_ids else 0

    with c_select:
        selected_id = st.selectbox(
            "Select Event Record",
            candidate_ids,
            index=default_idx,
            format_func=lambda rid: option_labels[rid],
        )
        st.session_state["selected_record_id"] = selected_id

    target_idx = next(i for i, p in enumerate(predictions) if p["record_id"] == selected_id)
    record = predictions[target_idx]
    extra = record.get("additional_outputs", {})

    # Analytical integrity banner: anomaly != confirmed attack
    st.warning(
        "**Investigation Notice:** An anomaly classification indicates statistically unusual or rule-flagged "
        "behavior relative to baseline expectations. It is **not** an automated confirmation of a malicious "
        "cyberattack. Correlate surrounding events, host state, and authorized maintenance before taking action."
    )

    # Top KPI summary
    k1, k2, k3, k4 = st.columns(4)
    is_anom = record["prediction"] == "Anomaly"
    with k1:
        render_kpi_card(
            "Prediction",
            record["prediction"],
            f"Record: {record['record_id']}",
            variant="anomaly" if is_anom else "normal",
        )
    with k2:
        render_kpi_card(
            "Anomaly Score",
            f"{record['anomaly_score']:.4f}",
            f"Threshold: {extra.get('threshold', batch.threshold):.2f}",
            variant="warning" if is_anom else "default",
        )
    with k3:
        render_kpi_card(
            "Selected Model",
            record["model_name"],
            "Simulated Demo Rule" if record.get("is_simulated") else "Trained DL Model",
        )
    with k4:
        render_kpi_card(
            "Timestamp",
            record["timestamp"],
            f"Source: {record.get('source', 'Unknown')}",
        )

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

    # Raw Log Box
    st.subheader("Original Log Message")
    st.markdown(
        f'<div class="log-raw-box">{html.escape(record["original_log"])}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

    # Feature Breakdown & Additional Detection Info
    col_feat, col_meta = st.columns([1.35, 1.0])

    with col_feat:
        st.subheader("Extracted Features")
        features = extra.get("features", {})
        if features:
            feat_df = pd.DataFrame(
                [{"Feature": k, "Value": v} for k, v in features.items()]
            )
            st.dataframe(feat_df, use_container_width=True, height=340, hide_index=True)
        else:
            st.info("No numerical feature breakdown attached to this record.")

    with col_meta:
        st.subheader("Additional Detection Information")
        triggers = extra.get("rule_triggers", [])
        if record.get("is_simulated"):
            st.markdown("**Triggered Simulation Indicators (Demo Mode):**")
            if triggers:
                for trig in triggers:
                    st.markdown(f"- {trig}")
            else:
                st.caption("No heuristic anomaly indicator triggered above baseline.")
        else:
            st.markdown(f"**Model Output Type:** `{extra.get('output_type', 'model_score')}`")
            if "reconstruction_mse" in extra:
                st.markdown(f"**Reconstruction MSE:** `{extra['reconstruction_mse']:.6f}`")

        st.markdown("**Event Context Metadata:**")
        meta_rows = {
            "Record ID": record["record_id"],
            "Source": record.get("source", "Unknown"),
            "Host / Stream": record.get("host") or "N/A",
            "Log Level": record.get("level") or "N/A",
            "Severity (Model/Rule)": record.get("severity") or "Not provided",
            "Sequence Window": extra.get("sequence_length", "N/A"),
            "Inference Mode": "Demo Simulation" if record.get("is_simulated") else "Real Deep Learning",
        }
        raw_meta = extra.get("metadata", {})
        if isinstance(raw_meta, dict):
            for mk, mv in list(raw_meta.items())[:8]:
                meta_rows[f"meta.{mk}"] = str(mv)

        meta_df = pd.DataFrame([{"Attribute": k, "Value": str(v)} for k, v in meta_rows.items()])
        st.dataframe(meta_df, use_container_width=True, height=250, hide_index=True)

    # Related Events
    st.subheader("Related & Surrounding Events")
    related_df = _find_related_events(predictions, target_idx)
    if related_df.empty:
        st.info("No surrounding events found in this batch.")
    else:
        st.dataframe(related_df, use_container_width=True, hide_index=True)
