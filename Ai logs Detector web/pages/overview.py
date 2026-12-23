"""Overview Dashboard Page — Executive SOC Telemetry Summary."""

from __future__ import annotations

import html

import streamlit as st

from config import MODEL_MODE
from utils.helpers import render_kpi_card, render_page_header
from utils.session_manager import get_active_batch, navigate_to
from utils.visualization import (
    chart_anomaly_score_distribution,
    chart_detection_trends,
    chart_logs_over_time,
    chart_normal_vs_anomaly_donut,
)


def render() -> None:
    """Render the SOC Overview dashboard."""
    render_page_header(
        "Security Operations Overview",
        "Real-time telemetry summary, anomaly distribution, and cloud/log source health.",
    )

    batch = get_active_batch()
    mode = st.session_state.get("model_mode", MODEL_MODE)
    aws_status = st.session_state.get("aws_status")
    is_sample = st.session_state.get("is_initial_sample", False)

    if batch is None or batch.results_df.empty:
        st.info(
            "No log analysis results are currently loaded in this session. "
            "Navigate to **Log Analysis** to upload a log file or fetch logs from AWS CloudWatch."
        )
        if st.button("Go to Log Analysis", type="primary"):
            navigate_to("Log Analysis")
            st.rerun()
        return

    df = batch.results_df
    total = int(batch.stats.get("total_records", len(df)))
    normal = int(batch.stats.get("normal_records", 0))
    anomalies = int(batch.stats.get("anomalous_records", 0))
    rate = float(batch.stats.get("anomaly_rate_pct", 0.0))

    # --- Statistics Cards ---
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Logs Analyzed",
            f"{total:,}",
            f"Source: {batch.source_name}",
            variant="default",
        )
    with c2:
        render_kpi_card(
            "Normal Events",
            f"{normal:,}",
            f"{(100.0 - rate):.1f}% of analyzed records",
            variant="normal",
        )
    with c3:
        render_kpi_card(
            "Detected Anomalies",
            f"{anomalies:,}",
            f"Model: {batch.model_name}",
            variant="anomaly" if anomalies > 0 else "normal",
        )
    with c4:
        render_kpi_card(
            "Anomaly Detection Rate",
            f"{rate:.2f}%",
            f"Threshold: {batch.threshold:.2f} | {batch.inference_time_ms:.1f} ms",
            variant="warning" if rate >= 15.0 else "default",
        )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

    # --- Charts Row 1 ---
    col_l, col_r = st.columns([1.45, 1.0])
    with col_l:
        st.plotly_chart(chart_logs_over_time(df), use_container_width=True)
    with col_r:
        st.plotly_chart(chart_normal_vs_anomaly_donut(normal, anomalies), use_container_width=True)

    # --- Charts Row 2 ---
    col_l2, col_r2 = st.columns(2)
    with col_l2:
        st.plotly_chart(
            chart_anomaly_score_distribution(df, threshold=batch.threshold),
            use_container_width=True,
        )
    with col_r2:
        st.plotly_chart(
            chart_detection_trends(df, threshold=batch.threshold),
            use_container_width=True,
        )

    # --- Additional Sections: Recent Security Alerts & System Status ---
    left_sec, right_sec = st.columns([1.4, 1.0])

    with left_sec:
        st.subheader("Recent Security Alerts & Latest Anomalous Events")
        anom_df = df[df["prediction"] == "Anomaly"].sort_values(by="anomaly_score", ascending=False)
        if anom_df.empty:
            st.success("No anomalous events were flagged in the active analysis batch.")
        else:
            top_alerts = anom_df.head(5)
            for _, row in top_alerts.iterrows():
                rec_id = str(row["record_id"])
                score = float(row["anomaly_score"])
                ts = str(row["timestamp"])
                sev = str(row["severity"])
                msg_preview = html.escape(str(row["original_log"])[:180])
                sev_html = f" · <span>{html.escape(sev)}</span>" if sev != "N/A" else ""

                st.markdown(
                    f"""
                    <div class="alert-row">
                        <div class="alert-row-meta">
                            <span><strong style="color:#F87171;">{rec_id}</strong> · {html.escape(ts)}{sev_html}</span>
                            <span>Score: <strong style="color:#FBBF24;">{score:.3f}</strong></span>
                        </div>
                        <div class="alert-row-msg">{msg_preview}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            c_btn1, c_btn2 = st.columns(2)
            with c_btn1:
                if st.button("Inspect Top Anomaly", key="ov_inspect_top", use_container_width=True):
                    navigate_to("Anomaly Details", record_id=str(top_alerts.iloc[0]["record_id"]))
                    st.rerun()
            with c_btn2:
                if st.button("Open Full Detection Results", key="ov_all_results", use_container_width=True):
                    navigate_to("Detection Results")
                    st.rerun()

    with right_sec:
        st.subheader("System & Data Source Status")

        aws_state_text = (
            f"Connected ({aws_status.region} · {aws_status.account_masked})"
            if (aws_status is not None and aws_status.connected)
            else "Not Connected (use Log Analysis → AWS CloudWatch)"
        )
        mode_text = "Demo Mode (Simulated Rules)" if mode == "demo" else "Real Mode (Trained DL Models)"
        dataset_type = "Initial Demo Sample" if is_sample else batch.source_name

        st.markdown(
            f"""
            <div class="soc-card">
                <div class="soc-card-title">🛰️ Operational Telemetry</div>
                <div style="font-size:0.88rem; line-height:1.85; color:#CBD5E1;">
                    <div><strong>Current Model Mode:</strong> {html.escape(mode_text)}</div>
                    <div><strong>Active Model:</strong> <code>{html.escape(batch.model_name)}</code></div>
                    <div><strong>Data Source Status:</strong> {html.escape(dataset_type)}</div>
                    <div><strong>AWS Connection Status:</strong> {html.escape(aws_state_text)}</div>
                    <div><strong>Sequence Window:</strong> {batch.stats.get('preprocessing', {}).get('sequence_length', 'N/A')} events</div>
                    <div><strong>Valid Timestamps:</strong> {batch.stats.get('preprocessing', {}).get('valid_timestamps', 0)} / {total}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        history = st.session_state.get("analysis_history", [])
        if history:
            st.caption("Recent Analysis Runs")
            st.dataframe(history[:5], use_container_width=True, hide_index=True)
