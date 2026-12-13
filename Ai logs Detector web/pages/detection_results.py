"""Detection Results Page — Searchable, Filterable, Exportable Anomaly Table."""

from __future__ import annotations

import html

import streamlit as st

from utils.helpers import dataframe_to_csv_bytes, render_kpi_card, render_page_header
from utils.session_manager import get_active_batch, navigate_to


def render() -> None:
    """Render the interactive Detection Results page."""
    render_page_header(
        "Detection Results",
        "Inspect individual predictions, filter anomalous records, and export results to CSV.",
    )

    batch = get_active_batch()
    if batch is None or batch.results_df.empty:
        st.info("No detection results available yet. Run an analysis in **Log Analysis** first.")
        if st.button("Go to Log Analysis", type="primary"):
            navigate_to("Log Analysis")
            st.rerun()
        return

    df = batch.results_df.copy()
    total = int(batch.stats.get("total_records", len(df)))
    normal = int(batch.stats.get("normal_records", 0))
    anomalies = int(batch.stats.get("anomalous_records", 0))
    rate = float(batch.stats.get("anomaly_rate_pct", 0.0))

    # Summary Metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Analyzed Records", f"{total:,}", f"Source: {batch.source_name}")
    with c2:
        render_kpi_card("Normal Records", f"{normal:,}", "Classified Normal", variant="normal")
    with c3:
        render_kpi_card("Anomalous Records", f"{anomalies:,}", f"Rate: {rate:.2f}%", variant="anomaly" if anomalies else "normal")
    with c4:
        mode_tag = "Demo Simulation" if batch.is_simulated else "Real ML Model"
        render_kpi_card("Selected Model", batch.model_name, f"{mode_tag} · {batch.inference_time_ms:.1f} ms")

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

    # Search, Filter & Sort Controls
    f1, f2, f3, f4 = st.columns([2.0, 1.1, 1.2, 1.2])
    with f1:
        search_query = st.text_input("Search logs", placeholder="Filter by keyword, IP, record ID, or host...")
    with f2:
        pred_filter = st.selectbox("Classification", ["All", "Anomaly", "Normal"], index=0)
    with f3:
        min_score = st.slider("Min Anomaly Score", min_value=0.0, max_value=1.0, value=0.0, step=0.05)
    with f4:
        sort_option = st.selectbox(
            "Sort Order",
            ["Record Order", "Score: High → Low", "Score: Low → High", "Timestamp: Newest", "Timestamp: Oldest"],
        )

    filtered = df.copy()
    if pred_filter != "All":
        filtered = filtered[filtered["prediction"] == pred_filter]

    if min_score > 0.0:
        filtered = filtered[filtered["anomaly_score"] >= min_score]

    if search_query.strip():
        q = search_query.strip().lower()
        mask = (
            filtered["original_log"].str.lower().str.contains(q, regex=False, na=False)
            | filtered["record_id"].str.lower().str.contains(q, regex=False, na=False)
            | filtered["host"].astype(str).str.lower().str.contains(q, regex=False, na=False)
        )
        filtered = filtered[mask]

    if sort_option == "Score: High → Low":
        filtered = filtered.sort_values(by="anomaly_score", ascending=False)
    elif sort_option == "Score: Low → High":
        filtered = filtered.sort_values(by="anomaly_score", ascending=True)
    elif sort_option == "Timestamp: Newest":
        filtered = filtered.sort_values(by="timestamp_dt", ascending=False, na_position="last")
    elif sort_option == "Timestamp: Oldest":
        filtered = filtered.sort_values(by="timestamp_dt", ascending=True, na_position="last")

    # Visual indicator column
    display_df = filtered[
        ["record_id", "timestamp", "prediction", "anomaly_score", "model_name", "severity", "original_log"]
    ].copy()
    display_df["status"] = display_df["prediction"].map(
        lambda p: "🔴 Anomaly" if p == "Anomaly" else "🟢 Normal"
    )
    display_df = display_df[
        ["record_id", "timestamp", "status", "anomaly_score", "model_name", "severity", "original_log"]
    ]
    display_df.columns = [
        "Record ID",
        "Timestamp",
        "Prediction",
        "Anomaly Score",
        "Model Name",
        "Severity",
        "Original Log Message",
    ]

    bar_l, bar_r = st.columns([2, 1])
    with bar_l:
        st.caption(f"Showing **{len(display_df)}** of **{total}** records.")
    with bar_r:
        export_cols = ["record_id", "timestamp", "prediction", "anomaly_score", "model_name", "severity", "source", "original_log"]
        csv_bytes = dataframe_to_csv_bytes(filtered[export_cols])
        st.download_button(
            label="⬇️ Export Filtered Results (CSV)",
            data=csv_bytes,
            file_name=f"anomaly_results_{batch.model_name.lower().replace(' ', '_')}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.dataframe(
        display_df,
        use_container_width=True,
        height=430,
        hide_index=True,
        column_config={
            "Anomaly Score": st.column_config.ProgressColumn(
                "Anomaly Score",
                min_value=0.0,
                max_value=1.0,
                format="%.3f",
            ),
            "Original Log Message": st.column_config.TextColumn("Original Log Message", width="large"),
        },
    )

    # Quick Jump to Anomaly Details
    if not filtered.empty:
        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        c_sel, c_go = st.columns([3, 1])
        record_ids = filtered["record_id"].tolist()
        with c_sel:
            chosen_id = st.selectbox("Select Record ID to Investigate", record_ids, key="dr_inspect_id")
        with c_go:
            st.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
            if st.button("🔬 Inspect in Anomaly Details", use_container_width=True, type="primary"):
                navigate_to("Anomaly Details", record_id=chosen_id)
                st.rerun()

    if st.session_state.get("is_initial_sample", False):
        st.caption(f"Note: Active table reflects the Initial Demo Sample ({html.escape(batch.model_name)}).")
