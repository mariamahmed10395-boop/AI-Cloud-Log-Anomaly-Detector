"""AI Cloud Log Anomaly Detector — Main Streamlit Application Entrypoint."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="AI Cloud Log Anomaly Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from config import APP_SUBTITLE, APP_TITLE, APP_VERSION, BASE_DIR, MODEL_MODE, NAV_PAGES
from pages import (
    anomaly_details,
    detection_results,
    log_analysis,
    model_performance,
    overview,
    settings,
)
from utils.helpers import load_css, render_mode_banner
from utils.session_manager import get_active_batch, initialize_session_state, navigate_to

PAGE_RENDERERS = {
    "Overview": overview.render,
    "Log Analysis": log_analysis.render,
    "Detection Results": detection_results.render,
    "Anomaly Details": anomaly_details.render,
    "Model Performance": model_performance.render,
    "Settings": settings.render,
}


def _render_sidebar() -> None:
    """Render SOC branding, page navigation, and live operational status in the sidebar."""
    with st.sidebar:
        st.markdown(
            f"""
            <div class="soc-brand">
                <div class="soc-brand-title">🛡️ {APP_TITLE}</div>
                <div class="soc-brand-sub">SOC Telemetry Analytics · v{APP_VERSION}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption("NAVIGATION")
        current_page = st.session_state.get("current_page", "Overview")
        for item in NAV_PAGES:
            page_id = item["id"]
            is_active = current_page == page_id
            btn_type = "primary" if is_active else "secondary"
            if st.button(
                f"{item['icon']}  {item['label']}",
                key=f"nav_{page_id}",
                type=btn_type,
                use_container_width=True,
            ):
                navigate_to(page_id)
                st.rerun()

        st.divider()
        st.caption("PLATFORM STATUS")

        mode = st.session_state.get("model_mode", MODEL_MODE)
        selected_model = st.session_state.get("selected_model", "Demo LSTM")
        aws_status = st.session_state.get("aws_status")
        batch = get_active_batch()

        mode_badge = (
            '<span class="status-pill pill-warning">DEMO MODE</span>'
            if mode == "demo"
            else '<span class="status-pill pill-normal">REAL MODE</span>'
        )
        aws_badge = (
            '<span class="status-pill pill-normal">AWS CONNECTED</span>'
            if (aws_status is not None and aws_status.connected)
            else '<span class="status-pill pill-muted">AWS DISCONNECTED</span>'
        )

        source_label = batch.source_name if batch is not None else "None"
        st.markdown(
            f"""
            <div style="font-size:0.82rem; line-height:1.8; color:#CBD5E1;">
                <div>Mode: {mode_badge}</div>
                <div>Model: <code style="color:#38BDF8;">{selected_model}</code></div>
                <div>CloudWatch: {aws_badge}</div>
                <div>Source: <span style="color:#E2E8F0;">{source_label}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"<div style='margin-top:1.25rem; font-size:0.72rem; color:#64748B;'>{APP_SUBTITLE}</div>",
            unsafe_allow_html=True,
        )


def main() -> None:
    """Application entrypoint."""
    load_css(BASE_DIR / "assets" / "style.css")
    initialize_session_state()
    _render_sidebar()

    mode = st.session_state.get("model_mode", MODEL_MODE)
    is_sample = st.session_state.get("is_initial_sample", False)
    render_mode_banner(mode, is_initial_sample=is_sample)

    current_page = st.session_state.get("current_page", "Overview")
    renderer = PAGE_RENDERERS.get(current_page, overview.render)
    renderer()


if __name__ == "__main__":
    main()
