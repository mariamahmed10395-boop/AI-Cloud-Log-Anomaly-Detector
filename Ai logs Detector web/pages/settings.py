"""Settings Page — Model Mode Configuration, Artifact Readiness & AWS Diagnostics."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from aws.cloudwatch import detect_credential_sources
from config import AWS_REGIONS, MODEL_ARTIFACTS_DIR, MODEL_MODE, REAL_MODELS
from models.predictor import get_available_models, run_detection_pipeline
from models.real_models import check_real_model_artifacts
from utils.helpers import generate_sample_demo_logs, render_page_header
from utils.session_manager import switch_model_mode


def render() -> None:
    """Render the Settings & System Configuration page."""
    render_page_header(
        "Platform Settings & Integration Status",
        "Configure inference mode (Demo vs Real), inspect model artifacts, and verify AWS setup.",
    )

    col_mode, col_aws = st.columns(2)

    # --- Model Mode & Artifact Status ---
    with col_mode:
        st.subheader("1. Model Execution Mode")
        current_mode = st.session_state.get("model_mode", MODEL_MODE)
        selected_mode = st.radio(
            "Active Mode",
            ["demo", "real"],
            index=0 if current_mode == "demo" else 1,
            format_func=lambda m: (
                "Demo Mode (Temporary Deterministic Simulation)"
                if m == "demo"
                else "Real Mode (Trained LSTM / BiLSTM / Autoencoder)"
            ),
        )

        if selected_mode != current_mode:
            switch_model_mode(selected_mode)
            st.success(f"Switched active mode to **{selected_mode.upper()}**.")
            st.rerun()

        available = get_available_models(selected_mode)
        cur_model = st.session_state.get("selected_model", available[0])
        if cur_model not in available:
            cur_model = available[0]
        new_default_model = st.selectbox(
            "Active Default Model",
            available,
            index=available.index(cur_model),
        )
        st.session_state["selected_model"] = new_default_model

        st.markdown("**Real Model Artifacts Readiness (`model_artifacts/`):**")
        st.caption(f"Directory: `{MODEL_ARTIFACTS_DIR}`")
        artifact_rows = []
        for rm in REAL_MODELS:
            info = check_real_model_artifacts(rm)
            artifact_rows.append(
                {
                    "Model": rm,
                    "Model Weights": "✅" if info["model_exists"] else "❌ Missing",
                    "Config JSON": "✅" if info["config_exists"] else "❌ Missing",
                    "Scaler": "✅" if info["scaler_exists"] else "Optional / Missing",
                    "Ready": "✅ Ready" if info["ready"] else "❌ Not Ready",
                }
            )
        st.dataframe(pd.DataFrame(artifact_rows), use_container_width=True, hide_index=True)

        if selected_mode == "real" and not all(check_real_model_artifacts(rm)["ready"] for rm in REAL_MODELS):
            st.warning(
                "One or more real model artifacts are missing. Running inference on a non-ready model in Real Mode "
                "will raise an explicit error rather than silently falling back to Demo Mode. "
                "See `MODEL_INTEGRATION.md` for integration steps."
            )

    # --- AWS Configuration Diagnostics ---
    with col_aws:
        st.subheader("2. AWS CloudWatch Configuration")
        default_reg_idx = (
            AWS_REGIONS.index(st.session_state["aws_region"])
            if st.session_state.get("aws_region") in AWS_REGIONS
            else 0
        )
        new_region = st.selectbox("Default AWS Region", AWS_REGIONS, index=default_reg_idx)
        st.session_state["aws_region"] = new_region

        cred_diag = detect_credential_sources()
        st.markdown(
            f"""
            <div class="soc-card">
                <div class="soc-card-title">🔐 Credential Chain Diagnostics</div>
                <div style="font-size:0.86rem; line-height:1.8; color:#CBD5E1;">
                    <div><strong>Environment Variables:</strong> {"Detected" if cred_diag["has_env"] else "Not set"}</div>
                    <div><strong>Streamlit Secrets:</strong> {"Detected" if cred_diag["has_streamlit_secrets"] else "Not configured"}</div>
                    <div><strong>AWS Profile / Credentials File:</strong> {"Detected" if cred_diag["has_profile"] else "Not found"}</div>
                    <div><strong>IAM Role Metadata Hints:</strong> {"Detected" if cred_diag["has_iam_metadata_hints"] else "Not detected locally"}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        iam_policy = {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Sid": "CloudLogAIDetectorReadOnly",
                    "Effect": "Allow",
                    "Action": [
                        "logs:DescribeLogGroups",
                        "logs:FilterLogEvents",
                        "sts:GetCallerIdentity",
                    ],
                    "Resource": "*",
                }
            ],
        }
        with st.expander("Recommended Read-Only IAM Policy (JSON)"):
            st.code(json.dumps(iam_policy, indent=2), language="json")

    st.divider()
    st.subheader("3. Session Management")
    c_rst1, c_rst2 = st.columns(2)
    with c_rst1:
        if st.button("🔄 Reset to Initial Demo Sample", use_container_width=True):
            switch_model_mode("demo")
            sample = generate_sample_demo_logs()
            st.session_state["latest_batch"] = run_detection_pipeline(
                raw_records=sample,
                source_name="Initial Demo Sample",
                model_name=st.session_state["selected_model"],
                model_mode="demo",
            )
            st.session_state["is_initial_sample"] = True
            st.session_state["manual_parsed_records"] = []
            st.session_state["manual_parse_meta"] = {}
            st.session_state["aws_fetched_records"] = []
            st.success("Session reset to Initial Demo Sample.")
            st.rerun()
    with c_rst2:
        if st.button("🗑️ Clear Active Analysis & History", use_container_width=True):
            st.session_state["latest_batch"] = None
            st.session_state["analysis_history"] = []
            st.session_state["selected_record_id"] = None
            st.session_state["is_initial_sample"] = False
            st.info("Cleared active analysis results and session history.")
            st.rerun()
