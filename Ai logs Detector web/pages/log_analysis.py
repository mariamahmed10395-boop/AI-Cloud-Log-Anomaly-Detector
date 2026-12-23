"""Log Analysis Page — Manual File Upload & Real AWS CloudWatch Logs Integration."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from aws.cloudwatch import (
    check_aws_connectivity,
    detect_credential_sources,
    fetch_log_events,
    list_log_groups,
)
from config import AWS_REGIONS, MAX_UPLOAD_SIZE_MB, MODEL_MODE, SUPPORTED_UPLOAD_EXTENSIONS
from models.predictor import get_available_models, run_detection_pipeline
from models.real_models import RealModelIntegrationError, check_real_model_artifacts
from preprocessing.processor import parse_uploaded_file
from utils.helpers import format_bytes, generate_sample_demo_logs, render_page_header
from utils.session_manager import navigate_to, record_analysis_result

logger = logging.getLogger(__name__)


@st.cache_data(ttl=120, show_spinner=False)
def _cached_list_log_groups(region_name: str, prefix: str) -> tuple[bool, List[Dict[str, Any]], str]:
    """Cache CloudWatch Log Group listings for 120s to avoid redundant AWS API calls."""
    ok, groups, msg = list_log_groups(region_name=region_name, prefix=prefix or None)
    serialized = [
        {
            "name": g.name,
            "stored_bytes": g.stored_bytes,
            "retention_days": g.retention_days,
            "creation_time": g.creation_time.strftime("%Y-%m-%d %H:%M UTC") if g.creation_time else "N/A",
        }
        for g in groups
    ]
    return ok, serialized, msg


def _execute_and_store_analysis(raw_records: List[Dict[str, Any]], source_name: str, selected_model: str) -> None:
    """Run the shared preprocessing + prediction pipeline and store results in session state."""
    mode = st.session_state.get("model_mode", MODEL_MODE)
    try:
        with st.spinner(f"Running shared preprocessing pipeline & {selected_model}..."):
            batch = run_detection_pipeline(
                raw_records=raw_records,
                source_name=source_name,
                model_name=selected_model,
                model_mode=mode,
            )
        record_analysis_result(batch)
        st.success(
            f"Analysis complete using **{batch.model_name}** ({'Simulated Demo' if batch.is_simulated else 'Real Model'}). "
            f"Analyzed **{batch.stats['total_records']}** records — "
            f"Flagged **{batch.stats['anomalous_records']}** anomalies ({batch.stats['anomaly_rate_pct']:.2f}%)."
        )
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("View Detection Results →", key=f"goto_res_{source_name}", type="primary", use_container_width=True):
                navigate_to("Detection Results")
                st.rerun()
        with col_b:
            if st.button("View Overview Dashboard", key=f"goto_ov_{source_name}", use_container_width=True):
                navigate_to("Overview")
                st.rerun()
    except RealModelIntegrationError as exc:
        logger.exception("Real model analysis failed for %s", selected_model)
        st.error(f"Real Model Error: {exc}")
    except Exception as exc:
        logger.exception("Analysis failed for %s", selected_model)
        st.error(f"Analysis failed: {exc}")


def _render_manual_upload_tab(selected_model: str) -> None:
    """Option A: Manual Log Upload (CSV, JSON, TXT)."""
    st.subheader("Option A: Manual Log File Upload")
    st.markdown(
        "Upload Linux syslog or AWS CloudWatch exported logs in **CSV**, **JSON**, or **TXT** format. "
        "Files are validated before passing into the shared preprocessing pipeline."
    )

    col_up, col_sample = st.columns([3, 1])
    with col_up:
        uploaded = st.file_uploader(
            "Select a log file",
            type=SUPPORTED_UPLOAD_EXTENSIONS,
            help=f"Supported: {', '.join(ext.upper() for ext in SUPPORTED_UPLOAD_EXTENSIONS)} (max {MAX_UPLOAD_SIZE_MB} MB)",
        )
    with col_sample:
        st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        if st.button("Load Sample Logs", key="btn_load_sample_manual", use_container_width=True):
            sample_records = generate_sample_demo_logs()
            st.session_state["manual_parsed_records"] = sample_records
            st.session_state["manual_parse_meta"] = {
                "filename": "sample_linux_cloudwatch.json",
                "format": "Sample Bundle",
                "count": len(sample_records),
                "warnings": [],
            }
            st.rerun()

    if uploaded is not None:
        size_mb = len(uploaded.getvalue()) / (1024 * 1024)
        if size_mb > MAX_UPLOAD_SIZE_MB:
            st.error(f"File '{uploaded.name}' exceeds the {MAX_UPLOAD_SIZE_MB} MB limit ({size_mb:.2f} MB).")
            return

        file_sig = f"{uploaded.name}:{uploaded.size}"
        if st.session_state.get("manual_parse_meta", {}).get("file_sig") != file_sig:
            result = parse_uploaded_file(uploaded.name, uploaded.getvalue())
            if not result.success:
                st.session_state["manual_parsed_records"] = []
                st.session_state["manual_parse_meta"] = {"file_sig": file_sig, "errors": result.errors}
            else:
                st.session_state["manual_parsed_records"] = result.records
                st.session_state["manual_parse_meta"] = {
                    "file_sig": file_sig,
                    "filename": uploaded.name,
                    "format": result.format_detected,
                    "count": len(result.records),
                    "warnings": result.warnings,
                    "errors": [],
                }

    meta = st.session_state.get("manual_parse_meta", {})
    if meta.get("errors"):
        for err in meta["errors"]:
            st.error(f"Parsing Error: {err}")
        return

    parsed_records = st.session_state.get("manual_parsed_records", [])
    if parsed_records:
        for warn in meta.get("warnings", []):
            st.warning(warn)

        st.info(
            f"Parsed **{len(parsed_records)}** log record(s) from `{meta.get('filename', 'file')}` "
            f"(Format: **{meta.get('format', 'Unknown')}**)."
        )
        preview_df = pd.DataFrame(
            [
                {
                    "Timestamp": r.get("timestamp") or "N/A",
                    "Level": r.get("level") or "-",
                    "Host/Stream": r.get("host") or "-",
                    "Message": str(r.get("message", ""))[:180],
                }
                for r in parsed_records[:100]
            ]
        )
        with st.expander("Preview Uploaded Logs (up to first 100 records)", expanded=True):
            st.dataframe(preview_df, use_container_width=True, height=260, hide_index=True)

        if st.button("🚀 Analyze Logs", key="btn_analyze_manual", type="primary"):
            _execute_and_store_analysis(
                raw_records=parsed_records,
                source_name=f"Manual Upload ({meta.get('filename', 'file')})",
                selected_model=selected_model,
            )


def _render_aws_cloudwatch_tab(selected_model: str) -> None:
    """Option B: Real AWS CloudWatch Logs Integration via Boto3."""
    st.subheader("Option B: AWS CloudWatch Logs Integration")
    st.markdown(
        "Connect to AWS CloudWatch Logs using Boto3 (IAM role, environment variables, AWS profile, "
        "or Streamlit secrets). Read-only permissions (`logs:DescribeLogGroups`, `logs:FilterLogEvents`) are recommended."
    )

    cred_info = detect_credential_sources()
    st.caption(f"Detected local AWS credential chain hints: **{cred_info['summary']}**")

    # Step 1 & 2: Region Selection + Connect
    c_reg, c_btn, c_refresh = st.columns([2, 1.2, 1.2])
    with c_reg:
        default_idx = AWS_REGIONS.index(st.session_state["aws_region"]) if st.session_state["aws_region"] in AWS_REGIONS else 0
        region = st.selectbox("1. Select AWS Region", AWS_REGIONS, index=default_idx, key="aws_region_select")
        st.session_state["aws_region"] = region

    with c_btn:
        st.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
        if st.button("🔌 Connect to AWS", key="btn_aws_connect", type="primary", use_container_width=True):
            with st.spinner(f"Verifying AWS credentials & CloudWatch access in {region}..."):
                status = check_aws_connectivity(region)
                st.session_state["aws_status"] = status
                if status.connected:
                    ok, groups, grp_msg = _cached_list_log_groups(region, "")
                    st.session_state["aws_log_groups"] = groups if ok else []
                    st.session_state["aws_log_group_msg"] = grp_msg
                else:
                    st.session_state["aws_log_groups"] = []

    with c_refresh:
        st.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Refresh Groups", key="btn_aws_refresh", use_container_width=True):
            _cached_list_log_groups.clear()
            status = st.session_state.get("aws_status")
            if status and status.connected:
                ok, groups, grp_msg = _cached_list_log_groups(region, "")
                st.session_state["aws_log_groups"] = groups if ok else []
                st.session_state["aws_log_group_msg"] = grp_msg

    aws_status = st.session_state.get("aws_status")
    if aws_status is None:
        st.info("Select an AWS region and click **Connect to AWS** to verify credentials and list CloudWatch Log Groups.")
        return

    if not aws_status.connected:
        st.error(f"AWS Connection Failed ({aws_status.error_code or 'Error'}): {aws_status.message}")
        st.markdown(
            """
            **How to configure AWS credentials securely:**
            - Attach an IAM Role (EC2/ECS/EKS) with `logs:DescribeLogGroups` and `logs:FilterLogEvents`.
            - Or set `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` environment variables (or `.env`).
            - Or configure `.streamlit/secrets.toml` under `[aws]`.
            """
        )
        return

    st.success(
        f"Connected to **{aws_status.region}** · Account `{aws_status.account_masked}` · "
        f"Auth: **{aws_status.credential_source}**"
    )

    # Step 3 & 4: Log Group + Time Range
    groups = st.session_state.get("aws_log_groups", [])
    prefix_filter = st.text_input("Filter Log Groups by prefix (optional)", placeholder="/aws/lambda/")
    if prefix_filter:
        filtered_groups = [g for g in groups if prefix_filter.lower() in g["name"].lower()]
    else:
        filtered_groups = groups

    if not filtered_groups:
        st.warning(st.session_state.get("aws_log_group_msg") or "No CloudWatch Log Groups matched in this region.")
        return

    group_names = [g["name"] for g in filtered_groups]
    c_grp, c_range, c_limit = st.columns([2.2, 1.3, 1.0])
    with c_grp:
        selected_group = st.selectbox("2. Select CloudWatch Log Group", group_names, key="aws_selected_group")
        grp_info = next((g for g in filtered_groups if g["name"] == selected_group), None)
        if grp_info:
            st.caption(
                f"Stored: {format_bytes(grp_info['stored_bytes'])} | "
                f"Retention: {grp_info['retention_days'] or 'Never expire'} days"
            )
    with c_range:
        time_preset = st.selectbox(
            "3. Time Range (UTC)",
            ["Last 15 minutes", "Last 1 hour", "Last 6 hours", "Last 24 hours", "Last 7 days", "Custom"],
            index=1,
            key="aws_time_preset",
        )
    with c_limit:
        max_events = st.number_input("Max Events", min_value=50, max_value=2000, value=300, step=50)

    now_utc = datetime.now(timezone.utc)
    if time_preset == "Custom":
        c_s, c_e = st.columns(2)
        with c_s:
            start_date = st.date_input("Start Date (UTC)", value=(now_utc - timedelta(hours=1)).date())
            start_clock = st.time_input("Start Time (UTC)", value=(now_utc - timedelta(hours=1)).time().replace(microsecond=0))
        with c_e:
            end_date = st.date_input("End Date (UTC)", value=now_utc.date())
            end_clock = st.time_input("End Time (UTC)", value=now_utc.time().replace(microsecond=0))
        start_dt = datetime.combine(start_date, start_clock, tzinfo=timezone.utc)
        end_dt = datetime.combine(end_date, end_clock, tzinfo=timezone.utc)
    else:
        delta_map = {
            "Last 15 minutes": timedelta(minutes=15),
            "Last 1 hour": timedelta(hours=1),
            "Last 6 hours": timedelta(hours=6),
            "Last 24 hours": timedelta(hours=24),
            "Last 7 days": timedelta(days=7),
        }
        end_dt = now_utc
        start_dt = now_utc - delta_map[time_preset]

    filter_pattern = st.text_input(
        "CloudWatch Filter Pattern (optional)",
        placeholder='e.g. ?ERROR ?Failed ?AccessDenied',
    )

    if st.button("📥 Fetch Logs from AWS", key="btn_aws_fetch", type="primary"):
        with st.spinner(f"Fetching up to {max_events} events from {selected_group}..."):
            fetch_res = fetch_log_events(
                region_name=region,
                log_group_name=selected_group,
                start_time=start_dt,
                end_time=end_dt,
                filter_pattern=filter_pattern,
                limit=int(max_events),
            )
        if not fetch_res.success:
            st.error(fetch_res.message)
            st.session_state["aws_fetched_records"] = []
        elif not fetch_res.records:
            st.warning(fetch_res.message)
            st.session_state["aws_fetched_records"] = []
        else:
            st.session_state["aws_fetched_records"] = fetch_res.records
            st.session_state["aws_fetch_meta"] = {
                "log_group": selected_group,
                "region": region,
                "message": fetch_res.message,
            }

    fetched = st.session_state.get("aws_fetched_records", [])
    if fetched:
        fmeta = st.session_state.get("aws_fetch_meta", {})
        st.success(f"Retrieved **{len(fetched)}** record(s) from `{fmeta.get('log_group', '')}`.")
        preview_df = pd.DataFrame(
            [
                {
                    "Timestamp": r.get("timestamp", ""),
                    "Log Stream": r.get("log_stream", ""),
                    "Message": str(r.get("message", ""))[:180],
                }
                for r in fetched[:100]
            ]
        )
        with st.expander("Preview Retrieved AWS Logs (up to first 100 records)", expanded=True):
            st.dataframe(preview_df, use_container_width=True, height=260, hide_index=True)

        if st.button("🚀 Analyze AWS Logs", key="btn_analyze_aws", type="primary"):
            _execute_and_store_analysis(
                raw_records=fetched,
                source_name=f"AWS CloudWatch ({fmeta.get('log_group', 'logs')})",
                selected_model=selected_model,
            )


def render() -> None:
    """Render the Log Analysis page with Manual Upload and AWS CloudWatch tabs."""
    render_page_header(
        "Log Analysis & Ingestion",
        "Ingest Linux or AWS CloudWatch logs via file upload or live Boto3 CloudWatch APIs.",
    )

    mode = st.session_state.get("model_mode", MODEL_MODE)
    available_models = get_available_models(mode)
    current_idx = (
        available_models.index(st.session_state["selected_model"])
        if st.session_state.get("selected_model") in available_models
        else 0
    )

    _, center_col, _ = st.columns([1, 2, 1])
    with center_col:
        selected_model = st.selectbox(
            "Select Detection Model",
            available_models,
            index=current_idx,
            key="log_analysis_model_select",
        )
        st.session_state["selected_model"] = selected_model

    if mode == "demo":
        st.info(
            f"Running in **Demo Mode** with **{selected_model}** (deterministic rule-based simulation). "
            "Both upload and AWS inputs share the exact same preprocessing pipeline."
        )
    else:
        artifact_status = check_real_model_artifacts(selected_model)
        if not artifact_status["ready"]:
            st.error(
                f"Missing artifacts for **{selected_model}**: {', '.join(artifact_status['missing_required'])}. "
                "Add trained files to `model_artifacts/` (see MODEL_INTEGRATION.md)."
            )

    tab_manual, tab_aws = st.tabs(["📁 Manual Log Upload (CSV / JSON / TXT)", "☁️ AWS CloudWatch Integration"])
    with tab_manual:
        _render_manual_upload_tab(selected_model)
    with tab_aws:
        _render_aws_cloudwatch_tab(selected_model)
