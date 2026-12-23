"""Interactive Plotly charts styled for the dark cybersecurity SOC theme."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

COLOR_NORMAL = "#10B981"
COLOR_ANOMALY = "#EF4444"
COLOR_CYAN = "#00D4FF"
COLOR_BLUE = "#3B82F6"
COLOR_AMBER = "#F59E0B"
GRID_COLOR = "rgba(148, 163, 184, 0.12)"
FONT_COLOR = "#CBD5E1"


def _apply_soc_layout(fig: go.Figure, title: str = "", height: int = 330) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#F1F5F9"), x=0.01, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11, 19, 36, 0.55)",
        font=dict(color=FONT_COLOR, size=12),
        height=height,
        margin=dict(l=16, r=16, t=44 if title else 20, b=16),
        legend=dict(
            bgcolor="rgba(15, 26, 46, 0.6)",
            bordercolor="rgba(56, 189, 248, 0.2)",
            borderwidth=1,
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
    )
    return fig


def chart_logs_over_time(df: pd.DataFrame) -> go.Figure:
    """Plot Normal vs Anomaly log volume over time buckets (or record sequence if no timestamps)."""
    fig = go.Figure()
    if df.empty:
        return _apply_soc_layout(fig, "Logs Activity Over Time")

    work = df.copy()
    valid_dt = pd.to_datetime(work.get("timestamp_dt"), utc=True, errors="coerce")
    if valid_dt.notna().sum() >= 2:
        work = work[valid_dt.notna()].copy()
        work["bucket"] = valid_dt[valid_dt.notna()].dt.floor("1min")
        span_seconds = (work["bucket"].max() - work["bucket"].min()).total_seconds()
        if span_seconds > 6 * 3600:
            work["bucket"] = valid_dt[valid_dt.notna()].dt.floor("1h")
        elif span_seconds < 120:
            work["bucket"] = valid_dt[valid_dt.notna()].dt.floor("15s")

        grouped = work.groupby(["bucket", "prediction"]).size().unstack(fill_value=0).reset_index()
        x_vals = grouped["bucket"]
        x_title = "Time (UTC)"
    else:
        work["bucket"] = (np.arange(len(work)) // max(1, len(work) // 10)) + 1
        grouped = work.groupby(["bucket", "prediction"]).size().unstack(fill_value=0).reset_index()
        x_vals = grouped["bucket"]
        x_title = "Event Batch Window"

    normal_y = grouped["Normal"] if "Normal" in grouped.columns else np.zeros(len(grouped))
    anom_y = grouped["Anomaly"] if "Anomaly" in grouped.columns else np.zeros(len(grouped))

    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=normal_y,
            name="Normal",
            mode="lines+markers",
            line=dict(color=COLOR_NORMAL, width=2.2),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=anom_y,
            name="Anomaly",
            mode="lines+markers",
            line=dict(color=COLOR_ANOMALY, width=2.5),
            fill="tozeroy",
            fillcolor="rgba(239, 68, 68, 0.16)",
        )
    )
    _apply_soc_layout(fig, "Logs Activity Over Time")
    fig.update_xaxes(title_text=x_title)
    fig.update_yaxes(title_text="Event Count")
    return fig


def chart_normal_vs_anomaly_donut(normal_count: int, anomaly_count: int) -> go.Figure:
    """Donut chart comparing Normal vs Anomalous log events."""
    total = normal_count + anomaly_count
    anom_pct = (anomaly_count / total * 100.0) if total > 0 else 0.0

    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Normal", "Anomaly"],
                values=[normal_count, anomaly_count],
                hole=0.62,
                marker=dict(colors=[COLOR_NORMAL, COLOR_ANOMALY], line=dict(color="#060B16", width=2)),
                textinfo="label+percent",
                hovertemplate="%{label}: %{value} events (%{percent})<extra></extra>",
            )
        ]
    )
    _apply_soc_layout(fig, "Normal vs Anomalous Events")
    fig.add_annotation(
        text=f"<b>{anom_pct:.1f}%</b><br><span style='font-size:11px;color:#94A3B8'>Anomaly Rate</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=18, color="#F8FAFC"),
    )
    return fig


def chart_anomaly_score_distribution(df: pd.DataFrame, threshold: float = 0.55) -> go.Figure:
    """Histogram showing distribution of anomaly scores separated by classification."""
    fig = go.Figure()
    if df.empty:
        return _apply_soc_layout(fig, "Anomaly Score Distribution")

    for label, color in [("Normal", COLOR_NORMAL), ("Anomaly", COLOR_ANOMALY)]:
        subset = df[df["prediction"] == label]
        if not subset.empty:
            fig.add_trace(
                go.Histogram(
                    x=subset["anomaly_score"],
                    name=label,
                    marker_color=color,
                    opacity=0.78,
                    nbinsx=20,
                )
            )

    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color=COLOR_AMBER,
        annotation_text=f"Threshold ({threshold:.2f})",
        annotation_font_color=COLOR_AMBER,
    )
    _apply_soc_layout(fig, "Anomaly Score Distribution")
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="Anomaly Score", range=[0, 1.05])
    fig.update_yaxes(title_text="Events")
    return fig


def chart_detection_trends(df: pd.DataFrame, threshold: float = 0.55) -> go.Figure:
    """Sequential anomaly score trajectory highlighting anomalous spikes."""
    fig = go.Figure()
    if df.empty:
        return _apply_soc_layout(fig, "Recent Detection Trends")

    work = df.copy().reset_index(drop=True)
    x_axis = work["record_id"]

    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=work["anomaly_score"],
            mode="lines",
            name="Score Trajectory",
            line=dict(color=COLOR_CYAN, width=1.6),
            opacity=0.65,
        )
    )

    for label, color, size in [("Normal", COLOR_NORMAL, 6), ("Anomaly", COLOR_ANOMALY, 10)]:
        sub = work[work["prediction"] == label]
        if not sub.empty:
            fig.add_trace(
                go.Scatter(
                    x=sub["record_id"],
                    y=sub["anomaly_score"],
                    mode="markers",
                    name=label,
                    marker=dict(color=color, size=size, line=dict(color="#060B16", width=1)),
                    text=sub["original_log"].str.slice(0, 90),
                    hovertemplate="<b>%{x}</b><br>Score: %{y:.3f}<br>%{text}<extra></extra>",
                )
            )

    fig.add_hline(y=threshold, line_dash="dot", line_color=COLOR_AMBER)
    _apply_soc_layout(fig, "Recent Detection Trends (Score per Event)")
    fig.update_xaxes(title_text="Event Sequence ID", tickangle=-30, nticks=12)
    fig.update_yaxes(title_text="Anomaly Score", range=[0, 1.05])
    return fig


def chart_model_comparison_bars(metrics_list: List[Dict[str, Any]], is_simulated: bool) -> go.Figure:
    """Grouped bar chart comparing classification metrics across models."""
    fig = go.Figure()
    if not metrics_list:
        return _apply_soc_layout(fig, "Model Metric Comparison")

    model_names = [m["model_name"] for m in metrics_list]
    metric_specs = [
        ("Precision", "precision", COLOR_CYAN),
        ("Recall", "recall", COLOR_BLUE),
        ("F1-Score", "f1_score", COLOR_NORMAL),
        ("Accuracy", "accuracy", COLOR_AMBER),
        ("ROC-AUC", "roc_auc", COLOR_ANOMALY),
    ]

    for label, key, color in metric_specs:
        vals = [m.get(key) for m in metrics_list]
        if any(v is not None for v in vals):
            fig.add_trace(
                go.Bar(
                    name=label,
                    x=model_names,
                    y=[v if v is not None else 0 for v in vals],
                    marker_color=color,
                    text=[f"{v:.2f}" if v is not None else "N/A" for v in vals],
                    textposition="outside",
                )
            )

    suffix = " (Simulated Placeholder Values)" if is_simulated else ""
    _apply_soc_layout(fig, f"Model Evaluation Metrics{suffix}", height=360)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Score", range=[0, 1.12])
    return fig


def chart_confusion_matrix(cm: List[List[int]], model_name: str, is_simulated: bool) -> go.Figure:
    """Render a 2x2 Confusion Matrix heatmap."""
    z = np.array(cm, dtype=int)
    labels = ["Normal", "Anomaly"]
    fig = px.imshow(
        z,
        x=[f"Pred {l}" for l in labels],
        y=[f"Actual {l}" for l in labels],
        text_auto=True,
        color_continuous_scale=[[0, "#0B1324"], [0.5, "#1D4ED8"], [1, "#00D4FF"]],
    )
    suffix = " [Simulated]" if is_simulated else ""
    _apply_soc_layout(fig, f"Confusion Matrix — {model_name}{suffix}", height=300)
    fig.update_coloraxes(showscale=False)
    return fig


def chart_inference_time(metrics_list: List[Dict[str, Any]], is_simulated: bool) -> go.Figure:
    """Compare inference latency per 100 events across models."""
    fig = go.Figure()
    if not metrics_list:
        return _apply_soc_layout(fig, "Inference Latency")

    available = [
        (m["model_name"], float(m["inference_time_ms_per_100"]))
        for m in metrics_list
        if m.get("inference_time_ms_per_100") is not None
    ]
    if not available:
        return _apply_soc_layout(fig, "Inference Latency (Unavailable)")
    names = [name for name, _ in available]
    times = [value for _, value in available]
    fig.add_trace(
        go.Bar(
            x=times,
            y=names,
            orientation="h",
            marker=dict(color=[COLOR_CYAN, COLOR_BLUE, COLOR_NORMAL][: len(names)]),
            text=[f"{t:.1f} ms" for t in times],
            textposition="outside",
        )
    )
    suffix = " (Simulated)" if is_simulated else ""
    _apply_soc_layout(fig, f"Inference Time per 100 Log Events{suffix}", height=280)
    fig.update_xaxes(title_text="Milliseconds (lower is faster)", range=[0, max(times or [10]) * 1.25])
    return fig
