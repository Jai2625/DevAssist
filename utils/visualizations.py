"""Plotly & Matplotlib visualization helpers styled for DevAssist workspace."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


TEAL_PALETTE = ["#14b8a6", "#0d9488", "#2dd4bf", "#5eead4", "#0f766e", "#94a3b8"]


def _style_plotly(fig: go.Figure, theme_mode: str = "dark", title: str = "") -> go.Figure:
    text_color = "#1f2328" if theme_mode == "light" else "#e6edf3"
    grid_color = "rgba(100,116,139,0.22)" if theme_mode == "light" else "rgba(148,163,184,0.14)"
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=text_color)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color=text_color),
        margin=dict(l=36, r=20, t=42 if title else 20, b=36),
        xaxis=dict(gridcolor=grid_color, zerolinecolor=grid_color),
        yaxis=dict(gridcolor=grid_color, zerolinecolor=grid_color),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        height=360,
    )
    return fig


def build_auto_chart(
    df: pd.DataFrame,
    chart_type: Optional[str] = None,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    theme_mode: str = "dark",
) -> Optional[go.Figure]:
    """Build an appropriate Plotly chart from SQL query results when data is chartable."""
    if df is None or df.empty or len(df) < 2 or len(df.columns) < 2:
        return None

    # Auto-infer x and y if not explicitly provided
    if not x_col or x_col not in df.columns:
        non_nums = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
        x_col = non_nums[0] if non_nums else df.columns[0]
    if not y_col or y_col not in df.columns:
        nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != x_col and not str(c).endswith("_id")]
        if not nums:
            return None
        y_col = nums[0]

    plot_df = df.head(30).copy()
    ctype = chart_type
    if not ctype:
        if any(k in str(x_col).lower() for k in ("month", "year", "date")):
            ctype = "line"
        else:
            ctype = "bar"

    if ctype == "line":
        fig = px.line(plot_df, x=x_col, y=y_col, markers=True, color_discrete_sequence=TEAL_PALETTE)
    elif ctype == "pie" and len(plot_df) <= 8:
        fig = px.pie(plot_df, names=x_col, values=y_col, color_discrete_sequence=TEAL_PALETTE, hole=0.45)
    else:
        fig = px.bar(plot_df, x=x_col, y=y_col, color_discrete_sequence=TEAL_PALETTE)

    return _style_plotly(fig, theme_mode=theme_mode, title=f"{y_col} by {x_col}")


def plot_quality_missing_chart(col_stats_df: pd.DataFrame, theme_mode: str = "dark") -> Optional[go.Figure]:
    if col_stats_df.empty:
        return None
    fig = px.bar(
        col_stats_df,
        x="column",
        y="missing_pct",
        color_discrete_sequence=["#14b8a6"],
        labels={"column": "Column", "missing_pct": "Missing (%)"},
    )
    return _style_plotly(fig, theme_mode=theme_mode, title="Column Missingness (%)")


def plot_anomaly_scatter(scored_df: pd.DataFrame, theme_mode: str = "dark", title: str = "Anomaly Distribution (PCA 2D)") -> go.Figure:
    fig = px.scatter(
        scored_df,
        x="pca_1",
        y="pca_2",
        color="anomaly_label",
        size="anomaly_score",
        size_max=14,
        color_discrete_map={"Normal": "#475569", "Anomaly": "#f85149"},
        hover_data=["anomaly_score", "investigation_reason"],
    )
    return _style_plotly(fig, theme_mode=theme_mode, title=title)


def plot_anomaly_score_hist(scored_df: pd.DataFrame, theme_mode: str = "dark") -> go.Figure:
    fig = px.histogram(
        scored_df,
        x="anomaly_score",
        color="anomaly_label",
        nbins=30,
        color_discrete_map={"Normal": "#14b8a6", "Anomaly": "#f85149"},
    )
    return _style_plotly(fig, theme_mode=theme_mode, title="Anomaly Score Distribution")


def plot_roc_comparison(roc_curves: dict[str, dict[str, list[float]]], comparison_df: pd.DataFrame, theme_mode: str = "dark") -> go.Figure:
    fig = go.Figure()
    auc_map = comparison_df.set_index("model")["roc_auc"].to_dict()
    colors = ["#14b8a6", "#38bdf8", "#f59e0b", "#a78bfa"]
    for idx, (mname, pts) in enumerate(roc_curves.items()):
        auc_val = auc_map.get(mname, 0.0)
        fig.add_trace(
            go.Scatter(
                x=pts["fpr"],
                y=pts["tpr"],
                mode="lines",
                name=f"{mname} (AUC={auc_val:.3f})",
                line=dict(width=2, color=colors[idx % len(colors)]),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(dash="dash", color="#64748b", width=1),
        )
    )
    fig.update_xaxes(title_text="False Positive Rate")
    fig.update_yaxes(title_text="True Positive Rate")
    return _style_plotly(fig, theme_mode=theme_mode, title="ROC Curve Comparison (Test Set)")


def plot_confusion_matrix(cm: list[list[int]], theme_mode: str = "dark") -> go.Figure:
    z = np.array(cm)
    fig = px.imshow(
        z,
        text_auto=True,
        x=["Pred: Retained (0)", "Pred: Churned (1)"],
        y=["Actual: Retained (0)", "Actual: Churned (1)"],
        color_continuous_scale="Teal",
    )
    fig.update_coloraxes(showscale=False)
    return _style_plotly(fig, theme_mode=theme_mode, title="Confusion Matrix (Best Model)")


def plot_feature_importance(imp_df: pd.DataFrame, theme_mode: str = "dark") -> go.Figure:
    ordered = imp_df.sort_values("importance", ascending=True)
    fig = px.bar(
        ordered,
        x="importance",
        y="feature",
        orientation="h",
        color_discrete_sequence=["#14b8a6"],
    )
    return _style_plotly(fig, theme_mode=theme_mode, title="Top Predictive Feature Importances")

