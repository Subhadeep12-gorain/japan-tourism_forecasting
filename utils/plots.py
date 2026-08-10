"""Plotly chart builders for the Tourism Dashboard."""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Optional

# Theme colours
CLR_PRIMARY   = "#38BDF8"
CLR_ACCENT    = "#F59E0B"
CLR_PEAK      = "#F87171"
CLR_SAFE      = "#34D399"
CLR_NAVY      = "#F1F5F9"
CLR_MUTED     = "#94A3B8"
CLR_BG        = "#0F172A"
CLR_SURFACE   = "#1E293B"
CLR_COVID     = "rgba(248, 113, 113, 0.10)"
CLR_RECOVERY  = "rgba(245, 158, 11, 0.10)"
CLR_GRID      = "rgba(56, 189, 248, 0.08)"
CLR_AXIS      = "#475569"

FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, sans-serif"

BASE_LAYOUT = dict(
    font=dict(family=FONT_FAMILY, color=CLR_MUTED),
    paper_bgcolor="rgba(30, 41, 59, 0)",
    plot_bgcolor="rgba(30, 41, 59, 0)",
    margin=dict(l=0, r=0, t=36, b=0),
)

RESET_ZOOM_BUTTON = dict(
    type="buttons",
    direction="left",
    buttons=[dict(
        args=[{"xaxis.autorange": True, "yaxis.autorange": True}],
        label="↺ Reset Zoom",
        method="relayout",
    )],
    pad={"r": 0, "t": 0},
    showactive=False,
    x=1, xanchor="right", y=1.15, yanchor="top",
    font=dict(color=CLR_MUTED, size=11),
    bgcolor=CLR_SURFACE,
    bordercolor=CLR_AXIS,
)

HOVER_STYLE = dict(bgcolor=CLR_SURFACE, font_color=CLR_NAVY, bordercolor=CLR_PRIMARY)


# ---------------------------------------------------------------------------
# Sparkline — last 12 months + predicted point (Prediction page)
# ---------------------------------------------------------------------------
def sparkline_chart(
    df: pd.DataFrame,
    prefecture: str,
    pred_year: int,
    pred_month: int,
    predicted_stays: Optional[float] = None,
) -> go.Figure:
    """Line chart: trailing 12 months plus optional predicted month."""
    pref_df = df[df["prefecture"] == prefecture].copy()
    pref_df["date_num"] = pref_df["year"] * 100 + pref_df["month"]
    target_num = pred_year * 100 + pred_month
    history = pref_df[pref_df["date_num"] < target_num].sort_values("date_num").tail(12)

    if history.empty:
        return go.Figure()

    labels = [f"{int(r.year)}-{int(r.month):02d}" for _, r in history.iterrows()]
    values = history["overnight_stays"].values

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=labels, y=values,
        mode="lines+markers",
        line=dict(color=CLR_PRIMARY, width=2.5),
        marker=dict(size=6, color=CLR_PRIMARY, line=dict(color=CLR_BG, width=1.5)),
        name="Historical",
        hovertemplate="%{x}: %{y:,.0f}<extra></extra>",
    ))

    if predicted_stays is not None:
        pred_label = f"{pred_year}-{pred_month:02d} (pred)"
        fig.add_trace(go.Scatter(
            x=[pred_label], y=[predicted_stays],
            mode="markers",
            marker=dict(size=14, color=CLR_ACCENT, symbol="diamond",
                        line=dict(color="white", width=2)),
            name="Predicted",
            hovertemplate=f"Predicted: %{{y:,.0f}}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=[labels[-1], pred_label],
            y=[values[-1], predicted_stays],
            mode="lines",
            line=dict(color=CLR_ACCENT, dash="dot", width=1.5),
            hoverinfo="skip",
        ))

    fig.update_layout(
        **BASE_LAYOUT,
        height=260,
        xaxis=dict(showgrid=False, tickfont=dict(size=11, color=CLR_MUTED),
                   title=None, linecolor=CLR_AXIS, tickcolor=CLR_AXIS),
        yaxis=dict(showgrid=True, gridcolor=CLR_GRID,
                   tickformat=",.0f", title=None,
                   tickfont=dict(color=CLR_MUTED), linecolor=CLR_AXIS),
        showlegend=False,
        hoverlabel=HOVER_STYLE,
        updatemenus=[RESET_ZOOM_BUTTON],
    )
    return fig


# ---------------------------------------------------------------------------
# Monthly average bar chart (replaces st.bar_chart for dark theme support)
# ---------------------------------------------------------------------------
MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
MONTH_MAP = {i + 1: name for i, name in enumerate(MONTH_ORDER)}


def monthly_avg_bar_chart(pref_df: pd.DataFrame) -> go.Figure:
    """Bar chart of average overnight stays per calendar month."""
    monthly = pref_df.groupby("month")["overnight_stays"].mean().reset_index()
    monthly["month_name"] = monthly["month"].map(MONTH_MAP)
    monthly = monthly.sort_values("month")

    fig = go.Figure(go.Bar(
        x=monthly["month_name"],
        y=monthly["overnight_stays"],
        marker=dict(color=CLR_PRIMARY, line=dict(color=CLR_PRIMARY, width=0)),
        hovertemplate="%{x}: %{y:,.0f}<extra></extra>",
    ))

    fig.update_layout(
        **BASE_LAYOUT,
        height=220,
        xaxis=dict(tickfont=dict(size=10, color=CLR_MUTED), linecolor=CLR_AXIS,
                   tickangle=-45, categoryorder="array", categoryarray=MONTH_ORDER),
        yaxis=dict(tickfont=dict(size=10, color=CLR_MUTED), linecolor=CLR_AXIS,
                   gridcolor=CLR_GRID, tickformat=",.0f"),
        hoverlabel=HOVER_STYLE,
        bargap=0.15,
    )
    return fig


# ---------------------------------------------------------------------------
# Full time-series with COVID / recovery shading (Features page)
# ---------------------------------------------------------------------------
def full_timeseries_chart(df: pd.DataFrame, prefecture: str) -> go.Figure:
    """Monthly overnight stays from 2007–2026 with event shading."""
    pref_df = df[df["prefecture"] == prefecture].sort_values(["year", "month"])
    pref_df["date_str"] = pref_df["year"].astype(str) + "-" + pref_df["month"].apply(lambda m: f"{m:02d}")

    fig = go.Figure()

    fig.add_vrect(x0="2020-01", x1="2021-12",
                  fillcolor=CLR_COVID, layer="below", line_width=0,
                  annotation_text="COVID Shock", annotation_position="top left",
                  annotation_font_color=CLR_PEAK, annotation_font_size=11)

    fig.add_vrect(x0="2022-01", x1="2022-12",
                  fillcolor=CLR_RECOVERY, layer="below", line_width=0,
                  annotation_text="Recovery", annotation_position="top left",
                  annotation_font_color=CLR_ACCENT, annotation_font_size=11)

    fig.add_trace(go.Scatter(
        x=pref_df["date_str"], y=pref_df["overnight_stays"],
        mode="lines",
        line=dict(color=CLR_PRIMARY, width=2),
        fill="tozeroy",
        fillcolor="rgba(14, 165, 233, 0.08)",
        hovertemplate="%{x}: %{y:,.0f}<extra></extra>",
    ))

    reset_btn = {**RESET_ZOOM_BUTTON, "y": 1.1, "yanchor": "bottom", "pad": {"r": 0, "t": -10}}
    fig.update_layout(
        **BASE_LAYOUT,
        height=320,
        showlegend=False,
        updatemenus=[reset_btn],
        xaxis=dict(showgrid=False, tickangle=-45,
                   tickfont=dict(size=10, color=CLR_MUTED), linecolor=CLR_AXIS),
        yaxis=dict(showgrid=True, gridcolor=CLR_GRID,
                   tickformat=",.0f", title="Overnight Stays",
                   title_font=dict(color=CLR_MUTED),
                   tickfont=dict(color=CLR_MUTED), linecolor=CLR_AXIS),
        hoverlabel=HOVER_STYLE,
    )
    return fig


# ---------------------------------------------------------------------------
# Seasonality heatmap (Features page)
# ---------------------------------------------------------------------------
def seasonality_heatmap(df: pd.DataFrame, prefecture: str) -> go.Figure:
    """Heatmap: rows = years, cols = months, colour = overnight stays."""
    pref_df = df[df["prefecture"] == prefecture]
    pivot = pref_df.pivot_table(index="year", columns="month",
                                values="overnight_stays", aggfunc="mean")
    pivot = pivot.sort_index(ascending=False)

    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    col_labels = [month_labels[c - 1] for c in pivot.columns]

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=col_labels,
        y=[str(y) for y in pivot.index],
        colorscale=[[0, "#1E293B"], [0.4, "#0369A1"], [0.7, CLR_PRIMARY], [1, "#F59E0B"]],
        hovertemplate="Year %{y} — %{x}: %{z:,.0f} stays<extra></extra>",
        colorbar=dict(title="Stays", tickformat=",.0f", len=0.8, thickness=12,
                      title_font=dict(color=CLR_MUTED), tickfont=dict(color=CLR_MUTED)),
    ))

    reset_btn = {**RESET_ZOOM_BUTTON, "y": 1.1, "yanchor": "bottom", "pad": {"r": 0, "t": -10}}
    fig.update_layout(
        **BASE_LAYOUT,
        height=400,
        showlegend=False,
        updatemenus=[reset_btn],
        xaxis=dict(side="top", tickfont=dict(size=12, color=CLR_MUTED), linecolor=CLR_AXIS),
        yaxis=dict(tickfont=dict(size=11, color=CLR_MUTED), linecolor=CLR_AXIS),
        hoverlabel=HOVER_STYLE,
    )
    return fig


# ---------------------------------------------------------------------------
# Feature importance — horizontal bar (Features page)
# ---------------------------------------------------------------------------
def feature_importance_chart(
    model,
    feature_cols: list,
    title: str,
    color: str = CLR_PRIMARY,
) -> go.Figure:
    """Top-10 feature importances. Works with CatBoost and sklearn-style APIs."""
    try:
        importances = model.get_feature_importance()
    except AttributeError:
        importances = model.feature_importances_

    fi = pd.DataFrame({"feature": feature_cols, "importance": importances})
    fi = fi.sort_values("importance", ascending=True).tail(10)

    mn, mx = fi["importance"].min(), fi["importance"].max()
    norm = ((fi["importance"] - mn) / (mx - mn + 1e-9)).values
    bar_colors = [f"rgba(56,189,248,{0.30 + 0.70 * v:.2f})" for v in norm]

    fig = go.Figure(go.Bar(
        x=fi["importance"], y=fi["feature"],
        orientation="h",
        marker=dict(color=bar_colors),
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text=title, font=dict(size=14, color=CLR_NAVY), x=0),
        height=340,
        showlegend=False,
        xaxis=dict(showgrid=True, gridcolor=CLR_GRID, title="Importance",
                   title_font=dict(color=CLR_MUTED),
                   tickfont=dict(color=CLR_MUTED), linecolor=CLR_AXIS),
        yaxis=dict(showgrid=False, tickfont=dict(size=12, color=CLR_NAVY), linecolor=CLR_AXIS),
        hoverlabel=HOVER_STYLE,
    )
    return fig


# ---------------------------------------------------------------------------
# ROC curve (unused currently, kept for potential future use)
# ---------------------------------------------------------------------------
def roc_curve_chart(roc_data: dict) -> go.Figure:
    """Multi-line ROC curve with diagonal baseline."""
    colors = [CLR_MUTED, CLR_ACCENT, CLR_PRIMARY]
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        line=dict(color="#CBD5E1", dash="dash", width=1),
        hoverinfo="skip", name="Random",
    ))

    for (name, (fpr, tpr, auc_val)), color in zip(roc_data.items(), colors):
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode="lines",
            line=dict(color=color, width=2.5),
            name=f"{name} (AUC={auc_val:.4f})",
            hovertemplate=f"{name} — FPR: %{{x:.3f}}, TPR: %{{y:.3f}}<extra></extra>",
        ))

    fig.update_layout(
        **BASE_LAYOUT,
        showlegend=True,
        legend=dict(x=0.6, y=0.1, bgcolor="rgba(255,255,255,0.8)"),
        height=380,
        xaxis=dict(title="False Positive Rate", range=[0, 1],
                   showgrid=True, gridcolor="rgba(0,0,0,0.05)"),
        yaxis=dict(title="True Positive Rate", range=[0, 1],
                   showgrid=True, gridcolor="rgba(0,0,0,0.05)"),
    )
    return fig


# ---------------------------------------------------------------------------
# Cross-prefecture comparison bar (Features page)
# ---------------------------------------------------------------------------
def prefecture_comparison_chart(df: pd.DataFrame, selected: str) -> go.Figure:
    """Horizontal bar chart of mean overnight stays, selected prefecture highlighted."""
    means = (df.groupby("prefecture")["overnight_stays"]
               .mean()
               .sort_values(ascending=True)
               .reset_index())
    means.columns = ["prefecture", "mean_stays"]

    colors = [CLR_ACCENT if p == selected else CLR_PRIMARY for p in means["prefecture"]]

    fig = go.Figure(go.Bar(
        x=means["mean_stays"], y=means["prefecture"],
        orientation="h",
        marker=dict(color=colors, opacity=0.85),
        hovertemplate="%{y}: %{x:,.0f}<extra></extra>",
    ))

    fig.update_layout(
        font=dict(family=FONT_FAMILY, color=CLR_MUTED),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        height=900,
        margin=dict(l=0, r=0, t=24, b=0),
        xaxis=dict(showgrid=True, gridcolor=CLR_GRID,
                   tickformat=",.0f", title="Mean Overnight Stays",
                   title_font=dict(color=CLR_MUTED),
                   tickfont=dict(color=CLR_MUTED), linecolor=CLR_AXIS),
        yaxis=dict(showgrid=False, tickfont=dict(size=11, color=CLR_MUTED), linecolor=CLR_AXIS),
        hoverlabel=dict(bgcolor=CLR_SURFACE, font_color=CLR_NAVY, bordercolor=CLR_ACCENT),
    )
    return fig


# ---------------------------------------------------------------------------
# RMSE comparison bar (unused currently, kept for potential future use)
# ---------------------------------------------------------------------------
def rmse_comparison_chart(comparison_df: pd.DataFrame) -> go.Figure:
    """Side-by-side bar chart comparing pooled vs segmented RMSE per prefecture."""
    df = comparison_df.sort_values("pooled_rmse").reset_index()
    df.columns = [c if c != "index" else "prefecture" for c in df.columns]
    if "prefecture" not in df.columns:
        df = df.rename(columns={df.columns[0]: "prefecture"})

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Pooled CatBoost",
        x=df["prefecture"], y=df["pooled_rmse"],
        marker_color=CLR_PRIMARY,
        hovertemplate="%{x}<br>Pooled RMSE: %{y:.4f}<extra></extra>",
    ))
    if "segmented_rmse" in df.columns:
        fig.add_trace(go.Bar(
            name="Segmented",
            x=df["prefecture"], y=df["segmented_rmse"],
            marker_color=CLR_ACCENT, opacity=0.75,
            hovertemplate="%{x}<br>Segmented RMSE: %{y:.4f}<extra></extra>",
        ))

    fig.update_layout(
        **BASE_LAYOUT,
        barmode="group",
        showlegend=True,
        legend=dict(x=0.01, y=0.99, bgcolor=CLR_SURFACE,
                    font=dict(color=CLR_MUTED), bordercolor=CLR_AXIS),
        height=420,
        xaxis=dict(showgrid=False, tickangle=-60,
                   tickfont=dict(size=9, color=CLR_MUTED), linecolor=CLR_AXIS),
        yaxis=dict(showgrid=True, gridcolor=CLR_GRID, title="RMSE (log scale)",
                   title_font=dict(color=CLR_MUTED),
                   tickfont=dict(color=CLR_MUTED), linecolor=CLR_AXIS),
        hoverlabel=HOVER_STYLE,
    )
    return fig
