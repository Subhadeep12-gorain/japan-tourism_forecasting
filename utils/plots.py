"""
plots.py — All Plotly chart builders for the Tourism Dashboard.

Design tokens applied from UI/UX Pro Max skill:
  Style   : Liquid Glass / Minimalism for data sections
  Palette : Travel/Tourism Agency — Sky Blue primary (#0EA5E9), Orange accent (#EA580C)
  Font    : Inter (injected via CSS)
  Grid    : Off — minimal, clean axes only
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Optional

# ─── Design tokens ────────────────────────────────────────────────────────────
CLR_PRIMARY   = "#0EA5E9"   # Sky blue
CLR_ACCENT    = "#EA580C"   # Adventure orange
CLR_PEAK      = "#E63946"   # Peak red
CLR_SAFE      = "#2A9D8F"   # No-peak green
CLR_NAVY      = "#1E3A8A"   # Deep navy for dark text
CLR_MUTED     = "#64748B"   # Muted grey
CLR_BG        = "#F0F9FF"   # Very light sky
CLR_CARD      = "#FFFFFF"
CLR_COVID     = "rgba(239, 68, 68, 0.08)"
CLR_RECOVERY  = "rgba(234, 88, 12, 0.08)"

FONT_FAMILY   = "Inter, -apple-system, BlinkMacSystemFont, sans-serif"

BASE_LAYOUT = dict(
    font=dict(family=FONT_FAMILY, color="#1E293B"),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=0, r=0, t=36, b=0),
)


# ─── 1. Historical Sparkline (Prediction page) ────────────────────────────────
def sparkline_chart(
    df: pd.DataFrame,
    prefecture: str,
    pred_year: int,
    pred_month: int,
    predicted_stays: Optional[float] = None,
) -> go.Figure:
    """
    Line chart showing last 12 months of overnight_stays for a prefecture,
    plus the predicted month highlighted as a separate point.
    """
    pref_df = df[df["prefecture"] == prefecture].copy()
    pref_df["date_num"] = pref_df["year"] * 100 + pref_df["month"]
    target_num = pred_year * 100 + pred_month
    history = pref_df[pref_df["date_num"] < target_num].sort_values("date_num").tail(12)

    if history.empty:
        return go.Figure()

    labels = [f"{int(r.year)}-{int(r.month):02d}" for _, r in history.iterrows()]
    values = history["overnight_stays"].values

    fig = go.Figure()

    # Main line
    fig.add_trace(go.Scatter(
        x=labels, y=values,
        mode="lines+markers",
        line=dict(color=CLR_PRIMARY, width=2.5),
        marker=dict(size=6, color=CLR_PRIMARY),
        name="Historical",
        hovertemplate="%{x}: %{y:,.0f}<extra></extra>",
    ))

    # Predicted point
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
        # Dashed connector
        last_label = labels[-1]
        fig.add_trace(go.Scatter(
            x=[last_label, pred_label],
            y=[values[-1], predicted_stays],
            mode="lines",
            line=dict(color=CLR_ACCENT, dash="dot", width=1.5),
            hoverinfo="skip",
        ))

    fig.update_layout(
        **BASE_LAYOUT,
        height=220,
        xaxis=dict(showgrid=False, tickfont=dict(size=11), title=None),
        yaxis=dict(showgrid=True, gridcolor="rgba(0,0,0,0.05)",
                   tickformat=",.0f", title=None),
        showlegend=False,
    )
    return fig


# ─── 2. Full Time-Series (Data Explorer) ─────────────────────────────────────
def full_timeseries_chart(df: pd.DataFrame, prefecture: str) -> go.Figure:
    """
    Monthly overnight_stays from 2007–2025 with COVID + recovery shading.
    """
    pref_df = df[df["prefecture"] == prefecture].sort_values(["year", "month"])
    pref_df["date_str"] = pref_df["year"].astype(str) + "-" + pref_df["month"].apply(lambda m: f"{m:02d}")

    fig = go.Figure()

    # COVID shading
    fig.add_vrect(x0="2020-01", x1="2021-12",
                  fillcolor=CLR_COVID, layer="below", line_width=0,
                  annotation_text="COVID Shock", annotation_position="top left",
                  annotation_font_color=CLR_PEAK, annotation_font_size=11)

    # Recovery shading
    fig.add_vrect(x0="2022-01", x1="2022-12",
                  fillcolor=CLR_RECOVERY, layer="below", line_width=0,
                  annotation_text="Recovery", annotation_position="top left",
                  annotation_font_color=CLR_ACCENT, annotation_font_size=11)

    fig.add_trace(go.Scatter(
        x=pref_df["date_str"],
        y=pref_df["overnight_stays"],
        mode="lines",
        line=dict(color=CLR_PRIMARY, width=2),
        fill="tozeroy",
        fillcolor=f"rgba(14, 165, 233, 0.08)",
        hovertemplate="%{x}: %{y:,.0f}<extra></extra>",
    ))

    fig.update_layout(
        **BASE_LAYOUT,
        height=320,
        showlegend=False,
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                buttons=[
                    dict(
                        args=[{"xaxis.autorange": True, "yaxis.autorange": True}],
                        label="↺ Reset Zoom",
                        method="relayout"
                    )
                ],
                pad={"r": 0, "t": -10},
                showactive=False,
                x=1,
                xanchor="right",
                y=1.1,
                yanchor="bottom"
            )
        ],
        xaxis=dict(showgrid=False, tickangle=-45, tickfont=dict(size=10)),
        yaxis=dict(showgrid=True, gridcolor="rgba(0,0,0,0.05)",
                   tickformat=",.0f", title="Overnight Stays"),
    )
    return fig


# ─── 3. Seasonality Heatmap (Data Explorer) ──────────────────────────────────
def seasonality_heatmap(df: pd.DataFrame, prefecture: str) -> go.Figure:
    """
    Heatmap: rows = years, cols = months, color = overnight_stays.
    """
    pref_df = df[df["prefecture"] == prefecture]
    pivot   = pref_df.pivot_table(index="year", columns="month",
                                   values="overnight_stays", aggfunc="mean")
    pivot   = pivot.sort_index(ascending=False)

    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]
    col_labels  = [month_names[c-1] for c in pivot.columns]

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=col_labels,
        y=[str(y) for y in pivot.index],
        colorscale=[[0, "#EFF6FF"], [0.5, CLR_PRIMARY], [1, CLR_NAVY]],
        hovertemplate="Year %{y} — %{x}: %{z:,.0f} stays<extra></extra>",
        colorbar=dict(title="Stays", tickformat=",.0f",
                      len=0.8, thickness=12),
    ))

    fig.update_layout(
        **BASE_LAYOUT,
        height=400,
        showlegend=False,
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                buttons=[
                    dict(
                        args=[{"xaxis.autorange": True, "yaxis.autorange": True}],
                        label="↺ Reset Zoom",
                        method="relayout"
                    )
                ],
                pad={"r": 0, "t": -10},
                showactive=False,
                x=1,
                xanchor="right",
                y=1.1,
                yanchor="bottom"
            )
        ],
        xaxis=dict(side="top", tickfont=dict(size=12)),
        yaxis=dict(tickfont=dict(size=11)),
    )
    return fig


# ─── 4. Feature Importance (Model Intelligence) ───────────────────────────────
def feature_importance_chart(
    model,
    feature_cols: list,
    title: str,
    color: str = CLR_PRIMARY,
) -> go.Figure:
    """
    Horizontal bar chart of XGBoost feature importances (top 10).
    """
    importances = model.feature_importances_
    fi = pd.DataFrame({"feature": feature_cols, "importance": importances})
    fi = fi.sort_values("importance", ascending=True).tail(10)

    fig = go.Figure(go.Bar(
        x=fi["importance"],
        y=fi["feature"],
        orientation="h",
        marker=dict(
            color=fi["importance"],
            colorscale=[[0, f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.3)"],
                        [1, color]],
            showscale=False,
        ),
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text=title, font=dict(size=14, color=CLR_NAVY), x=0),
        height=340,
        showlegend=False,
        xaxis=dict(showgrid=True, gridcolor="rgba(0,0,0,0.05)", title="Importance"),
        yaxis=dict(showgrid=False, tickfont=dict(size=12)),
    )
    return fig


# ─── 5. ROC Curve (Model Intelligence) ───────────────────────────────────────
def roc_curve_chart(
    roc_data: dict,   # {"LR": (fpr, tpr, auc), "RF": ..., "XGBoost": ...}
) -> go.Figure:
    """
    Multi-line ROC curve with diagonal baseline.
    """
    colors = [CLR_MUTED, CLR_ACCENT, CLR_PRIMARY]
    fig = go.Figure()

    # Diagonal baseline
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        line=dict(color="#CBD5E1", dash="dash", width=1),
        hoverinfo="skip",
        name="Random",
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


# ─── 6. Cross-Prefecture Comparison Bar (Data Explorer) ──────────────────────
def prefecture_comparison_chart(df: pd.DataFrame, selected: str) -> go.Figure:
    """
    Horizontal bar chart of mean overnight_stays for all 47 prefectures.
    Selected prefecture is highlighted.
    """
    means = (df.groupby("prefecture")["overnight_stays"]
               .mean()
               .sort_values(ascending=True)
               .reset_index())
    means.columns = ["prefecture", "mean_stays"]

    colors = [CLR_NAVY if p == selected else CLR_PRIMARY
              for p in means["prefecture"]]

    fig = go.Figure(go.Bar(
        x=means["mean_stays"],
        y=means["prefecture"],
        orientation="h",
        marker=dict(color=colors),
        hovertemplate="%{y}: %{x:,.0f}<extra></extra>",
    ))

    fig.update_layout(
        font=dict(family=FONT_FAMILY, color="#1E293B"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        height=900,
        margin=dict(l=0, r=0, t=24, b=0),
        xaxis=dict(showgrid=True, gridcolor="rgba(0,0,0,0.05)",
                   tickformat=",.0f", title="Mean Overnight Stays"),
        yaxis=dict(showgrid=False, tickfont=dict(size=11)),
    )
    return fig


# ─── 7. RMSE Heatmap (Model Intelligence) ─────────────────────────────────────
def rmse_comparison_chart(comparison_df: pd.DataFrame) -> go.Figure:
    """
    Side-by-side bar chart comparing pooled vs segmented RMSE per prefecture.
    """
    df = comparison_df.sort_values("pooled_rmse").reset_index()
    df.columns = [c if c != "index" else "prefecture" for c in df.columns]
    if "prefecture" not in df.columns:
        df = df.rename(columns={df.columns[0]: "prefecture"})

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Pooled XGBoost",
        x=df["prefecture"],
        y=df["pooled_rmse"],
        marker_color=CLR_PRIMARY,
        hovertemplate="%{x}<br>Pooled RMSE: %{y:.4f}<extra></extra>",
    ))
    if "segmented_rmse" in df.columns:
        fig.add_trace(go.Bar(
            name="Segmented XGBoost",
            x=df["prefecture"],
            y=df["segmented_rmse"],
            marker_color=CLR_ACCENT,
            opacity=0.75,
            hovertemplate="%{x}<br>Segmented RMSE: %{y:.4f}<extra></extra>",
        ))

    fig.update_layout(
        **BASE_LAYOUT,
        barmode="group",
        showlegend=True,
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.8)"),
        height=420,
        xaxis=dict(showgrid=False, tickangle=-60, tickfont=dict(size=9)),
        yaxis=dict(showgrid=True, gridcolor="rgba(0,0,0,0.05)", title="RMSE (log scale)"),
    )
    return fig
