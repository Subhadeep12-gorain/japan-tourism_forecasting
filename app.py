"""Main Streamlit app — Japan Tourism Prediction Dashboard (3-page layout)."""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

st.set_page_config(
    page_title="Japan Tourism Intelligence",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)

from utils.loader import (
    load_data, load_reg_model, load_pass1_model,
    load_reg_feature_cols, load_pass1_feature_cols,
    load_pref_month_mean_reg, load_pref_month_std_reg,
    load_pref_month_mean_raw, load_smear_factor,
    load_prefecture_thresholds, load_reg_metrics,
    get_prefecture_list,
)
from utils.feature_eng import build_reg_row, forecast_month
from utils.inference import predict_regression, classify_peak, shap_reg, compute_reg_delta
from utils.plots import (
    sparkline_chart, full_timeseries_chart, seasonality_heatmap,
    feature_importance_chart, prefecture_comparison_chart,
    monthly_avg_bar_chart,
)

# Load stylesheet
CSS_PATH = Path(__file__).parent / "assets" / "style.css"
with open(CSS_PATH) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

if "page" not in st.session_state:
    st.session_state["page"] = "Overview"

PAGES = ["Overview", "Features", "Prediction"]

MONTH_NAMES = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}
MONTH_INDEX = {v: k for k, v in MONTH_NAMES.items()}


# ---------------------------------------------------------------------------
# Navbar
# ---------------------------------------------------------------------------
def render_navbar():
    with st.container():
        nav_cols = st.columns([3, 1, 1, 1])
        with nav_cols[0]:
            st.markdown(
                '<div style="font-size:1.4rem;font-weight:700;color:#1E3A8A;padding-top:8px;">'
                'Japan Tourism Intelligence'
                '<span style="font-weight:400;color:#475569;font-size:1rem;margin-left:10px;">'
                'ML Prediction System</span></div>',
                unsafe_allow_html=True,
            )

        for i, page in enumerate(PAGES):
            with nav_cols[i + 1]:
                if st.button(page, key=f"nav_{page}", use_container_width=True):
                    st.session_state["page"] = page
                    st.rerun()

        st.markdown(
            "<hr style='margin:0;border:none;border-top:1px solid rgba(14,165,233,0.15);'>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page 1 — Overview
# ---------------------------------------------------------------------------
def render_overview():
    st.markdown("""
    <div style="padding:2.5rem 0 0.5rem 0;">
      <div class="section-title">Japan Tourism Intelligence System</div>
      <div class="section-subtitle">
        Prefecture-level visitor volume forecasting and peak-season detection —
        47 prefectures, 2008–2026, CatBoost regression.
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Metric cards
    metrics = load_reg_metrics()
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (f"{metrics.get('rmse_actual', 0):,.0f}", "Test RMSE", "Actual visitors, 2025–2026"),
        (f"{metrics.get('mae_actual', 0):,.0f}", "Test MAE", "Actual visitors, 2025–2026"),
        ("47", "Prefectures", "Full national coverage"),
        ("2008–2026", "Data Range", "18 years, monthly"),
    ]
    for col, (val, label, sub) in zip([c1, c2, c3, c4], cards):
        with col:
            st.markdown(f"""
            <div class="achievement-card">
              <div class="achievement-value">{val}</div>
              <div class="achievement-label">{label}</div>
              <div class="achievement-sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)

    # Pipeline visualisation
    st.markdown("#### ML Pipeline")
    steps = [
        "Data Collection", "Weather Merge", "Feature Engineering",
        "CatBoost Regression", "Threshold-Based\nPeak Detection", "Dashboard",
    ]
    col_widths = []
    for i in range(len(steps)):
        col_widths.append(3)
        if i < len(steps) - 1:
            col_widths.append(1)
    cols = st.columns(col_widths)
    for i, step in enumerate(steps):
        with cols[i * 2]:
            st.markdown(
                f'<div class="pipeline-step">{step}</div>',
                unsafe_allow_html=True,
            )
        if i < len(steps) - 1:
            with cols[i * 2 + 1]:
                st.markdown(
                    '<div style="display:flex;align-items:center;justify-content:center;'
                    'height:52px;color:#38BDF8;font-size:1.2rem;font-weight:300;">→</div>',
                    unsafe_allow_html=True,
                )

    st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)

    # Dataset summary
    st.markdown("#### Dataset Summary")
    df = load_data()
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.metric("Total Records", f"{len(df):,}")
    with d2:
        st.metric("Date Range", f"{df['year'].min()} – {df['year'].max()}")
    with d3:
        st.metric("Prefectures", f"{df['prefecture'].nunique()}")
    with d4:
        st.metric("Model", "CatBoost")

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    # Key findings
    st.markdown("#### Key Findings")
    ins1, ins2, ins3 = st.columns(3)
    with ins1:
        st.info("**Autoregressive lags dominate** — lag_1 and pref_month_enc together explain roughly 40% of the model's predictions.")
    with ins2:
        st.info("**Leakage-audited** — multiple data leakage sources were found and fixed across feature engineering and cross-validation before this model was finalized.")
    with ins3:
        st.info("**Peak detection via threshold** — peak/no-peak comes directly from the forecast against each prefecture's own historical 70th-percentile demand, not a separate model.")


# ---------------------------------------------------------------------------
# Page 2 — Features (model internals + data explorer)
# ---------------------------------------------------------------------------
def render_features():
    st.markdown("""
    <div style="padding:2.5rem 0 0.5rem 0;">
      <div class="section-title">Features</div>
      <div class="section-subtitle">
        Model internals and interactive historical data exploration.
      </div>
    </div>
    """, unsafe_allow_html=True)

    reg_model    = load_reg_model()
    reg_features = load_reg_feature_cols()

    st.markdown("#### Feature Importance — CatBoost Regressor")
    fig_reg = feature_importance_chart(reg_model, reg_features, title="Regression — CatBoost", color="#EA580C")
    st.plotly_chart(fig_reg, use_container_width=True, config={"displayModeBar": False})

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    st.markdown("#### Model Metrics")
    metrics = load_reg_metrics()
    metrics_df = pd.DataFrame({
        "Metric": ["Test RMSE (actual visitors)", "Test MAE (actual visitors)"],
        "Value": [
            f"{metrics.get('rmse_actual', 0):,.0f}",
            f"{metrics.get('mae_actual', 0):,.0f}",
        ],
    })
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # Historical data explorer
    st.markdown("#### Explore Historical Data")
    df = load_data()
    prefectures = get_prefecture_list()
    prefecture = st.selectbox("Select Prefecture", prefectures, key="explorer_pref")
    pref_df = df[df["prefecture"] == prefecture]

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.metric("Mean Stays / Month", f"{pref_df['overnight_stays'].mean():,.0f}")
    with s2:
        st.metric("Peak Month (ever)", f"{pref_df['overnight_stays'].max():,.0f}")
    with s3:
        thresholds = load_prefecture_thresholds()
        st.metric("Peak Threshold (70th pct)", f"{thresholds.get(prefecture, 0):,.0f}")
    with s4:
        st.metric("Std Dev", f"{pref_df['overnight_stays'].std():,.0f}")

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    st.markdown(f"#### Monthly Overnight Stays — {prefecture} (2008–2026)")
    fig_ts = full_timeseries_chart(df, prefecture)
    st.plotly_chart(fig_ts, use_container_width=True, config={"displayModeBar": False})

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    h1, h2 = st.columns([2, 1])
    with h1:
        st.markdown(f"#### Seasonality Heatmap — {prefecture}")
        fig_heat = seasonality_heatmap(df, prefecture)
        st.plotly_chart(fig_heat, use_container_width=True, config={"displayModeBar": False})

    with h2:
        st.markdown("#### Top 10 Peak Months")
        top10 = pref_df[["year", "month", "overnight_stays"]].nlargest(10, "overnight_stays")
        top10 = top10.assign(
            month=top10["month"].map(MONTH_NAMES),
            overnight_stays=top10["overnight_stays"].apply("{:,.0f}".format),
        )
        top10.columns = ["Year", "Month", "Overnight Stays"]
        st.dataframe(top10, use_container_width=True, hide_index=True)

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        st.markdown("**Monthly Average Stays**")
        fig_monthly = monthly_avg_bar_chart(pref_df)
        st.plotly_chart(fig_monthly, use_container_width=True, config={"displayModeBar": False})

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    st.markdown("#### Cross-Prefecture Comparison — Mean Overnight Stays")
    st.markdown(
        f"<div style='font-size:0.8rem;color:#64748B;margin-bottom:0.5rem'>"
        f"<span style='color:#1E3A8A;font-weight:700'>{prefecture}</span> highlighted in dark blue.</div>",
        unsafe_allow_html=True,
    )
    fig_comp = prefecture_comparison_chart(df, prefecture)
    st.plotly_chart(fig_comp, use_container_width=True, config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Page 3 — Prediction Engine
# ---------------------------------------------------------------------------
def render_prediction():
    st.markdown("""
    <div style="padding:2.5rem 0 0.5rem 0;">
      <div class="section-title">Prediction Engine</div>
      <div class="section-subtitle">
        Select a prefecture, year, and month to forecast overnight stays and check peak status.
      </div>
    </div>
    """, unsafe_allow_html=True)

    prefectures = get_prefecture_list()
    inp1, inp2, inp3, inp4 = st.columns([3, 1.5, 2, 1.5])
    with inp1:
        prefecture = st.selectbox("Prefecture", prefectures, key="pred_pref")
    with inp2:
        year = st.selectbox("Year", [2026], key="pred_year")
    with inp3:
        # Only allow June → current calendar month for 2026
        if year == 2026:
            _cur = datetime.now().month
            valid_months = {k: v for k, v in MONTH_NAMES.items() if 6 <= k <= _cur}
        else:
            valid_months = MONTH_NAMES

        cached = st.session_state.get("pred_month")
        month_options = list(valid_months.values())
        default_idx = month_options.index(cached) if cached in month_options else 0
        month_name = st.selectbox("Month", month_options, index=default_idx, key="pred_month")
    with inp4:
        st.markdown("<div style='padding-top:1.75rem'>", unsafe_allow_html=True)
        predict_clicked = st.button("Run Prediction", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    month = MONTH_INDEX[month_name]

    if not predict_clicked:
        st.markdown(
            "<div style='text-align:center;color:#475569;padding:3rem 0;font-size:0.9rem'>"
            "Select inputs above and click Run Prediction to see results."
            "</div>",
            unsafe_allow_html=True,
        )
        return

    # Load all model artifacts
    df                    = load_data()
    reg_model             = load_reg_model()
    pass1_model           = load_pass1_model()
    reg_features          = load_reg_feature_cols()
    pass1_features        = load_pass1_feature_cols()
    pref_month_mean_reg   = load_pref_month_mean_reg()
    pref_month_std_reg    = load_pref_month_std_reg()
    pref_month_mean_raw   = load_pref_month_mean_raw()
    smear_factor          = load_smear_factor()
    prefecture_thresholds = load_prefecture_thresholds()

    with st.spinner("Computing features and running inference..."):
        predicted_stays, months_ahead, reg_err = forecast_month(
            df, prefecture, year, month,
            pref_month_mean_reg, pref_month_std_reg,
            pass1_model, pass1_features, reg_features,
            reg_model, smear_factor,
        )

    if reg_err:
        st.warning(f"Regression: {reg_err}")
        return

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown(
        f"<div style='font-size:0.9rem;color:#64748B;margin-bottom:1.25rem'>"
        f"Results for <strong>{prefecture}</strong> — <strong>{month_name} {year}</strong>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if months_ahead == 2:
        st.warning(
            "⚠️ This forecast is 2 months beyond your latest real data — accuracy drops meaningfully "
            "at this horizon. Treat as directional, not precise."
        )

    peak_label, threshold = classify_peak(predicted_stays, prefecture, prefecture_thresholds)
    css_class = "result-peak" if peak_label == "PEAK" else "result-no-peak"

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="result-label" style="margin-bottom:0.5rem">Visitor Volume Forecast</div>', unsafe_allow_html=True)
        delta = compute_reg_delta(predicted_stays, prefecture, month, pref_month_mean_raw)
        delta_str = f"{delta:+.1f}% vs historical avg" if delta is not None else None
        st.metric(label="Predicted Overnight Stays", value=f"{predicted_stays:,.0f}", delta=delta_str)

        metrics = load_reg_metrics()
        st.markdown(
            f"<div style='font-size:0.8rem;color:#475569;margin-top:0.25rem'>"
            f"Typical model error: ~±{metrics.get('mae_actual', 0):,.0f} stays (test MAE, actual visitors)"
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            "<div style='margin-top:1.25rem;font-size:0.8rem;font-weight:600;"
            "color:#64748B;text-transform:uppercase;letter-spacing:0.05em;"
            "margin-bottom:0.5rem'>Feature Contributions</div>",
            unsafe_allow_html=True,
        )

        row_for_shap = None
        if months_ahead <= 1:
            row_for_shap, _ = build_reg_row(
                df, prefecture, year, month,
                pref_month_mean_reg, pref_month_std_reg,
                pass1_model, pass1_features, reg_features,
            )
        if row_for_shap is not None:
            shap_df = shap_reg(reg_model, row_for_shap, reg_features)
            for _, row_s in shap_df.iterrows():
                dir_class = "shap-up" if row_s["direction"] == "↑" else "shap-down"
                st.markdown(f"""
                <div class="shap-row">
                  <span class="shap-feature">{row_s['feature']}</span>
                  <span><span class="{dir_class}">{row_s['direction']}</span>
                  <span class="shap-val">&nbsp;{row_s['shap_value']:+.3f}</span></span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.caption("Feature contributions not shown for 2-month-ahead forecasts (built from a synthetic intermediate row).")

    with col_b:
        st.markdown('<div class="result-label" style="margin-bottom:0.5rem">Peak Classification</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="{css_class}">{peak_label}</div>', unsafe_allow_html=True)
        st.metric(label="Prefecture's 70th-Percentile Threshold", value=f"{threshold:,.0f}")

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown(
        f"<div style='font-size:0.875rem;font-weight:600;color:#1E3A8A;margin-bottom:0.5rem'>"
        f"Historical Trend — {prefecture}</div>",
        unsafe_allow_html=True,
    )
    fig = sparkline_chart(df, prefecture, year, month, predicted_stays)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
render_navbar()

page = st.session_state["page"]
if page == "Overview":
    render_overview()
elif page == "Features":
    render_features()
elif page == "Prediction":
    render_prediction()
