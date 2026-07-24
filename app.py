"""
app.py — Japan Tourism Prediction Dashboard
─────────────────────────────────────────────────────────────────────────────
A 4-section single-page Streamlit app with Apple Liquid Glass navbar.

Sections:
  1. Overview       — Project accomplishments, model stats, pipeline
  2. Prediction     — Classify peak + forecast visitor volume + SHAP + sparkline
  3. Intelligence   — Feature importance, model comparisons, ROC, RMSE
  4. Data Explorer  — Browse prefecture time-series, heatmap, seasonality

Design: UI/UX Pro Max — Liquid Glass + Travel/Tourism palette
"""

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
from pathlib import Path

# ── Streamlit page config (must be first) ─────────────────────────────────────
st.set_page_config(
    page_title="Japan Tourism Intelligence",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Local utils ────────────────────────────────────────────────────────────────
from utils.loader import (
    load_data, load_clf_model, load_clf_feature_cols,
    load_pref_month_mean, load_pref_month_std,
    load_clf_threshold, load_reg_model,
    load_reg_feature_cols, load_pref_code_map,
    load_reg_comparison, load_reg_metrics,
    get_prefecture_list,
)
from utils.feature_eng import build_clf_row, build_reg_row
from utils.inference import (
    predict_classification, predict_regression,
    shap_clf, shap_reg, compute_reg_delta,
)
from utils.plots import (
    sparkline_chart, full_timeseries_chart, seasonality_heatmap,
    feature_importance_chart, prefecture_comparison_chart,
    rmse_comparison_chart,
)

# ── Load CSS ───────────────────────────────────────────────────────────────────
CSS_PATH = Path(__file__).parent / "assets" / "style.css"
with open(CSS_PATH) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Session state defaults ─────────────────────────────────────────────────────
if "page" not in st.session_state:
    st.session_state["page"] = "Overview"

PAGES = ["Overview", "Prediction", "Intelligence", "Data Explorer"]

MONTH_NAMES = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}
MONTH_INDEX = {v: k for k, v in MONTH_NAMES.items()}


# --- Shared Constants ---
CLF_METRICS_DF = pd.DataFrame({
    "Model":     ["Logistic Regression", "Random Forest", "XGBoost"],
    "AUC":       [0.9622, 0.9850, 0.9885],
    "F1":        [0.9195, 0.9526, 0.9579],
    "Precision": [0.9412, 0.9522, 0.9430],
    "Recall":    [0.8988, 0.9531, 0.9733],
    "Threshold": [0.8053, 0.4100, 0.2920],
})

def get_reg_metrics_df():
    rm = load_reg_metrics()
    return pd.DataFrame({
        "Model": ["XGBoost (Pooled)", "CatBoost", "SARIMA"],
        "RMSE (log)": [round(rm.get("rmse_xgb", 0.0956), 4), round(rm.get("rmse_cat", 0.1040), 4), round(rm.get("rmse_sarima", 0.2194), 4)],
        "Notes": ["Primary model", "Competitor", "Classical baseline"]
    })

# --- Navbar ---
def render_navbar():
    with st.container():
        nav_cols = st.columns([3, 1, 1, 1, 1])
        with nav_cols[0]:
            st.markdown(
                '<div style="font-size:1rem;font-weight:700;color:#1E3A8A;padding-top:8px;">'
                'Japan Tourism Intelligence'
                '<span style="font-weight:400;color:#475569;font-size:0.85rem;margin-left:10px;">'
                'ML Prediction System</span></div>',
                unsafe_allow_html=True,
            )

        for i, page in enumerate(PAGES):
            with nav_cols[i + 1]:
                is_active = st.session_state["page"] == page
                if st.button(
                    page,
                    key=f"nav_{page}",
                    use_container_width=True,
                ):
                    st.session_state["page"] = page
                    st.rerun()

        st.markdown(
            "<hr style='margin:0;border:none;border-top:1px solid rgba(14,165,233,0.15);'>",
            unsafe_allow_html=True,
        )


# --- Section 1: Overview ---
def render_overview():
    st.markdown("""
    <div style="padding:2.5rem 0 0.5rem 0;">
      <div class="section-title">Japan Tourism Intelligence System</div>
      <div class="section-subtitle">
        Prefecture-level peak detection and visitor volume forecasting —
        47 prefectures, 2007–2025, dual XGBoost models.
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Achievement cards ──────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("0.9885", "AUC Score", "XGBoost Classifier"),
        ("0.9579", "F1 Score",  "At threshold 0.292"),
        ("0.0956", "RMSE (log)", "XGBoost Regressor"),
        ("47", "Prefectures", "2007 – 2025 dataset"),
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

    # ── Pipeline ───────────────────────────────────────────────────────────────
    st.markdown("#### ML Pipeline")
    steps = [
        "Data Collection", "Weather Merge", "Feature Engineering",
        "Peak Classification", "Visitor Regression", "Dashboard"
    ]
    cols = st.columns(len(steps) * 2 - 1)
    for i, step in enumerate(steps):
        with cols[i * 2]:
            st.markdown(f'<div class="pipeline-step">{step}</div>', unsafe_allow_html=True)
        if i < len(steps) - 1:
            with cols[i * 2 + 1]:
                st.markdown(
                    '<div style="text-align:center;color:#475569;padding-top:6px;font-size:1.1rem">→</div>',
                    unsafe_allow_html=True
                )

    st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)

    # ── Model comparison tables ────────────────────────────────────────────────
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("#### Classification Model Comparison")
        st.dataframe(CLF_METRICS_DF.style.highlight_max(
            subset=["AUC", "F1", "Recall"],
            color="rgba(14,165,233,0.15)"
        ), use_container_width=True, hide_index=True)

    with col_r:
        st.markdown("#### Regression Model Comparison")
        reg_df = get_reg_metrics_df()[["Model", "RMSE (log)"]]
        st.dataframe(reg_df.style.highlight_min(
            subset=["RMSE (log)"],
            color="rgba(14,165,233,0.15)"
        ), use_container_width=True, hide_index=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # ── Data summary ───────────────────────────────────────────────────────────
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
        st.metric("Peak Accuracy", "97.9% beat baseline")

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    # ── Key insights ───────────────────────────────────────────────────────────
    st.markdown("#### Key Findings")
    ins1, ins2, ins3 = st.columns(3)
    with ins1:
        st.info("**Lag features dominate** — lag_1 and roll_mean_3 together explain over 87% of XGBoost regressor importance.")
    with ins2:
        st.info("**Pooled beats segmented** — Cross-prefecture shared learning outperforms per-prefecture models in 44 of 47 prefectures.")
    with ins3:
        st.info("**Post-COVID surge** — Test set shows 64.2% peak rate vs 30% in training, reflecting revenge tourism 2023–2025.")


# --- Section 2: Prediction Engine ---
def render_prediction():
    st.markdown("""
    <div style="padding:2.5rem 0 0.5rem 0;">
      <div class="section-title">Prediction Engine</div>
      <div class="section-subtitle">
        Select a prefecture, year, and month to get the peak classification
        and forecast overnight stays.
      </div>
    </div>
    """, unsafe_allow_html=True)

    prefectures = get_prefecture_list()

    # ── Input row ──────────────────────────────────────────────────────────────
    inp1, inp2, inp3, inp4 = st.columns([3, 1.5, 2, 1.5])
    with inp1:
        prefecture = st.selectbox("Prefecture", prefectures, key="pred_pref")
    with inp2:
        year = st.selectbox("Year", [2023, 2024, 2025], key="pred_year")
    with inp3:
        month_name = st.selectbox(
            "Month",
            list(MONTH_NAMES.values()),
            key="pred_month"
        )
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
            unsafe_allow_html=True
        )
        return

    # ── Load artifacts ─────────────────────────────────────────────────────────
    df              = load_data()
    clf_model       = load_clf_model()
    clf_features    = load_clf_feature_cols()
    pref_month_mean = load_pref_month_mean()
    pref_month_std  = load_pref_month_std()
    clf_threshold   = load_clf_threshold()
    reg_model       = load_reg_model()
    reg_features    = load_reg_feature_cols()
    pref_code_map   = load_pref_code_map()

    # ── Build feature rows ─────────────────────────────────────────────────────
    with st.spinner("Computing features and running inference..."):
        clf_row, clf_err = build_clf_row(
            df, prefecture, year, month, pref_month_mean, pref_month_std
        )
        reg_row, reg_err = build_reg_row(
            df, prefecture, year, month, pref_code_map
        )

    # Handle data-not-available errors
    if clf_err:
        st.warning(f"Classification: {clf_err}")
    if reg_err:
        st.warning(f"Regression: {reg_err}")
    if clf_err and reg_err:
        return

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown(
        f"<div style='font-size:0.9rem;color:#64748B;margin-bottom:1.25rem'>"
        f"Results for <strong>{prefecture}</strong> — "
        f"<strong>{month_name} {year}</strong>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # ── Results columns ────────────────────────────────────────────────────────
    col_clf, col_reg = st.columns(2)

    # Left — Classification
    with col_clf:
        if clf_row is not None:
            # Reorder columns to match training
            clf_row = clf_row[clf_features]
            label, prob = predict_classification(clf_model, clf_row, clf_threshold)
            css_class  = "result-peak" if label == "PEAK" else "result-no-peak"

            st.markdown(f"""
            <div style="margin-bottom:0.5rem">
              <div class="result-label">Peak Classification</div>
              <div class="{css_class}">{label}</div>
            </div>
            """, unsafe_allow_html=True)

            st.metric(
                label="Peak Probability",
                value=f"{prob * 100:.1f}%",
                delta=f"Threshold: {clf_threshold:.3f}",
            )
            st.progress(min(prob, 1.0))

            st.markdown(
                "<div style='margin-top:1.25rem;font-size:0.8rem;font-weight:600;"
                "color:#64748B;text-transform:uppercase;letter-spacing:0.05em;"
                "margin-bottom:0.5rem'>Feature Contributions</div>",
                unsafe_allow_html=True,
            )
            shap_df = shap_clf(clf_model, clf_row, clf_features)
            for _, row_s in shap_df.iterrows():
                dir_class = "shap-up" if row_s["direction"] == "↑" else "shap-down"
                st.markdown(f"""
                <div class="shap-row">
                  <span class="shap-feature">{row_s['feature']}</span>
                  <span>
                    <span class="{dir_class}">{row_s['direction']}</span>
                    <span class="shap-val">&nbsp;{row_s['shap_value']:+.3f}</span>
                  </span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.warning("Classification result unavailable.")

    # Right — Regression
    with col_reg:
        if reg_row is not None:
            # Reorder columns to match training
            reg_row = reg_row[reg_features]
            predicted_stays = predict_regression(reg_model, reg_row)
            delta = compute_reg_delta(predicted_stays, prefecture, month, pref_month_mean)

            st.markdown(
                '<div class="result-label" style="margin-bottom:0.5rem">Visitor Volume Forecast</div>',
                unsafe_allow_html=True,
            )
            delta_str = f"{delta:+.1f}% vs historical avg" if delta is not None else None
            st.metric(
                label="Predicted Overnight Stays",
                value=f"{predicted_stays:,.0f}",
                delta=delta_str,
            )

            rmse_log   = 0.0956
            rmse_stays = int(np.expm1(rmse_log) * 1000)
            st.markdown(
                f"<div style='font-size:0.8rem;color:#475569;margin-top:0.25rem'>"
                f"Typical model error: ~±{rmse_stays:,} stays (log RMSE {rmse_log})"
                f"</div>",
                unsafe_allow_html=True,
            )

            st.markdown(
                "<div style='margin-top:1.25rem;font-size:0.8rem;font-weight:600;"
                "color:#64748B;text-transform:uppercase;letter-spacing:0.05em;"
                "margin-bottom:0.5rem'>Feature Contributions</div>",
                unsafe_allow_html=True,
            )
            shap_df = shap_reg(reg_model, reg_row, reg_features)
            for _, row_s in shap_df.iterrows():
                dir_class = "shap-up" if row_s["direction"] == "↑" else "shap-down"
                st.markdown(f"""
                <div class="shap-row">
                  <span class="shap-feature">{row_s['feature']}</span>
                  <span>
                    <span class="{dir_class}">{row_s['direction']}</span>
                    <span class="shap-val">&nbsp;{row_s['shap_value']:+.3f}</span>
                  </span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.warning("Regression result unavailable.")

    # ── Sparkline ──────────────────────────────────────────────────────────────
    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown(
        f"<div style='font-size:0.875rem;font-weight:600;color:#1E3A8A;margin-bottom:0.5rem'>"
        f"Historical Trend — {prefecture}</div>",
        unsafe_allow_html=True,
    )
    pred_stays = predicted_stays if reg_row is not None else None
    fig = sparkline_chart(load_data(), prefecture, year, month, pred_stays)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# --- Section 3: Model Intelligence ---
def render_intelligence():
    st.markdown("""
    <div style="padding:2.5rem 0 0.5rem 0;">
      <div class="section-title">Model Intelligence</div>
      <div class="section-subtitle">
        Feature importance, model comparison, and RMSE analysis across prefectures.
      </div>
    </div>
    """, unsafe_allow_html=True)

    clf_model    = load_clf_model()
    clf_features = load_clf_feature_cols()
    reg_model    = load_reg_model()
    reg_features = load_reg_feature_cols()

    # ── Feature importance side by side ────────────────────────────────────────
    st.markdown("#### Feature Importance")
    fi1, fi2 = st.columns(2)
    with fi1:
        fig_clf = feature_importance_chart(
            clf_model, clf_features,
            title="Classification — XGBoost",
            color="#0EA5E9",
        )
        st.plotly_chart(fig_clf, use_container_width=True,
                        config={"displayModeBar": False})
    with fi2:
        fig_reg = feature_importance_chart(
            reg_model, reg_features,
            title="Regression — XGBoost",
            color="#EA580C",
        )
        st.plotly_chart(fig_reg, use_container_width=True,
                        config={"displayModeBar": False})

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # ── Model comparison tables ────────────────────────────────────────────────
    st.markdown("#### Classification Model Metrics")
    st.dataframe(CLF_METRICS_DF, use_container_width=True, hide_index=True)

    st.markdown("#### Regression Model Metrics")
    st.dataframe(get_reg_metrics_df(), use_container_width=True, hide_index=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # ── Pooled vs Segmented RMSE ───────────────────────────────────────────────
    st.markdown("#### Pooled vs Segmented XGBoost — Per-Prefecture RMSE")
    try:
        comparison_df = load_reg_comparison()
        fig_rmse = rmse_comparison_chart(comparison_df)
        st.plotly_chart(fig_rmse, use_container_width=True,
                        config={"displayModeBar": False})

        wins = int(comparison_df.get("pooled_wins", pd.Series()).sum()) if "pooled_wins" in comparison_df.columns else load_reg_metrics().get("pooled_wins", 44)
        st.markdown(
            f"<div style='font-size:0.875rem;color:#64748B;margin-top:0.5rem'>"
            f"Pooled model outperforms segmented in <strong>{wins}/47 prefectures</strong>.</div>",
            unsafe_allow_html=True,
        )
    except Exception as e:
        st.warning(f"Could not load comparison data: {e}")


# --- Section 4: Data Explorer ---
def render_data_explorer():
    st.markdown("""
    <div style="padding:2.5rem 0 0.5rem 0;">
      <div class="section-title">Data Explorer</div>
      <div class="section-subtitle">
        Browse historical overnight stays, seasonal patterns, and prefecture rankings.
      </div>
    </div>
    """, unsafe_allow_html=True)

    df          = load_data()
    prefectures = get_prefecture_list()
    pref_month_mean = load_pref_month_mean()
    pref_month_std  = load_pref_month_std()

    prefecture = st.selectbox("Select Prefecture", prefectures, key="explorer_pref")

    pref_df = df[df["prefecture"] == prefecture]

    # ── Stats row ──────────────────────────────────────────────────────────────
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.metric("Mean Stays / Month", f"{pref_df['overnight_stays'].mean():,.0f}")
    with s2:
        st.metric("Peak Month (ever)", f"{pref_df['overnight_stays'].max():,.0f}")
    with s3:
        # 70th pct threshold from trained data
        from utils.loader import load_prefecture_thresholds
        thresholds = load_prefecture_thresholds()
        thresh_val = thresholds.get(prefecture, 0)
        st.metric("Peak Threshold (70th pct)", f"{thresh_val:,.0f}")
    with s4:
        st.metric("Std Dev", f"{pref_df['overnight_stays'].std():,.0f}")

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    # ── Full time-series ───────────────────────────────────────────────────────
    st.markdown(f"#### Monthly Overnight Stays — {prefecture} (2007–2025)")
    fig_ts = full_timeseries_chart(df, prefecture)
    st.plotly_chart(fig_ts, use_container_width=True, config={"displayModeBar": False})

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # ── Heatmap + Top 10 side by side ─────────────────────────────────────────
    h1, h2 = st.columns([2, 1])

    with h1:
        st.markdown(f"#### Seasonality Heatmap — {prefecture}")
        fig_heat = seasonality_heatmap(df, prefecture)
        st.plotly_chart(fig_heat, use_container_width=True,
                        config={"displayModeBar": False})

    with h2:
        st.markdown("#### Top 10 Peak Months")
        top10 = pref_df[["year", "month", "overnight_stays"]].nlargest(10, "overnight_stays")
        top10 = top10.assign(month=top10["month"].map(MONTH_NAMES), overnight_stays=top10["overnight_stays"].apply("{:,.0f}".format))
        top10.columns = ["Year", "Month", "Overnight Stays"]
        st.dataframe(top10, use_container_width=True, hide_index=True)

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        # Historical avg for this prefecture across months
        st.markdown("**Monthly Average Stays**")
        monthly_avg = pref_df.groupby("month")["overnight_stays"].mean()
        monthly_avg.index = [MONTH_NAMES[m] for m in monthly_avg.index]
        st.bar_chart(monthly_avg, height=200, color="#0EA5E9")

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # ── Cross-prefecture comparison ────────────────────────────────────────────
    st.markdown("#### Cross-Prefecture Comparison — Mean Overnight Stays")
    st.markdown(
        f"<div style='font-size:0.8rem;color:#64748B;margin-bottom:0.5rem'>"
        f"<span style='color:#1E3A8A;font-weight:700'>{prefecture}</span> highlighted in dark blue.</div>",
        unsafe_allow_html=True,
    )
    fig_comp = prefecture_comparison_chart(df, prefecture)
    st.plotly_chart(fig_comp, use_container_width=True, config={"displayModeBar": False})


# --- Main Router ---
render_navbar()

page = st.session_state["page"]
if page == "Overview":
    render_overview()
elif page == "Prediction":
    render_prediction()
elif page == "Intelligence":
    render_intelligence()
elif page == "Data Explorer":
    render_data_explorer()
