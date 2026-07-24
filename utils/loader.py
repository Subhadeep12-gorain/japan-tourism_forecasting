"""
loader.py — Cached artifact and data loading for the Tourism Dashboard.

All heavy objects (models, dicts, DataFrames) are loaded once at startup
via Streamlit's caching decorators and reused across reruns.
"""

import streamlit as st
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

# ─── Base paths ────────────────────────────────────────────────────────────────
BASE       = Path(__file__).parent.parent          # dashboard/
DATA_DIR   = BASE / "data"                         # dashboard/data/
CLF_DIR    = BASE / "saved_models" / "Classification"
REG_DIR    = BASE / "saved_models" / "Regression"


# ─── Data ──────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    """Load and pre-sort the main tourism dataset."""
    df = pd.read_csv(DATA_DIR / "final_tourism_weather_2007_2025.csv")
    df = df.sort_values(["prefecture", "year", "month"]).reset_index(drop=True)
    return df


# ─── Classification artifacts ──────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_clf_model():
    """Load the XGBoost Classifier."""
    return joblib.load(CLF_DIR / "peak_classifier_xgb.pkl")


@st.cache_data(show_spinner=False)
def load_clf_feature_cols() -> list:
    """Load the ordered feature column list for the classifier (16 features)."""
    return joblib.load(CLF_DIR / "peak_features.pkl")


@st.cache_data(show_spinner=False)
def load_pref_month_mean() -> dict:
    """Load dict: {(prefecture, month): mean_overnight_stays}."""
    return joblib.load(CLF_DIR / "pref_month_mean.pkl")


@st.cache_data(show_spinner=False)
def load_pref_month_std() -> dict:
    """Load dict: {(prefecture, month): std_overnight_stays}."""
    return joblib.load(CLF_DIR / "pref_month_std.pkl")


@st.cache_data(show_spinner=False)
def load_prefecture_thresholds() -> dict:
    """Load 70th-percentile peak thresholds per prefecture."""
    return joblib.load(CLF_DIR / "prefecture_thresholds_70pct.pkl")


@st.cache_data(show_spinner=False)
def load_clf_threshold() -> float:
    """Load the global practical classification threshold (0.292)."""
    return joblib.load(CLF_DIR / "peak_threshold_global.pkl")


# ─── Regression artifacts ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_reg_model():
    """Load the XGBoost Regressor (pooled)."""
    return joblib.load(REG_DIR / "xgb_regressor.pkl")


@st.cache_data(show_spinner=False)
def load_reg_feature_cols() -> list:
    """Load the ordered feature column list for the regressor (11 features)."""
    return joblib.load(REG_DIR / "reg_feature_cols.pkl")


@st.cache_data(show_spinner=False)
def load_pref_code_map() -> dict:
    """Load dict: {prefecture_name: integer_code}."""
    return joblib.load(REG_DIR / "pref_code_map.pkl")


@st.cache_data(show_spinner=False)
def load_reg_comparison() -> pd.DataFrame:
    """Load segmented vs pooled RMSE comparison CSV."""
    return pd.read_csv(REG_DIR / "segmented_vs_pooled_comparison.csv", index_col=0)


@st.cache_data(show_spinner=False)
def load_reg_metrics() -> dict:
    """Load regression model metrics dict."""
    return joblib.load(REG_DIR / "model_metrics.pkl")


# ─── Prefecture list ───────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def get_prefecture_list() -> list:
    """Return sorted list of all 47 prefectures."""
    df = load_data()
    return sorted(df["prefecture"].unique().tolist())
