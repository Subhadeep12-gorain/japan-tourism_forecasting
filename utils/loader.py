"""Cached data and model loading for the Tourism Dashboard."""

import streamlit as st
import joblib
import pandas as pd
from pathlib import Path
from catboost import CatBoostRegressor

BASE     = Path(__file__).parent.parent
DATA_DIR = BASE / "data"
REG_DIR  = BASE / "saved_models"


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    csv_2026 = DATA_DIR / "final_tourism_weather_2007_2026.csv"
    csv_2025 = DATA_DIR / "final_tourism_weather_2007_2025.csv"
    path = csv_2026 if csv_2026.exists() else csv_2025
    df = pd.read_csv(path)
    return df.sort_values(["prefecture", "year", "month"]).reset_index(drop=True)


@st.cache_resource(show_spinner=False)
def load_reg_model():
    model = CatBoostRegressor()
    model.load_model(str(REG_DIR / "catboost_final.cbm"))
    return model


@st.cache_resource(show_spinner=False)
def load_pass1_model():
    model = CatBoostRegressor()
    model.load_model(str(REG_DIR / "catboost_pass1.cbm"))
    return model


@st.cache_data(show_spinner=False)
def load_reg_feature_cols() -> list:
    """Returns feature list from the model itself (ground truth)."""
    return list(load_reg_model().feature_names_)


@st.cache_data(show_spinner=False)
def load_pass1_feature_cols() -> list:
    return list(load_pass1_model().feature_names_)


@st.cache_data(show_spinner=False)
def load_pref_month_mean_reg() -> dict:
    return joblib.load(REG_DIR / "pref_month_mean_reg.pkl")


@st.cache_data(show_spinner=False)
def load_pref_month_std_reg() -> dict:
    return joblib.load(REG_DIR / "pref_month_std_reg.pkl")


@st.cache_data(show_spinner=False)
def load_pref_month_mean_raw() -> dict:
    return joblib.load(REG_DIR / "pref_month_mean_raw.pkl")


@st.cache_data(show_spinner=False)
def load_smear_factor() -> float:
    return joblib.load(REG_DIR / "smear_factor_cb.pkl")


@st.cache_data(show_spinner=False)
def load_prefecture_thresholds() -> dict:
    return joblib.load(REG_DIR / "prefecture_thresholds_70pct.pkl")


@st.cache_data(show_spinner=False)
def load_reg_metrics() -> dict:
    return joblib.load(REG_DIR / "model_metrics.pkl")


@st.cache_data(show_spinner=False)
def get_prefecture_list() -> list:
    return sorted(load_data()["prefecture"].unique().tolist())
