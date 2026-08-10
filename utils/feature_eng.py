"""Feature engineering for single-row CatBoost inference (26 features)."""

import numpy as np
import pandas as pd
from typing import Optional, Tuple
from utils.geo_constants import prefecture_geo, hub_map, haversine, TOKYO_LAT, TOKYO_LON, OSAKA_LAT, OSAKA_LON
from utils.inference import predict_regression


def get_preceding_row(
    df: pd.DataFrame, prefecture: str, year: int, month: int,
) -> Optional[pd.Series]:
    """Return the single row immediately before (prefecture, year, month)."""
    pref_df = df[df["prefecture"] == prefecture].copy()
    pref_df["date_num"] = pref_df["year"] * 100 + pref_df["month"]
    before = pref_df[pref_df["date_num"] < year * 100 + month].sort_values("date_num")
    return before.iloc[-1] if not before.empty else None


def get_lag_rows(
    df: pd.DataFrame, prefecture: str, year: int, month: int, max_lag: int = 12,
) -> pd.DataFrame:
    """Return up to `max_lag` rows before (prefecture, year, month), oldest first."""
    pref_df = df[df["prefecture"] == prefecture].copy()
    pref_df["date_num"] = pref_df["year"] * 100 + pref_df["month"]
    before = pref_df[pref_df["date_num"] < year * 100 + month].sort_values("date_num")
    return before.tail(max_lag)


def build_reg_row(
    df: pd.DataFrame,
    prefecture: str,
    year: int,
    month: int,
    pref_month_mean_reg: dict,
    pref_month_std_reg: dict,
    pass1_model,
    features_pass1: list,
    all_features: list,
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Build a single-row DataFrame matching the 26-feature CatBoost model.

    Two-pass architecture:
      Pass 1 (25 features) → seasonal baseline prediction
      Pass 2 (26 features) → adds seasonal_deviation = (pass1_pred - enc) / std

    Returns (row_df, None) on success or (None, error_msg) on failure.
    """
    lag_rows = get_lag_rows(df, prefecture, year, month, max_lag=12)
    if len(lag_rows) < 12:
        return None, (
            f"Insufficient historical data for {prefecture} {month}/{year}. "
            f"Need 12 prior months, found {len(lag_rows)}."
        )

    log_stays = np.log1p(lag_rows["overnight_stays"].values)
    last_row = lag_rows.iloc[-1]

    # Seasonal / calendar flags
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)

    # Hub spillover
    hub_pref = hub_map.get(prefecture, prefecture)
    hub_rows = get_lag_rows(df, hub_pref, year, month, max_lag=1)
    hub_lag_1 = np.log1p(hub_rows["overnight_stays"].values[-1]) if len(hub_rows) else log_stays[-1]

    # Geographic features
    geo = prefecture_geo[prefecture]
    dist_tokyo = haversine(geo["lat"], geo["lon"], TOKYO_LAT, TOKYO_LON)
    dist_osaka = haversine(geo["lat"], geo["lon"], OSAKA_LAT, OSAKA_LON)

    # Spatiotemporal encoding
    pref_month_enc = pref_month_mean_reg.get((prefecture, month), 0)
    prev_m = month - 1 if month > 1 else 12

    row = {
        "month_sin":      month_sin,
        "month_cos":      month_cos,
        "year_trend":     year - df["year"].min(),
        "temp_avg":       last_row["temp_avg"],
        "precip_sum":     last_row["precip_sum"],
        "cherry_blossom": int(month in [3, 4]),
        "golden_week":    int(month in [4, 5]),
        "obon":           int(month == 8),
        "covid_shock":    int(year in [2020, 2021]),
        "lag_1":          log_stays[-1],
        "lag_2":          log_stays[-2],
        "lag_6":          log_stays[-6],
        "lag_12":         log_stays[-12],
        "roll_3_mean":    log_stays[-3:].mean(),
        "hub_lag_1":      hub_lag_1,
        "lat":            geo["lat"],
        "lon":            geo["lon"],
        "coastal":        geo["coastal"],
        "snow_region":    geo["snow_region"],
        "intl_airport":   geo["intl_airport"],
        "dist_tokyo":     dist_tokyo,
        "dist_osaka":     dist_osaka,
        "pref_month_enc": pref_month_enc,
        "lag_12_detrend":  log_stays[-12] - pref_month_mean_reg.get((prefecture, month), 0),
        "lag_1_detrend":   log_stays[-1] - pref_month_mean_reg.get((prefecture, prev_m), 0),
        "seasonal_deviation": 0.0,  # placeholder, filled after pass 1
    }

    # Pass 1 → compute seasonal deviation
    X_pass1 = pd.DataFrame([row])[features_pass1]
    pred_pass1 = pass1_model.predict(X_pass1)[0]
    std = pref_month_std_reg.get((prefecture, month), 1) or 1e-6
    row["seasonal_deviation"] = (pred_pass1 - pref_month_enc) / std

    return pd.DataFrame([row])[all_features], None


def forecast_month(
    df: pd.DataFrame,
    prefecture: str,
    year: int,
    month: int,
    pref_month_mean_reg: dict,
    pref_month_std_reg: dict,
    pass1_model,
    features_pass1: list,
    all_features: list,
    reg_model,
    smear_factor: float,
):
    """
    Returns (predicted_stays, months_ahead, error).

    months_ahead 0-1 = anchored to real data; 2 = recursive (triggers UI warning).
    Maximum supported horizon: 2 months past latest real data.
    """
    pref_df = df[df["prefecture"] == prefecture]
    latest_num = (pref_df["year"] * 100 + pref_df["month"]).max()
    latest_year = int(latest_num // 100)
    latest_month = int(latest_num % 100)
    months_ahead = max((year - latest_year) * 12 + (month - latest_month), 0)

    if months_ahead > 2:
        return None, months_ahead, (
            f"{prefecture} {month}/{year} is {months_ahead} months beyond available data "
            f"— only up to 2 months ahead is supported."
        )

    # Direct prediction (anchored to real data)
    if months_ahead <= 1:
        row, err = build_reg_row(
            df, prefecture, year, month,
            pref_month_mean_reg, pref_month_std_reg,
            pass1_model, features_pass1, all_features,
        )
        if err:
            return None, months_ahead, err
        return predict_regression(reg_model, row, smear_factor), months_ahead, None

    # Recursive: predict intermediate month first, then use it as synthetic data
    interim_month = month - 1 if month > 1 else 12
    interim_year  = year if month > 1 else year - 1

    row1, err1 = build_reg_row(
        df, prefecture, interim_year, interim_month,
        pref_month_mean_reg, pref_month_std_reg,
        pass1_model, features_pass1, all_features,
    )
    if err1:
        return None, months_ahead, err1

    interim_pred = predict_regression(reg_model, row1, smear_factor)

    synthetic_row = pd.DataFrame([{
        "prefecture":      prefecture,
        "year":            interim_year,
        "month":           interim_month,
        "overnight_stays": interim_pred,
        "temp_avg":        row1["temp_avg"].iloc[0],
        "precip_sum":      row1["precip_sum"].iloc[0],
    }])
    df_augmented = pd.concat([df, synthetic_row], ignore_index=True)

    row2, err2 = build_reg_row(
        df_augmented, prefecture, year, month,
        pref_month_mean_reg, pref_month_std_reg,
        pass1_model, features_pass1, all_features,
    )
    if err2:
        return None, months_ahead, err2

    return predict_regression(reg_model, row2, smear_factor), months_ahead, None
