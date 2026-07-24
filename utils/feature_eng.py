"""
feature_eng.py — Feature engineering for single-row inference.

Builds the exact feature rows expected by the classifier (16 features)
and the regressor (11 features) from the historical dataset + user inputs.
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple


# ─── Domain groupings (must match regression_main.ipynb) ─────────────────────
HOKKAIDO_WINTER   = ["Hokkaido"]
SNOW_PREFECTURES  = ["Aomori", "Akita", "Iwate", "Yamagata", "Niigata", "Nagano"]
HIGH_INTERNATIONAL = [
    "Tokyo", "Kyoto", "Osaka", "Hokkaido",
    "Hiroshima", "Kanagawa", "Nara", "Okinawa", "Nagano"
]


# ─── Helpers ──────────────────────────────────────────────────────────────────
def _winter_flag(prefecture: str, month: int) -> int:
    if prefecture in HOKKAIDO_WINTER and month in [11, 12, 1, 2, 3]:
        return 1
    if prefecture in SNOW_PREFECTURES and month in [12, 1, 2, 3]:
        return 1
    return 0


def _high_intl_flag(prefecture: str) -> int:
    return 1 if prefecture in HIGH_INTERNATIONAL else 0


# ─── History retrieval ────────────────────────────────────────────────────────
def get_preceding_row(
    df: pd.DataFrame,
    prefecture: str,
    year: int,
    month: int
) -> Optional[pd.Series]:
    """
    Return the single dataset row that immediately precedes (prefecture, year, month).
    Returns None if no preceding row exists.
    """
    pref_df = df[df["prefecture"] == prefecture].copy()
    pref_df["date_num"] = pref_df["year"] * 100 + pref_df["month"]
    target_num = year * 100 + month
    before = pref_df[pref_df["date_num"] < target_num].sort_values("date_num")
    if before.empty:
        return None
    return before.iloc[-1]


def get_lag_rows(
    df: pd.DataFrame,
    prefecture: str,
    year: int,
    month: int,
    max_lag: int = 12
) -> pd.DataFrame:
    """
    Return up to `max_lag` rows immediately before (prefecture, year, month).
    Rows sorted ascending (oldest → most recent).
    """
    pref_df = df[df["prefecture"] == prefecture].copy()
    pref_df["date_num"] = pref_df["year"] * 100 + pref_df["month"]
    target_num = year * 100 + month
    before = pref_df[pref_df["date_num"] < target_num].sort_values("date_num")
    return before.tail(max_lag)


# ─── Classification feature row (16 features) ─────────────────────────────────
def build_clf_row(
    df: pd.DataFrame,
    prefecture: str,
    year: int,
    month: int,
    pref_month_mean: dict,
    pref_month_std: dict,
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Build a single-row DataFrame for the XGBoost Classifier.

    Feature order (must match peak_features.pkl):
      month_sin, month_cos, year_trend, temp_avg, precip_sum,
      cherry_blossom, golden_week, obon, covid_shock,
      lag_1, lag_2, lag_6, lag_12, roll_3_mean,
      seasonal_deviation, pref_month_enc

    Returns (row_df, None) on success, or (None, error_message) on failure.
    """
    lag_rows = get_lag_rows(df, prefecture, year, month, max_lag=12)

    # Need at least 12 preceding rows to fill all lags
    if len(lag_rows) < 12:
        return None, (
            f"Insufficient historical data for {prefecture} {month}/{year}. "
            f"Need at least 12 prior months, found {len(lag_rows)}."
        )

    # overnight_stays at various lags (raw values, not log)
    stays_sorted = lag_rows["overnight_stays"].values   # ascending order, idx 0 = oldest

    lag_1  = stays_sorted[-1]
    lag_2  = stays_sorted[-2]
    lag_6  = stays_sorted[-6]
    lag_12 = stays_sorted[-12]

    roll_3_mean = stays_sorted[-3:].mean()  # 3-month rolling mean (last 3)

    # Use weather from the most recent preceding row as proxy
    last_row  = lag_rows.iloc[-1]
    temp_avg  = last_row["temp_avg"]
    precip_sum = last_row["precip_sum"]

    # Cyclic month encoding
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)

    # Trend: year - min year in data
    min_year  = df["year"].min()
    year_trend = year - min_year

    # Event flags
    cherry_blossom = 1 if month in [3, 4] else 0
    golden_week    = 1 if month in [4, 5] else 0
    obon           = 1 if month == 8 else 0
    covid_shock    = 1 if year in [2020, 2021] else 0

    # Spatiotemporal encoding
    pref_month_enc     = pref_month_mean.get((prefecture, month), 0.0)
    mean_val           = pref_month_mean.get((prefecture, month), lag_1)
    std_val            = pref_month_std.get((prefecture, month), 1.0)
    std_val            = std_val if std_val > 0 else 1.0
    seasonal_deviation = (lag_1 - mean_val) / std_val

    row = pd.DataFrame([{
        "month_sin":          month_sin,
        "month_cos":          month_cos,
        "year_trend":         year_trend,
        "temp_avg":           temp_avg,
        "precip_sum":         precip_sum,
        "cherry_blossom":     cherry_blossom,
        "golden_week":        golden_week,
        "obon":               obon,
        "covid_shock":        covid_shock,
        "lag_1":              lag_1,
        "lag_2":              lag_2,
        "lag_6":              lag_6,
        "lag_12":             lag_12,
        "roll_3_mean":        roll_3_mean,
        "seasonal_deviation": seasonal_deviation,
        "pref_month_enc":     pref_month_enc,
    }])

    return row, None


# ─── Regression feature row (11 features) ─────────────────────────────────────
def build_reg_row(
    df: pd.DataFrame,
    prefecture: str,
    year: int,
    month: int,
    pref_code_map: dict,
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Build a single-row DataFrame for the XGBoost Regressor.

    Feature order (must match reg_feature_cols.pkl):
      month_sin, month_cos, temp_avg, precip_sum, prefecture_code,
      recovery_phase, covid_shock, lag_1, roll_mean_3,
      winter_flag, covid_intl_interaction

    Lags are computed on log1p(overnight_stays), matching training.

    Returns (row_df, None) on success, or (None, error_message) on failure.
    """
    lag_rows = get_lag_rows(df, prefecture, year, month, max_lag=3)

    if len(lag_rows) < 3:
        return None, (
            f"Insufficient historical data for {prefecture} {month}/{year}. "
            f"Need at least 3 prior months, found {len(lag_rows)}."
        )

    log_stays = np.log1p(lag_rows["overnight_stays"].values)   # ascending

    lag_1      = log_stays[-1]
    roll_mean_3 = log_stays[-3:].mean()

    last_row   = lag_rows.iloc[-1]
    temp_avg   = last_row["temp_avg"]
    precip_sum = last_row["precip_sum"]

    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)

    prefecture_code      = pref_code_map.get(prefecture, 0)
    covid_shock          = 1 if year in [2020, 2021] else 0
    recovery_phase       = 1 if year == 2022 else 0
    winter_flag          = _winter_flag(prefecture, month)
    high_intl            = _high_intl_flag(prefecture)
    covid_intl_interaction = covid_shock * high_intl

    row = pd.DataFrame([{
        "month_sin":              month_sin,
        "month_cos":              month_cos,
        "temp_avg":               temp_avg,
        "precip_sum":             precip_sum,
        "prefecture_code":        prefecture_code,
        "recovery_phase":         recovery_phase,
        "covid_shock":            covid_shock,
        "lag_1":                  lag_1,
        "roll_mean_3":            roll_mean_3,
        "winter_flag":            winter_flag,
        "covid_intl_interaction": covid_intl_interaction,
    }])

    return row, None
