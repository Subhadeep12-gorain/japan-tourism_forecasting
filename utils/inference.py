"""Prediction, peak classification, and SHAP explanation helpers."""

import numpy as np
import pandas as pd
import shap
from typing import Optional, Tuple


def predict_regression(model, row: pd.DataFrame, smear_factor: float) -> float:
    """Smear-corrected expm1 to undo the log1p training transform."""
    return smear_factor * np.expm1(float(model.predict(row)[0]))


def classify_peak(
    predicted_stays: float,
    prefecture: str,
    prefecture_thresholds: dict,
) -> Tuple[str, float]:
    """Compare forecast against per-prefecture 70th-percentile threshold."""
    threshold = prefecture_thresholds.get(prefecture, 0)
    label = "PEAK" if predicted_stays >= threshold else "NOT PEAK"
    return label, threshold


def shap_reg(model, row: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Top-5 SHAP values for a single inference row."""
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(row)
    vals = shap_vals[0] if shap_vals.ndim > 1 else shap_vals
    # Drop trailing bias term if CatBoost appends one
    if len(vals) == len(feature_cols) + 1:
        vals = vals[:-1]
    df = pd.DataFrame({"feature": feature_cols, "shap_value": vals})
    df["direction"] = np.where(df["shap_value"] > 0, "↑", "↓")
    return (
        df.reindex(df["shap_value"].abs().sort_values(ascending=False).index)
        .head(5)[["feature", "shap_value", "direction"]]
    )


def compute_reg_delta(
    predicted_stays: float,
    prefecture: str,
    month: int,
    pref_month_mean_raw: dict,
) -> Optional[float]:
    """Percentage delta vs raw-scale historical average for this pref+month."""
    avg = pref_month_mean_raw.get((prefecture, month))
    if avg is None or avg == 0:
        return None
    return (predicted_stays - avg) / avg * 100
