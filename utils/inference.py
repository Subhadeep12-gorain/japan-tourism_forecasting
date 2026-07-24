"""
inference.py — Prediction and SHAP value extraction for both models.
"""

import numpy as np
import pandas as pd
import shap
from typing import Optional, Tuple, List


# --- Classification ---
def predict_classification(
    model,
    row: pd.DataFrame,
    threshold: float = 0.292,
) -> Tuple[str, float]:
    """
    Run the XGBoost Classifier on a single inference row.

    Returns:
        label:       "PEAK" or "NO PEAK"
        probability: float in [0, 1] — P(peak)
    """
    prob = float(model.predict_proba(row)[0, 1])
    label = "PEAK" if prob >= threshold else "NO PEAK"
    return label, prob


def _format_shap_df(model, row: pd.DataFrame, feature_cols: list, is_clf: bool = False) -> pd.DataFrame:
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(row)
    
    if is_clf:
        vals = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0]
    else:
        vals = shap_vals[0] if shap_vals.ndim > 1 else shap_vals

    df = pd.DataFrame({"feature": feature_cols, "shap_value": vals})
    df["direction"] = np.where(df["shap_value"] > 0, "↑", "↓")
    return df.reindex(df["shap_value"].abs().sort_values(ascending=False).index).head(5)[["feature", "shap_value", "direction"]]


def shap_clf(model, row: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Compute SHAP values for a single row using TreeExplainer."""
    return _format_shap_df(model, row, feature_cols, is_clf=True)


# --- Regression ---
def predict_regression(
    model,
    row: pd.DataFrame,
) -> float:
    """
    Run the XGBoost Regressor on a single inference row.
    Model output is log_visitors — apply expm1 to get actual stays.

    Returns:
        predicted_stays: float — actual overnight stays (not log-scaled)
    """
    log_pred = float(model.predict(row)[0])
    return np.expm1(log_pred)


def shap_reg(model, row: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Compute SHAP values for regression on a single row."""
    return _format_shap_df(model, row, feature_cols, is_clf=False)


# --- Regression Delta ---
def compute_reg_delta(
    predicted_stays: float,
    prefecture: str,
    month: int,
    pref_month_mean: dict,
) -> Optional[float]:
    """
    Compute % delta of predicted stays vs historical average for this pref+month.
    Returns None if no historical average available.
    """
    avg = pref_month_mean.get((prefecture, month))
    if avg is None or avg == 0:
        return None
    return (predicted_stays - avg) / avg * 100
