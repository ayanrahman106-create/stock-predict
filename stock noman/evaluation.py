"""
evaluation.py
-------------
Calculates regression performance metrics for model evaluation.

Metrics:
  - MAE  : Mean Absolute Error
  - MSE  : Mean Squared Error
  - RMSE : Root Mean Squared Error
  - R²   : Coefficient of Determination
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(y_true, y_pred):
    """
    Compute MAE, MSE, RMSE, and R² given true and predicted values.

    Parameters:
        y_true : array-like of actual target values
        y_pred : array-like of predicted target values

    Returns:
        dict with keys: mae, mse, rmse, r2
    """
    mae  = float(mean_absolute_error(y_true, y_pred))
    mse  = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2   = float(r2_score(y_true, y_pred))

    return {
        "mae":  round(mae,  4),
        "mse":  round(mse,  4),
        "rmse": round(rmse, 4),
        "r2":   round(r2,   4),
    }


def compare_models(lr_metrics, rf_metrics):
    """
    Compare two models and determine which is better.

    A model is 'better' if it wins on the majority of metrics:
      - Lower MAE  → better
      - Lower RMSE → better
      - Higher R²  → better

    Returns:
        dict with 'best_model', 'reason', and per-metric winner
    """
    scores = {"Linear Regression": 0, "Random Forest": 0}

    metric_winners = {}

    # MAE — lower is better
    if lr_metrics["mae"] < rf_metrics["mae"]:
        scores["Linear Regression"] += 1
        metric_winners["mae"] = "Linear Regression"
    else:
        scores["Random Forest"] += 1
        metric_winners["mae"] = "Random Forest"

    # RMSE — lower is better
    if lr_metrics["rmse"] < rf_metrics["rmse"]:
        scores["Linear Regression"] += 1
        metric_winners["rmse"] = "Linear Regression"
    else:
        scores["Random Forest"] += 1
        metric_winners["rmse"] = "Random Forest"

    # R² — higher is better
    if lr_metrics["r2"] > rf_metrics["r2"]:
        scores["Linear Regression"] += 1
        metric_winners["r2"] = "Linear Regression"
    else:
        scores["Random Forest"] += 1
        metric_winners["r2"] = "Random Forest"

    if scores["Random Forest"] >= scores["Linear Regression"]:
        best = "Random Forest"
    else:
        best = "Linear Regression"

    return {
        "best_model":     best,
        "metric_winners": metric_winners,
        "scores":         scores,
    }
