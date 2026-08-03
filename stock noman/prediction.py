"""
prediction.py
-------------
Handles single-input predictions for the prediction form page.

When a user enters Open, High, Low, Volume values manually, this module
builds the full feature vector (including derived features) and returns
predictions from both trained models.
"""

import numpy as np


def build_feature_vector(open_price, high_price, low_price, volume,
                          ma_5=None, ma_10=None, vol_ma_5=None):
    """
    Build the feature vector matching the training feature order:
      [open, high, low, volume, high_low_diff, open_pct, vol_ma_5, ma_5, ma_10]

    open_pct: percentage change in open price (unknown for future — set to 0)
    vol_ma_5: 5-day moving average of volume (use volume as proxy if unavailable)
    ma_5/ma_10: lagged moving averages of close (from the dataset's recent history)
    """
    high_low_diff = float(high_price) - float(low_price)
    open_pct      = 0.0   # Cannot know yesterday's open for a future prediction

    # Use provided recent stats or fall back to current volume
    _vol_ma_5 = vol_ma_5 if vol_ma_5 is not None else float(volume)

    # Typical price proxy if no historical MAs provided
    typical_price = (float(open_price) + float(high_price) + float(low_price)) / 3.0
    _ma_5  = ma_5  if ma_5  is not None else typical_price
    _ma_10 = ma_10 if ma_10 is not None else typical_price

    features = [
        float(open_price),
        float(high_price),
        float(low_price),
        float(volume),
        high_low_diff,
        open_pct,
        _vol_ma_5,
        _ma_5,
        _ma_10,
    ]
    return features


def predict_both(lr_model, rf_model, open_price, high_price, low_price, volume,
                 ma_5=None, ma_10=None, vol_ma_5=None):
    """
    Get predictions from both models for given stock input values.

    Parameters:
        lr_model   : trained LinearRegressionModel instance
        rf_model   : trained RandomForestModel instance
        open_price : user-entered Open price
        high_price : user-entered High price
        low_price  : user-entered Low price
        volume     : user-entered Volume
        ma_5       : optional 5-day lagged moving average (from recent dataset)
        ma_10      : optional 10-day lagged moving average (from recent dataset)
        vol_ma_5   : optional 5-day moving average of volume (from recent dataset)

    Returns:
        dict with 'lr_prediction' and 'rf_prediction' (floats)
    """
    features = build_feature_vector(
        open_price, high_price, low_price, volume, ma_5, ma_10, vol_ma_5
    )

    lr_pred = lr_model.predict_single(features)
    rf_pred = rf_model.predict_single(features)

    return {
        "lr_prediction": round(lr_pred, 2),
        "rf_prediction": round(rf_pred, 2),
    }
