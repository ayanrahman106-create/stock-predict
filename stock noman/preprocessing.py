"""
preprocessing.py
----------------
Handles all data loading, cleaning, and feature engineering for the
Stock Prediction application.

Steps performed:
  1. Load CSV with flexible column detection
  2. Parse dates
  3. Handle missing values
  4. Remove duplicates
  5. Chronological train/test split (80/20) — prevents data leakage
  6. Feature selection
"""

import pandas as pd
import numpy as np

# ─────────────────────────────────────────────
# Column name aliases (handles common variations)
# ─────────────────────────────────────────────
COLUMN_ALIASES = {
    "date":      ["date", "Date", "DATE", "Timestamp", "timestamp", "time", "Time"],
    "open":      ["open", "Open", "OPEN", "open_price", "Open Price"],
    "high":      ["high", "High", "HIGH", "high_price", "High Price"],
    "low":       ["low",  "Low",  "LOW",  "low_price",  "Low Price"],
    "close":     ["close","Close","CLOSE","close_price","Close Price","Adj Close","adj_close"],
    "volume":    ["volume","Volume","VOLUME","vol","Vol"],
}


def _find_column(df_columns, key):
    """Return the actual column name in the dataframe for a given logical key."""
    for alias in COLUMN_ALIASES[key]:
        if alias in df_columns:
            return alias
    return None


def load_and_validate(file_path):
    """
    Load a CSV file and validate that required columns exist.

    Returns:
        (df, col_map, error_msg)
        - df       : raw DataFrame
        - col_map  : dict mapping logical → actual column name
        - error_msg: string if validation fails, else None
    """
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        return None, None, f"Could not read CSV file: {str(e)}"

    if df.empty:
        return None, None, "The uploaded CSV file is empty."

    col_map = {}
    required_keys = ["open", "high", "low", "close", "volume"]

    for key in required_keys:
        found = _find_column(df.columns.tolist(), key)
        if found is None:
            return None, None, (
                f"Required column '{key}' not found. "
                f"Expected one of: {COLUMN_ALIASES[key]}"
            )
        col_map[key] = found

    # Date column is optional but strongly preferred
    date_col = _find_column(df.columns.tolist(), "date")
    col_map["date"] = date_col

    return df, col_map, None


def preprocess(df, col_map):
    """
    Clean and prepare the dataset.

    Returns a dict with:
      - 'df_clean'       : cleaned DataFrame with standardised column names
      - 'stats'          : preprocessing statistics
      - 'feature_names'  : list of feature column names
      - 'target_name'    : target column name
    """
    stats = {
        "original_rows":   len(df),
        "missing_before":  int(df.isnull().sum().sum()),
        "duplicates":      int(df.duplicated().sum()),
    }

    # ── Rename to standard names ──────────────────────────────────────
    rename_map = {col_map[k]: k for k in col_map if col_map[k] is not None}
    df = df.rename(columns=rename_map).copy()

    # ── Keep only needed columns ──────────────────────────────────────
    keep_cols = ["date", "open", "high", "low", "close", "volume"]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols]

    # ── Parse dates ───────────────────────────────────────────────────
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])
        df = df.sort_values("date").reset_index(drop=True)

    # ── Convert numeric columns ───────────────────────────────────────
    num_cols = ["open", "high", "low", "close", "volume"]
    num_cols = [c for c in num_cols if c in df.columns]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # ── Remove duplicates ─────────────────────────────────────────────
    df = df.drop_duplicates()

    # ── Drop rows with missing values in key columns ──────────────────
    df = df.dropna(subset=num_cols).reset_index(drop=True)

    stats["rows_after_cleaning"] = len(df)
    stats["missing_after"]       = int(df.isnull().sum().sum())

    if len(df) < 20:
        raise ValueError(
            "Not enough data after cleaning. "
            "Please upload a dataset with at least 20 valid rows."
        )

    # ── Feature Engineering ───────────────────────────────────────────
    # NOTE: We deliberately exclude any feature that directly contains
    # the target (close) value to prevent data leakage.
    # daily_change (close-open) and open_close_diff (open-close) both
    # incorporate the close price, so they are excluded.

    df["high_low_diff"] = df["high"] - df["low"]      # intraday trading range
    df["open_pct"]      = (df["open"] - df["open"].shift(1)) / df["open"].shift(1).replace(0, np.nan)
    df["vol_ma_5"]      = df["volume"].rolling(window=5, min_periods=1).mean()

    # Moving averages of CLOSE are lagged (computed from past close values)
    # and are therefore legitimate features for forecasting future close.
    df["ma_5"]  = df["close"].shift(1).rolling(window=5,  min_periods=1).mean()
    df["ma_10"] = df["close"].shift(1).rolling(window=10, min_periods=1).mean()

    # Fill any NaN introduced by shift (e.g. index 0)
    df["open_pct"] = df["open_pct"].fillna(0.0)
    df["ma_5"]     = df["ma_5"].bfill().fillna(df["open"])
    df["ma_10"]    = df["ma_10"].bfill().fillna(df["open"])

    # ── Feature & target definitions ──────────────────────────────────
    feature_names = ["open", "high", "low", "volume",
                     "high_low_diff", "open_pct", "vol_ma_5",
                     "ma_5", "ma_10"]
    target_name   = "close"

    stats["features_selected"] = feature_names
    stats["target"]            = target_name

    return {
        "df_clean":      df,
        "stats":         stats,
        "feature_names": feature_names,
        "target_name":   target_name,
    }


def train_test_split_chronological(df, feature_names, target_name, split_ratio=0.80):
    """
    Chronological train/test split — no random shuffling to prevent data leakage.

    Earlier rows → training
    Later rows  → testing
    """
    split_idx = int(len(df) * split_ratio)

    X = df[feature_names].values
    y = df[target_name].values

    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    dates_test = None
    if "date" in df.columns:
        dates_test = df["date"].iloc[split_idx:].dt.strftime("%Y-%m-%d").tolist()

    return {
        "X_train":    X_train,
        "X_test":     X_test,
        "y_train":    y_train,
        "y_test":     y_test,
        "dates_test": dates_test,
        "n_train":    len(X_train),
        "n_test":     len(X_test),
    }
