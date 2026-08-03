"""
app.py
------
Main Flask application for the Stock Prediction Using Machine Learning project.

Routes:
  GET  /                  → Serve the single-page frontend
  POST /api/upload        → Upload & validate CSV dataset
  GET  /api/dataset/info  → Dataset statistics
  POST /api/preprocess    → Preprocess data
  POST /api/train         → Train both models and return metrics
  POST /api/predict       → Single-input prediction from both models
  GET  /api/chart/history → Historical price data for Chart.js
  GET  /api/chart/predictions → Actual vs predicted for both models
  GET  /api/chart/volume  → Volume data
  GET  /api/status        → Current application state
"""

import os
import json
import traceback

from flask import Flask, request, jsonify, render_template, session
from werkzeug.utils import secure_filename

import pandas as pd
import numpy as np

# ── Local modules ────────────────────────────────────────────────────
from preprocessing import load_and_validate, preprocess, train_test_split_chronological
from model         import LinearRegressionModel, RandomForestModel
from evaluation    import calculate_metrics, compare_models
from prediction    import predict_both

# ─────────────────────────────────────────────────────────────────────
# Flask configuration
# ─────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "stock_prediction_ntcc_2024"

UPLOAD_FOLDER  = os.path.join(os.path.dirname(__file__), "data", "uploads")
ALLOWED_EXT    = {"csv"}
MAX_FILE_SIZE  = 10 * 1024 * 1024  # 10 MB

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ── In-memory application state ──────────────────────────────────────
# (sufficient for a single-user college demo; no DB required)
STATE = {
    "df_raw":         None,   # raw uploaded DataFrame
    "df_clean":       None,   # cleaned DataFrame
    "col_map":        None,
    "prep_stats":     None,
    "feature_names":  None,
    "target_name":    None,
    "split":          None,   # dict from train_test_split_chronological
    "lr_model":       None,
    "rf_model":       None,
    "lr_metrics":     None,
    "rf_metrics":     None,
    "comparison":     None,
    "lr_preds":       None,   # predictions on test set
    "rf_preds":       None,
    "trained":        False,
    "dataset_loaded": False,
    "file_name":      None,
}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def error_response(msg, code=400):
    return jsonify({"success": False, "error": msg}), code


def ok_response(data: dict):
    data["success"] = True
    return jsonify(data)


# ─────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main single-page application."""
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    """Return current application state flags."""
    return ok_response({
        "dataset_loaded": STATE["dataset_loaded"],
        "trained":        STATE["trained"],
        "file_name":      STATE["file_name"],
    })


# ── Dataset Upload ────────────────────────────────────────────────────

@app.route("/api/upload", methods=["POST"])
def api_upload():
    """
    Accept a CSV file upload, validate columns, and store the raw DataFrame.
    """
    if "file" not in request.files:
        return error_response("No file part in the request.")

    file = request.files["file"]
    if file.filename == "":
        return error_response("No file selected.")

    if not allowed_file(file.filename):
        return error_response("Only CSV files are supported.")

    filename = secure_filename(file.filename)
    save_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(save_path)

    # Validate
    df, col_map, err = load_and_validate(save_path)
    if err:
        os.remove(save_path)
        return error_response(err)

    # Reset state for new upload
    for key in STATE:
        STATE[key] = None
    STATE["trained"] = False
    STATE["dataset_loaded"] = False

    STATE["df_raw"]         = df
    STATE["col_map"]        = col_map
    STATE["file_name"]      = file.filename
    STATE["dataset_loaded"] = True

    return ok_response({
        "message":  f"Dataset '{file.filename}' uploaded successfully.",
        "rows":     len(df),
        "columns":  df.columns.tolist(),
    })


# ── Dataset Info ─────────────────────────────────────────────────────

@app.route("/api/dataset/info")
def api_dataset_info():
    """Return dataset preview, stats, and missing value counts."""
    if not STATE["dataset_loaded"]:
        return error_response("No dataset uploaded yet.")

    df = STATE["df_raw"]

    # Basic stats
    missing = df.isnull().sum().to_dict()
    missing = {k: int(v) for k, v in missing.items()}

    # Descriptive stats (numeric columns only)
    desc = df.describe().round(4).to_dict()

    # Preview: first 10 rows as list of dicts (dates as strings)
    preview_df = df.head(10).copy()
    for col in preview_df.columns:
        if preview_df[col].dtype == "object":
            pass
        else:
            preview_df[col] = preview_df[col].astype(str)
    preview = preview_df.to_dict(orient="records")

    return ok_response({
        "rows":        len(df),
        "columns":     df.columns.tolist(),
        "n_columns":   len(df.columns),
        "missing":     missing,
        "total_missing": int(df.isnull().sum().sum()),
        "duplicates":  int(df.duplicated().sum()),
        "describe":    desc,
        "preview":     preview,
        "col_map":     STATE["col_map"],
    })


# ── Preprocessing ─────────────────────────────────────────────────────

@app.route("/api/preprocess", methods=["POST"])
def api_preprocess():
    """Run preprocessing on the uploaded dataset."""
    if not STATE["dataset_loaded"]:
        return error_response("No dataset uploaded yet.")

    try:
        result = preprocess(STATE["df_raw"], STATE["col_map"])
    except ValueError as e:
        return error_response(str(e))
    except Exception as e:
        return error_response(f"Preprocessing error: {str(e)}")

    STATE["df_clean"]      = result["df_clean"]
    STATE["prep_stats"]    = result["stats"]
    STATE["feature_names"] = result["feature_names"]
    STATE["target_name"]   = result["target_name"]

    # Perform chronological split
    split = train_test_split_chronological(
        result["df_clean"],
        result["feature_names"],
        result["target_name"],
    )
    STATE["split"] = split

    return ok_response({
        "stats":          result["stats"],
        "feature_names":  result["feature_names"],
        "target_name":    result["target_name"],
        "n_train":        split["n_train"],
        "n_test":         split["n_test"],
    })


# ── Model Training ────────────────────────────────────────────────────

@app.route("/api/train", methods=["POST"])
def api_train():
    """Train both Linear Regression and Random Forest models."""
    if STATE["split"] is None:
        return error_response("Please preprocess the dataset first.")

    body = request.get_json(silent=True) or {}
    n_estimators = int(body.get("n_estimators", 100))
    random_state = int(body.get("random_state",  42))

    split = STATE["split"]

    try:
        # ── Linear Regression ────────────────────────────────────────
        lr = LinearRegressionModel()
        lr.train(split["X_train"], split["y_train"])
        lr_preds   = lr.predict(split["X_test"])
        lr_metrics = calculate_metrics(split["y_test"], lr_preds)

        # ── Random Forest ────────────────────────────────────────────
        rf = RandomForestModel(n_estimators=n_estimators, random_state=random_state)
        rf.train(split["X_train"], split["y_train"])
        rf_preds   = rf.predict(split["X_test"])
        rf_metrics = calculate_metrics(split["y_test"], rf_preds)

        # ── Comparison ───────────────────────────────────────────────
        comparison = compare_models(lr_metrics, rf_metrics)

    except Exception as e:
        return error_response(f"Training error: {str(e)}")

    # Save to state
    STATE["lr_model"]    = lr
    STATE["rf_model"]    = rf
    STATE["lr_metrics"]  = lr_metrics
    STATE["rf_metrics"]  = rf_metrics
    STATE["lr_preds"]    = lr_preds.tolist()
    STATE["rf_preds"]    = rf_preds.tolist()
    STATE["comparison"]  = comparison
    STATE["trained"]     = True

    return ok_response({
        "lr_metrics":   lr_metrics,
        "rf_metrics":   rf_metrics,
        "comparison":   comparison,
        "n_estimators": n_estimators,
        "random_state": random_state,
        "n_train":      split["n_train"],
        "n_test":       split["n_test"],
    })


# ── Single-Input Prediction ───────────────────────────────────────────

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Generate a close-price prediction from user-entered feature values."""
    if not STATE["trained"]:
        return error_response("Models have not been trained yet. Please upload a dataset and train models first.")

    body = request.get_json(silent=True) or {}

    required = ["open", "high", "low", "volume"]
    for field in required:
        if field not in body:
            return error_response(f"Missing field: '{field}'")

    try:
        open_p  = float(body["open"])
        high_p  = float(body["high"])
        low_p   = float(body["low"])
        volume  = float(body["volume"])
    except (ValueError, TypeError):
        return error_response("All input fields must be valid numbers.")

    if high_p < low_p:
        return error_response("High price must be greater than or equal to Low price.")
    if open_p <= 0 or high_p <= 0 or low_p <= 0 or volume <= 0:
        return error_response("All values must be positive numbers.")

    # Use recent moving averages from the training dataset for better accuracy
    ma_5 = ma_10 = vol_ma_5 = None
    if STATE["df_clean"] is not None:
        df_c = STATE["df_clean"]
        ma_5     = float(df_c["ma_5"].iloc[-1])
        ma_10    = float(df_c["ma_10"].iloc[-1])
        vol_ma_5 = float(df_c["vol_ma_5"].iloc[-1])

    try:
        result = predict_both(
            STATE["lr_model"], STATE["rf_model"],
            open_p, high_p, low_p, volume,
            ma_5=ma_5, ma_10=ma_10, vol_ma_5=vol_ma_5,
        )
    except Exception as e:
        return error_response(f"Prediction error: {str(e)}")

    result["best_model"] = STATE["comparison"]["best_model"]
    return ok_response(result)


# ── Chart Data ────────────────────────────────────────────────────────

@app.route("/api/chart/history")
def api_chart_history():
    """Historical close price data for the trend chart."""
    if STATE["df_clean"] is None:
        return error_response("No preprocessed data available.")

    df = STATE["df_clean"]
    dates  = df["date"].dt.strftime("%Y-%m-%d").tolist() if "date" in df.columns else list(range(len(df)))
    closes = df["close"].round(2).tolist()

    return ok_response({"dates": dates, "close": closes})


@app.route("/api/chart/predictions")
def api_chart_predictions():
    """Actual vs predicted values for LR and RF on the test set."""
    if not STATE["trained"]:
        return error_response("Models have not been trained yet.")

    split   = STATE["split"]
    y_test  = split["y_test"].tolist()
    dates   = split.get("dates_test") or list(range(len(y_test)))

    return ok_response({
        "dates":    dates,
        "actual":   [round(v, 2) for v in y_test],
        "lr_pred":  STATE["lr_preds"],
        "rf_pred":  STATE["rf_preds"],
    })


@app.route("/api/chart/volume")
def api_chart_volume():
    """Historical volume data."""
    if STATE["df_clean"] is None:
        return error_response("No preprocessed data available.")

    df = STATE["df_clean"]
    dates   = df["date"].dt.strftime("%Y-%m-%d").tolist() if "date" in df.columns else list(range(len(df)))
    volumes = df["volume"].tolist()

    return ok_response({"dates": dates, "volume": volumes})


@app.route("/api/dashboard")
def api_dashboard():
    """Aggregate dashboard summary data."""
    if not STATE["dataset_loaded"]:
        return ok_response({"ready": False})

    df = STATE["df_clean"] if STATE["df_clean"] is not None else STATE["df_raw"]
    latest_close = None
    if df is not None and "close" in df.columns:
        latest_close = round(float(df["close"].iloc[-1]), 2)

    # Generate latest-row predictions if models are trained
    lr_latest = rf_latest = None
    if STATE["trained"] and STATE["df_clean"] is not None:
        try:
            df_c = STATE["df_clean"]
            last = df_c.iloc[-1]
            from prediction import predict_both
            preds = predict_both(
                STATE["lr_model"], STATE["rf_model"],
                open_price=last["open"],
                high_price=last["high"],
                low_price=last["low"],
                volume=last["volume"],
                ma_5=float(df_c["ma_5"].iloc[-1]),
                ma_10=float(df_c["ma_10"].iloc[-1]),
                vol_ma_5=float(df_c["vol_ma_5"].iloc[-1]),
            )
            lr_latest = preds["lr_prediction"]
            rf_latest = preds["rf_prediction"]
        except Exception:
            pass

    curr_symbol = "₹"
    fname = (STATE["file_name"] or "").lower()
    if "apple" in fname or "tesla" in fname:
        curr_symbol = "$"
    elif "nifty" in fname:
        curr_symbol = "pts"

    return ok_response({
        "ready":          STATE["dataset_loaded"],
        "trained":        STATE["trained"],
        "file_name":      STATE["file_name"],
        "currency":       curr_symbol,
        "total_records":  len(df) if df is not None else 0,
        "n_train":        STATE["split"]["n_train"] if STATE["split"] else 0,
        "n_test":         STATE["split"]["n_test"]  if STATE["split"] else 0,
        "latest_close":   latest_close,
        "lr_latest_pred": lr_latest,
        "rf_latest_pred": rf_latest,
        "lr_metrics":     STATE["lr_metrics"],
        "rf_metrics":     STATE["rf_metrics"],
        "comparison":     STATE["comparison"],
    })


@app.route("/data/<path:filename>")
def serve_data_file(filename):
    """Serve files from the data directory (e.g. sample CSV)."""
    from flask import send_from_directory
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    return send_from_directory(data_dir, filename)


# ─────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────

def generate_sample_data():
    """Ensure all sample stock datasets exist on startup."""
    try:
        from generate_sample_data import generate_dataset
        sample_dir = os.path.join(os.path.dirname(__file__), "data")
        os.makedirs(sample_dir, exist_ok=True)
        if not os.path.exists(os.path.join(sample_dir, "sample_stock_data.csv")):
            generate_dataset("sample_stock_data.csv", 2400.0, 0.0004, 0.014, 5_000_000, seed=42)
        if not os.path.exists(os.path.join(sample_dir, "sample_reliance.csv")):
            generate_dataset("sample_reliance.csv", 2450.0, 0.0005, 0.013, 6_000_000, seed=101)
        if not os.path.exists(os.path.join(sample_dir, "sample_apple.csv")):
            generate_dataset("sample_apple.csv", 175.0, 0.0006, 0.016, 50_000_000, seed=202)
        if not os.path.exists(os.path.join(sample_dir, "sample_tesla.csv")):
            generate_dataset("sample_tesla.csv", 220.0, 0.0008, 0.025, 80_000_000, seed=303)
        if not os.path.exists(os.path.join(sample_dir, "sample_nifty50.csv")):
            generate_dataset("sample_nifty50.csv", 18000.0, 0.0004, 0.010, 10_000_000, seed=404)
    except Exception as e:
        print(f"Sample data generation notice: {e}")


if __name__ == "__main__":
    generate_sample_data()

    print("=" * 60)
    print("  Stock Prediction Using Machine Learning")
    print("  B.Tech CSE NTCC Project")
    print("=" * 60)
    print("  Open your browser at: http://127.0.0.1:5000")
    print("=" * 60)
    app.run(debug=True, host="127.0.0.1", port=5000)
