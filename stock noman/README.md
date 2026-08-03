# Stock Prediction Using Machine Learning

> **B.Tech Computer Science & Engineering — NTCC Project (3rd Year)**

A complete, functional web application demonstrating the full machine-learning workflow for predicting stock closing prices using **Linear Regression** and **Random Forest Regression**.

---

## 1. Project Overview

This application studies historical stock market data and applies supervised machine-learning regression techniques to estimate a stock's closing price based on market features (Open, High, Low, Volume). It is designed as an educational tool for understanding the complete ML pipeline — from raw data to evaluation and visualization.

---

## 2. Features

- 📂 **CSV Dataset Upload** with flexible column detection
- 🔍 **Dataset Preview** — rows, columns, missing values, statistical summary
- 🔧 **Data Preprocessing** — cleaning, duplicate removal, type conversion
- 🧪 **Feature Engineering** — derived features (Moving Averages, High-Low Diff, etc.)
- ✂️ **Chronological 80/20 Train-Test Split** — prevents data leakage
- 📐 **Linear Regression** — baseline model with full metrics
- 🌲 **Random Forest Regression** — ensemble model with configurable hyperparameters
- 📊 **5 Interactive Chart.js Charts** — history, actual vs predicted (×2), comparison bar, volume
- 🔮 **Live Prediction Form** — enter Open/High/Low/Volume, get predicted Close price
- 🏆 **Automatic Model Comparison** — identifies best model from real calculated metrics
- ℹ️ **About Section** — methodology, architecture, limitations, future scope
- 📱 **Responsive Design** — works on laptop and mobile

---

## 3. Technologies Used

| Layer      | Technology |
|------------|-----------|
| Backend    | Python 3.10+, Flask 3.0 |
| ML Library | scikit-learn, pandas, numpy |
| Frontend   | HTML5, CSS3, Vanilla JavaScript |
| Charts     | Chart.js 4.4 (CDN) |
| Fonts      | Google Fonts — Inter, JetBrains Mono |
| Data       | CSV files |

---

## 4. Machine Learning Algorithms

### Linear Regression (Baseline)
- **Module**: `sklearn.linear_model.LinearRegression`
- **Purpose**: Fast, interpretable baseline — identifies linear relationships between features and closing price
- **When it works well**: When the relationship between stock features and close price is approximately linear

### Random Forest Regression (Ensemble)
- **Module**: `sklearn.ensemble.RandomForestRegressor`
- **Configuration**: `n_estimators=100, random_state=42` (configurable in UI)
- **Purpose**: Combines 100 decision trees to model complex non-linear patterns
- **Advantage**: Generally more accurate on financial data with non-linear behaviour

---

## 5. Dataset Format

Your CSV file must contain at minimum these columns:

| Column    | Type    | Required     |
|-----------|---------|--------------|
| Date      | Date    | Recommended  |
| Open      | Numeric | ✅ Required  |
| High      | Numeric | ✅ Required  |
| Low       | Numeric | ✅ Required  |
| Close     | Numeric | ✅ Required  |
| Volume    | Numeric | ✅ Required  |
| Adj Close | Numeric | Optional     |

The app handles common column name variations (e.g. `OPEN`, `open price`, etc.).

**Sample data** is provided in `data/sample_stock_data.csv` (~430 rows of RELIANCE NSE-style data).

---

## 6. Installation Instructions

### Requirements
- Python 3.10 or higher
- pip (Python package manager)
- Java JDK 11+ (only if you want to run the Java DSA component)

### Steps

```bash
# 1. Clone or download the project
cd stock-prediction

# 2. (Recommended) Create a virtual environment
python -m venv venv

# Windows:
venv\Scripts\activate

# macOS/Linux:
source venv/bin/activate

# 3. Install Python dependencies
pip install -r requirements.txt
```

---

## 7. How to Run

```bash
# Generate sample data (first time only)
python generate_sample_data.py

# Start the Flask server
python app.py
```

Open your browser at: **http://127.0.0.1:5000**

---

## 8. How to Upload a Dataset

1. Open the app at `http://127.0.0.1:5000`
2. Click **"Dataset"** in the sidebar
3. Drag and drop your CSV file onto the upload zone, or click to browse
4. The app validates columns and displays a preview
5. Alternatively, click **"Load Sample Data"** on the Dashboard to use the built-in sample

---

## 9. How Prediction Works

1. Navigate to **Preprocessing** → click **Run Preprocessing**
2. Navigate to **Models** → click **Train Both Models**
3. Navigate to **Prediction**
4. Enter today's Open, High, Low, and Volume values
5. Click **Generate Prediction**
6. Both models return their estimated Closing Price
7. The recommended model (based on evaluation metrics) is highlighted

---

## 10. Evaluation Metrics

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| MAE    | mean(|y - ŷ|) | Average error in ₹ — lower is better |
| MSE    | mean((y - ŷ)²) | Penalises large errors — lower is better |
| RMSE   | √MSE | Error in same unit as price (₹) — lower is better |
| R²     | 1 - SS_res/SS_tot | Proportion of variance explained — higher (max 1.0) is better |

All metrics are **dynamically calculated** from the uploaded dataset — nothing is hard-coded.

---

## 11. Project Architecture

```
                    USER
                     │
                     ▼
              Web Application
                     │
        ┌────────────┴────────────┐
        ▼                         ▼
   Dataset Upload            Prediction Form
        │                         │
        ▼                         ▼
 Data Preprocessing        Trained ML Models
        │                         │
        ▼                 ┌───────┴───────┐
 Feature Engineering       │               │
        │                 ▼               ▼
        └─────────▶ Linear Regression  Random Forest
                          │               │
                          └───────┬───────┘
                                  ▼
                         Performance Evaluation
                                  ▼
                       Charts & Prediction Results
```

---

## 12. Folder Structure

```
stock-prediction/
├── app.py                    # Flask app — routes & API endpoints
├── model.py                  # LR and RF model classes
├── preprocessing.py          # Data cleaning & feature engineering
├── prediction.py             # Single-input prediction logic
├── evaluation.py             # MAE, MSE, RMSE, R² calculation
├── generate_sample_data.py   # Script to create sample CSV
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── data/
│   ├── sample_stock_data.csv # Built-in sample dataset
│   └── uploads/              # User-uploaded files (auto-created)
├── templates/
│   └── index.html            # Single-page app template
├── static/
│   ├── css/
│   │   └── style.css         # Dark-theme dashboard CSS
│   └── js/
│       └── app.js            # Frontend logic & Chart.js
└── java/
    └── StockDSA.java         # Educational Java/DSA component
```

---

## 13. Limitations

- Models are trained on historical data and cannot predict future market movements with certainty
- Does not account for news events, earnings, dividends, or macroeconomic factors
- Assumes that price patterns observed in the past will repeat in the future
- Not suitable for real-world investment or trading decisions
- Moving average features computed with `min_periods=1` (earliest rows may be less accurate)

---

## 14. Future Scope

- **LSTM / Deep Learning** models for better sequential pattern recognition
- **Sentiment Analysis** from financial news headlines
- **Technical Indicators**: RSI, MACD, Bollinger Bands
- **Live Data Integration**: Yahoo Finance API (yfinance)
- **Multi-stock Portfolio Dashboard**
- **Backtesting Framework** to simulate historical trading strategies

---

## Java DSA Component

Run the educational Java program separately:

```bash
cd java
javac StockDSA.java
java StockDSA
```

Demonstrates: Array storage, Linear Search, Binary Search, Bubble Sort, Selection Sort, Max/Min, Simple Moving Average, and HashMap — all applied to stock price data.

---

## Disclaimer

> Predictions generated by this application are based on historical data and machine-learning models. They are intended for **educational and analytical purposes only** and should not be considered financial advice. Past stock performance does not guarantee future results.
