"""
generate_sample_data.py
-----------------------
Generates multiple realistic sample stock CSV datasets:
  - sample_stock_data.csv (Default Reliance)
  - sample_reliance.csv  (Reliance Industries - INR ₹)
  - sample_apple.csv     (Apple Inc - USD $)
  - sample_tesla.csv     (Tesla Inc - USD $)
  - sample_nifty50.csv   (NIFTY 50 Index - Points)

Run once: python generate_sample_data.py
"""

import os
import pandas as pd
import numpy as np
from datetime import date, timedelta

os.makedirs("data", exist_ok=True)

def generate_dataset(filename, start_price, drift, vol, base_volume, seed=42):
    np.random.seed(seed)
    start_date = date(2022, 1, 1)
    n_days = 600
    price = float(start_price)
    records = []

    current = start_date
    for _ in range(n_days):
        while current.weekday() >= 5:
            current += timedelta(days=1)

        daily_return = np.random.normal(drift, vol)
        price *= (1 + daily_return)
        price = max(price, start_price * 0.3)

        high_pct  = np.random.uniform(0.005, 0.020)
        low_pct   = np.random.uniform(0.005, 0.020)
        open_off  = np.random.uniform(-0.005, 0.005)

        close  = round(price, 2)
        high   = round(price * (1 + high_pct), 2)
        low    = round(price * (1 - low_pct), 2)
        open_  = round(price * (1 + open_off), 2)
        volume = int(np.random.uniform(base_volume * 0.6, base_volume * 1.5))

        records.append({
            "Date":      current.strftime("%Y-%m-%d"),
            "Open":      open_,
            "High":      high,
            "Low":       low,
            "Close":     close,
            "Adj Close": close,
            "Volume":    volume,
        })
        current += timedelta(days=1)

    df = pd.DataFrame(records)
    df.to_csv(f"data/{filename}", index=False)
    return df

if __name__ == "__main__":
    generate_dataset("sample_stock_data.csv", 2400.0, 0.0003, 0.012, 5_000_000, seed=42)
    generate_dataset("sample_reliance.csv",   2450.0, 0.0003, 0.012, 6_000_000, seed=42)
    generate_dataset("sample_apple.csv",      175.0,  0.0004, 0.014, 50_000_000, seed=202)
    generate_dataset("sample_tesla.csv",      220.0,  0.0005, 0.018, 80_000_000, seed=303)
    generate_dataset("sample_nifty50.csv",    18000.0, 0.0003, 0.009, 10_000_000, seed=404)
    print("All sample datasets generated cleanly!")
