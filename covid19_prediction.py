"""
COVID-19 Daily New Cases Prediction
Dataset: Our World in Data (OWID) COVID-19 dataset.
Run: python covid19_prediction.py
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_URL = "https://covid.ourworldindata.org/data/owid-covid-data.csv"
LAGS = (1, 2, 3, 7)

def load_data(path: str, country: str) -> pd.DataFrame:
    source = Path(path)
    if source.exists():
        data = pd.read_csv(source, usecols=lambda c: c in {"country", "location", "date", "new_cases"})
    else:
        print(f"Local dataset not found at {source}; downloading OWID data...")
        data = pd.read_csv(DATA_URL, usecols=lambda c: c in {"country", "location", "date", "new_cases"})
    country_col = "country" if "country" in data.columns else "location"
    if country_col not in data.columns or "date" not in data.columns or "new_cases" not in data.columns:
        raise ValueError("Dataset must contain country/location, date, and new_cases columns.")
    data = data.loc[data[country_col].astype(str).str.casefold() == country.casefold(),
                    ["date", "new_cases"]].copy()
    if data.empty:
        raise ValueError(f"No records found for country: {country}")
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["new_cases"] = pd.to_numeric(data["new_cases"], errors="coerce")
    data = data.dropna(subset=["date", "new_cases"]).sort_values("date")
    data["new_cases"] = data["new_cases"].clip(lower=0)
    return data.drop_duplicates("date").reset_index(drop=True)

def add_lags(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    for lag in LAGS:
        result[f"lag_{lag}"] = result["new_cases"].shift(lag)
    return result.dropna().reset_index(drop=True)

def main():
    parser = argparse.ArgumentParser(description="Predict daily COVID-19 new cases from historical lag values.")
    parser.add_argument("--data", default="owid-covid-data.csv", help="Path to OWID CSV; downloads if missing.")
    parser.add_argument("--country", default="India")
    args = parser.parse_args()
    df = add_lags(load_data(args.data, args.country))
    if len(df) < 30:
        raise ValueError("Not enough observations after lag creation; need at least 30.")
    features = [f"lag_{lag}" for lag in LAGS]
    X, y = df[features], df["new_cases"]
    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    model = DecisionTreeRegressor(max_depth=5, min_samples_leaf=5, random_state=42)
    model.fit(X_train, y_train)
    predictions = np.maximum(model.predict(X_test), 0)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    print(f"Country: {args.country}")
    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    latest = df[features].iloc[[-1]]
    next_day = max(0, float(model.predict(latest)[0]))
    print(f"Next-day estimate (experimental): {next_day:.0f} cases")
    plt.figure(figsize=(12, 5))
    plt.plot(df["date"].iloc[split:], y_test, label="Actual", linewidth=1.5)
    plt.plot(df["date"].iloc[split:], predictions, label="Predicted", linewidth=1.5)
    plt.title(f"{args.country}: Actual vs Predicted Daily COVID-19 Cases")
    plt.xlabel("Date"); plt.ylabel("New cases"); plt.legend(); plt.tight_layout()
    Path("outputs").mkdir(exist_ok=True)
    plt.savefig("outputs/actual_vs_predicted.png", dpi=160)
    print("Chart saved to outputs/actual_vs_predicted.png")

if __name__ == "__main__":
    main()
