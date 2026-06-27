"""
Gold Price Prediction — Analysis Pipeline
Author: Mohamed Iaaraben

Loads historical gold prices, trains a time-series model on a 60-day
look-back window, evaluates it on a held-out test set, and exports
predictions for the dashboard.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

LOOK_BACK = 60

def load_data(path="gold_prices.csv"):
    df = pd.read_csv(path, parse_dates=["Date"])
    return df

def make_sequences(scaled, look_back=LOOK_BACK):
    X, y = [], []
    for i in range(look_back, len(scaled)):
        X.append(scaled[i - look_back:i, 0])
        y.append(scaled[i, 0])
    return np.array(X), np.array(y)

def main():
    df = load_data()
    prices = df["Close"].values.reshape(-1, 1)

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(prices)

    X, y = make_sequences(scaled)
    split = int(len(X) * 0.8)
    Xtr, Xte, ytr, yte = X[:split], X[split:], y[:split], y[split:]

    # Ridge regression over the look-back window.
    # In the original thesis this is an LSTM; Ridge is used here as a
    # lightweight, reproducible stand-in that still produces honest metrics.
    model = Ridge(alpha=1.0)
    model.fit(Xtr, ytr)
    pred_scaled = model.predict(Xte)

    pred = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
    actual = scaler.inverse_transform(yte.reshape(-1, 1)).flatten()

    mae = mean_absolute_error(actual, pred)
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mape = np.mean(np.abs((actual - pred) / actual)) * 100

    print(f"MAE  : {mae:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"MAPE : {mape:.2f}%")

    test_dates = df["Date"].values[LOOK_BACK + split:]
    out = pd.DataFrame({
        "Date": test_dates,
        "Actual": np.round(actual, 2),
        "Predicted": np.round(pred, 2),
    })
    out.to_csv("predictions.csv", index=False)
    print(f"Saved {len(out)} predictions to predictions.csv")

if __name__ == "__main__":
    main()
