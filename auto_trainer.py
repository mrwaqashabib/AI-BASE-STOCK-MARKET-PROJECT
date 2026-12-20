import os
import time
import datetime
import numpy as np
import pandas as pd
import yfinance as yf

from validators import clean_ohlcv

LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_log.csv")

def _sigmoid(z):
    z = np.clip(z, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))

def _build_features(closes, horizon=5):
    s = pd.Series(closes, dtype=float)
    r1 = s.pct_change(1)
    r5 = s.pct_change(5)
    r10 = s.pct_change(10)
    vol10 = r1.rolling(10).std()
    sma20 = s.rolling(20).mean()
    dist_sma = (s - sma20) / sma20

    delta = s.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, 1e-8)
    rsi = 100 - (100 / (1 + gain / loss))
    rsi_norm = (rsi - 50.0) / 50.0

    df = pd.DataFrame({
        "r1": r1, "r5": r5, "r10": r10,
        "vol10": vol10, "dist_sma": dist_sma, "rsi": rsi_norm
    })
    future = s.shift(-horizon)
    df["target"] = (future > s).astype(float).where(future.notna())
    return df

def train_epoch_stream(ticker, period="2y", horizon=5, epochs=40, lr=0.15):
    try:
        hist = yf.Ticker(ticker).history(period=period)
    except Exception:
        hist = None
    hist = clean_ohlcv(hist)
    if hist.empty or len(hist) < 100:
        return

    closes = hist["Close"].dropna().values.astype(float)
    df = _build_features(closes, horizon=horizon).replace([np.inf, -np.inf], np.nan)

    feature_cols = ["r1", "r5", "r10", "vol10", "dist_sma", "rsi"]
    df = df.dropna(subset=feature_cols)
    if len(df) < 60:
        return

    # Live row = latest complete feature row (today), even though its target is unknown.
    live_row = df[feature_cols].iloc[[-1]].values
    trainable = df.dropna(subset=["target"])
    if len(trainable) < 50:
        return
    X_all = trainable[feature_cols].values
    y_all = trainable["target"].values

    split = int(len(X_all) * 0.8)
    X_train, y_train = X_all[:split], y_all[:split]
    X_test, y_test = X_all[split:], y_all[split:]
    if len(X_train) < 10 or len(X_test) < 2:
        return
    # Fit scaler on training data only (avoids look-ahead leakage into test).
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std
    live_x = (live_row - mean) / std

    rng = np.random.default_rng(42)
    w = rng.normal(0, 0.05, size=X_train.shape[1])
    b = 0.0
    eps = 1e-7

    for ep in range(1, max(1, int(epochs)) + 1):
        # Gradient step first so reported metrics match the current weights.
        probs = _sigmoid(X_train @ w + b)
        err = probs - y_train
        w -= lr * (X_train.T @ err) / len(X_train)
        b -= lr * float(np.mean(err))

        probs = _sigmoid(X_train @ w + b)
        loss = -np.mean(y_train * np.log(probs + eps) + (1 - y_train) * np.log(1 - probs + eps))
        train_acc = float(np.mean((probs >= 0.5) == y_train)) * 100.0
        test_probs = _sigmoid(X_test @ w + b)
        test_acc = float(np.mean((test_probs >= 0.5) == y_test)) * 100.0

        live_prob_up = float(_sigmoid(live_x @ w + b)[0]) * 100.0
        signal = "BUY" if live_prob_up >= 52.0 else ("SELL" if live_prob_up <= 48.0 else "HOLD")

        yield {
            "epoch": ep,
            "epochs": epochs,
            "loss": float(loss),
            "train_acc": round(train_acc, 2),
            "test_acc": round(test_acc, 2),
            "live_prob_up": round(live_prob_up, 2),
            "signal": signal,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        }
        time.sleep(0.05)

    # Save final run to CSV
    log_row = pd.DataFrame([{
        "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Ticker": ticker,
        "Epochs": epochs,
        "Final Loss": round(float(loss), 4),
        "Train Acc (%)": round(train_acc, 2),
        "Test Acc (%)": round(test_acc, 2),
        "Prob Up (%)": round(live_prob_up, 2),
        "Signal": signal,
    }])
    if os.path.exists(LOG_FILE):
        log_row.to_csv(LOG_FILE, mode="a", header=False, index=False)
    else:
        log_row.to_csv(LOG_FILE, index=False)
