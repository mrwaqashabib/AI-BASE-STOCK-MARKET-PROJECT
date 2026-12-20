import sys
import time
import numpy as np
import pandas as pd
import yfinance as yf

ticker = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 80
horizon = int(sys.argv[3]) if len(sys.argv) > 3 else 15

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))

def relu(z):
    return np.maximum(0.0, z)

def build_rich_features(df_hist, horizon=15):
    c = df_hist["Close"].astype(float)
    v = df_hist["Volume"].astype(float).replace(0, np.nan).ffill().fillna(1.0)

    r1 = c.pct_change(1)
    r5 = c.pct_change(5)
    r10 = c.pct_change(10)
    r20 = c.pct_change(20)
    vol10 = r1.rolling(10).std()
    vol20 = r1.rolling(20).std()

    sma10 = c.rolling(10).mean()
    sma20 = c.rolling(20).mean()
    sma50 = c.rolling(50).mean()
    dist_sma20 = (c - sma20) / sma20
    dist_sma50 = (c - sma50) / sma50
    trend_10_50 = (sma10 - sma50) / sma50

    ema12 = c.ewm(span=12).mean()
    ema26 = c.ewm(span=26).mean()
    macd = (ema12 - ema26) / c

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, 1e-8)
    rsi = (100 - (100 / (1 + gain / loss)) - 50) / 50

    vol_ratio = v / (v.rolling(20).mean() + 1e-8)

    feats = pd.DataFrame({
        "r1": r1, "r5": r5, "r10": r10, "r20": r20,
        "vol10": vol10, "vol20": vol20,
        "dist_sma20": dist_sma20, "dist_sma50": dist_sma50,
        "trend_10_50": trend_10_50, "macd": macd,
        "rsi": rsi, "vol_ratio": vol_ratio,
    })
    future = c.shift(-horizon)
    feats["target"] = (future > c).astype(float).where(future.notna())
    feats = feats.replace([np.inf, -np.inf], np.nan)
    cols = [col for col in feats.columns if col != "target"]
    return feats.dropna(subset=cols).reset_index(drop=True)

print(f"\n=== Upgraded 2-Layer NN Trainer: {ticker} | {epochs} Epochs | {horizon}D Horizon ===\n")
hist = yf.Ticker(ticker).history(period="5y")
if hist.empty or len(hist) < 200:
    print("Not enough historical data (need 5y / 200+ rows).")
    sys.exit(1)

df = build_rich_features(hist, horizon=horizon)
if len(df) < 60:
    print("Not enough clean feature rows after indicators warm-up.")
    sys.exit(1)
cols = [c for c in df.columns if c != "target"]
live_row = df[cols].iloc[[-1]].values
trainable = df.dropna(subset=["target"])
if len(trainable) < 50:
    print("Not enough labelled rows (target) after dropping unknown future rows.")
    sys.exit(1)

X = trainable[cols].values
y = trainable["target"].values.reshape(-1, 1)

split = int(len(X) * 0.8)
if split < 10 or len(X) - split < 2:
    print("Not enough rows for train/test split.")
    sys.exit(1)
X_tr, y_tr = X[:split], y[:split]
X_te, y_te = X[split:], y[split:]

# Standardize using training statistics only (no look-ahead leakage).
mean = X_tr.mean(axis=0)
std = X_tr.std(axis=0) + 1e-8
X_tr = (X_tr - mean) / std
X_te = (X_te - mean) / std
live_row = (live_row - mean) / std

# 2-Layer Neural Network (12 -> 16 -> 1)
rng = np.random.default_rng(7)
W1 = rng.normal(0, 0.2, (X.shape[1], 16))
b1 = np.zeros((1, 16))
W2 = rng.normal(0, 0.2, (16, 1))
b2 = np.zeros((1, 1))
lr = 0.08

for ep in range(1, max(1, int(epochs)) + 1):
    # Forward
    Z1 = X_tr @ W1 + b1
    A1 = relu(Z1)
    Z2 = A1 @ W2 + b2
    P = sigmoid(Z2)

    # Backprop
    dZ2 = (P - y_tr) / len(X_tr)
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)
    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * (Z1 > 0)
    dW1 = X_tr.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    W1 -= lr * dW1; b1 -= lr * db1
    W2 -= lr * dW2; b2 -= lr * db2

    # Metrics after the update, matching the weights that will be used live.
    P = sigmoid(relu(X_tr @ W1 + b1) @ W2 + b2)
    loss = -np.mean(y_tr * np.log(P + 1e-7) + (1 - y_tr) * np.log(1 - P + 1e-7))
    tr_acc = float(np.mean((P >= 0.5) == y_tr)) * 100.0
    P_te = sigmoid(relu(X_te @ W1 + b1) @ W2 + b2)
    te_acc = float(np.mean((P_te >= 0.5) == y_te)) * 100.0

    filled = int(25 * ep / max(1, int(epochs)))
    bar = "█" * filled + "░" * (25 - filled)
    print(f"\r[{bar}] Epoch {ep:02d}/{epochs:02d} | Loss: {loss:.4f} | Train: {tr_acc:5.1f}% | Test: {te_acc:5.1f}%", end="", flush=True)
    time.sleep(0.03)

live_p = float(sigmoid(relu(live_row @ W1 + b1) @ W2 + b2)[0, 0]) * 100.0
sig = "BUY" if live_p >= 55 else ("SELL" if live_p <= 45 else "HOLD")
print(f"\n\nDONE -> Signal: {sig} | {horizon}D Profit Prob: {live_p:.1f}% | Final Test Acc: {te_acc:.1f}%\n")
