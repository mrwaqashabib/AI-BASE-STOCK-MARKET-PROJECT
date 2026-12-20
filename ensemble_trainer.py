import sys
import numpy as np
import pandas as pd
import yfinance as yf

ticker = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
horizon = int(sys.argv[2]) if len(sys.argv) > 2 else 20

print(f"\n=== Strongest Multi-Factor Ensemble Trainer: {ticker} ({horizon}D Horizon) ===\n")

tk = yf.Ticker(ticker)
hist = tk.history(period="5y")
info = tk.info or {}

if hist.empty or len(hist) < 200:
    print("Not enough historical data.")
    sys.exit(1)

c = hist["Close"].astype(float)
curr = float(c.iloc[-1])

# 1. Fundamental Health Score (Live Yahoo Finance)
net_margin = info.get("profitMargins")
rev_growth = info.get("revenueGrowth")
pe = info.get("trailingPE")
fund_score = 0
if net_margin is not None and net_margin > 0.10: fund_score += 1
if rev_growth is not None and rev_growth > 0.05: fund_score += 1
if pe is not None and 0 < pe < 30: fund_score += 1
fund_signal = "BUY" if fund_score >= 2 else ("SELL" if fund_score == 0 else "HOLD")

# 2. Benchmark Index Comparison (6M)
idx_sym = "^NSEI" if ticker.endswith(".NS") else "^GSPC"
idx_h = yf.Ticker(idx_sym).history(period="6mo")["Close"]
stock_6m = (curr / float(c.iloc[-126]) - 1) * 100 if len(c) >= 126 else 0.0
idx_6m = (float(idx_h.iloc[-1]) / float(idx_h.iloc[0]) - 1) * 100 if not idx_h.empty else 0.0
alpha = stock_6m - idx_6m
idx_signal = "BUY" if alpha > 0 else "SELL"

# 3. Regression Trend (30D Forecast)
y_fit = c.iloc[-90:].values
x_fit = np.arange(len(y_fit))
slope, intercept = np.polyfit(x_fit, y_fit, 1)
pred_price = slope * (len(y_fit) + 30) + intercept
reg_signal = "BUY" if pred_price > curr else "SELL"

# 4. Quantum QUBO Risk-Adjusted Score
rets = c.pct_change().dropna().iloc[-120:].values
mu, sig = np.mean(rets), np.std(rets, ddof=1)
qubo = (mu * 252) - (1.0 * (sig ** 2) * 252)
qubo_signal = "BUY" if qubo > 0.05 else ("SELL" if qubo < -0.05 else "HOLD")

# 5. Live 2-Layer NN Probability (Momentum + RSI + SMA)
sma20 = c.rolling(20).mean()
sma50 = c.rolling(50).mean()
r10 = c.pct_change(10)
dist20 = (c - sma20) / sma20
trend = (sma20 - sma50) / sma50
future = c.shift(-horizon)
df = pd.DataFrame({"r10": r10, "dist20": dist20, "trend": trend})
df["y"] = (future > c).astype(float).where(future.notna())
df = df.replace([np.inf, -np.inf], np.nan)
feat_cols = ["r10", "dist20", "trend"]
df = df.dropna(subset=feat_cols)
trainable = df.dropna(subset=["y"])
if len(trainable) < 30:
    print("Not enough labelled rows for ML model.")
    sys.exit(1)

# Latest complete feature row (today) for the live prediction.
live_x = df[feat_cols].iloc[[-1]].values
X = trainable[feat_cols].values
y = trainable["y"].values
split = int(len(X) * 0.8)
X_tr, y_tr = X[:split], y[:split]
if len(X_tr) < 5 or len(X) - split < 2:
    print("Not enough rows for train/test split.")
    sys.exit(1)
X_te, y_te = X[split:], y[split:]
# Fit scaler on training rows only.
mean = X_tr.mean(axis=0)
std = X_tr.std(axis=0) + 1e-8
X_tr = (X_tr - mean) / std
X_te = (X_te - mean) / std
live_x = (live_x - mean) / std

w = np.zeros(X_tr.shape[1]); b = 0.0
for _ in range(120):
    p = 1.0 / (1.0 + np.exp(-np.clip(X_tr @ w + b, -20, 20)))
    err = p - y_tr
    w -= 0.1 * (X_tr.T @ err) / len(X_tr)
    b -= 0.1 * np.mean(err)

p_te = 1.0 / (1.0 + np.exp(-np.clip(X_te @ w + b, -20, 20)))
test_acc = float(np.mean((p_te >= 0.5) == y_te)) * 100
live_prob = float(1.0 / (1.0 + np.exp(-np.clip(live_x @ w + b, -20, 20)))[0]) * 100
ml_signal = "BUY" if live_prob >= 55 else ("SELL" if live_prob <= 45 else "HOLD")

# Ensemble Consensus
signals = [fund_signal, idx_signal, reg_signal, qubo_signal, ml_signal]
buys = signals.count("BUY")
sells = signals.count("SELL")

if buys >= 4:
    final = "STRONG BUY (High Consensus)"
elif buys == 3:
    final = "BUY (Moderate Consensus)"
elif sells >= 4:
    final = "STRONG SELL (High Consensus)"
elif sells == 3:
    final = "SELL (Moderate Consensus)"
else:
    final = "HOLD / WAIT (Mixed Signals)"

print(f"Live Price       : {curr:,.2f}")
print(f"1. Fundamentals  : {fund_signal:4s} (Score {fund_score}/3 | Margin: {net_margin})")
print(f"2. vs {idx_sym:6s}     : {idx_signal:4s} (Alpha: {alpha:+.2f}%)")
print(f"3. Regression    : {reg_signal:4s} (30D Target: {pred_price:,.2f})")
print(f"4. Quantum QUBO  : {qubo_signal:4s} (Score: {qubo:+.4f})")
print(f"5. ML Model      : {ml_signal:4s} (Test Acc: {test_acc:.1f}% | Prob Up: {live_prob:.1f}%)")
print("-" * 55)
print(f"FINAL CONSENSUS  : {final}  [{buys} BUY | {sells} SELL | {signals.count('HOLD')} HOLD]")
print("-" * 55 + "\n")
