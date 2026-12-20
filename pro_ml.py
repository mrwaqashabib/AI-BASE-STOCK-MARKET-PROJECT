import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from validators import clean_ohlcv


def build_features(df: pd.DataFrame, horizon: int = 20) -> pd.DataFrame:
    d = clean_ohlcv(df)
    if d.empty or len(d) < 2:
        return pd.DataFrame()
    close = d["Close"]
    vol = d["Volume"] if "Volume" in d.columns else pd.Series(1.0, index=d.index)

    d["ret_1d"] = close.pct_change(1)
    d["ret_5d"] = close.pct_change(5)
    d["ret_10d"] = close.pct_change(10)
    d["ret_20d"] = close.pct_change(20)

    d["sma_20"] = close.rolling(20).mean()
    d["sma_50"] = close.rolling(50).mean()
    d["dist_sma20"] = (close / d["sma_20"]) - 1.0
    d["dist_sma50"] = (close / d["sma_50"]) - 1.0
    d["ma_cross"] = (d["sma_20"] / d["sma_50"]) - 1.0

    d["vol_10"] = d["ret_1d"].rolling(10).std()
    d["vol_20"] = d["ret_1d"].rolling(20).std()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    d["rsi_14"] = 100 - (100 / (1 + (gain / loss)))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    d["macd"] = ema12 - ema26
    d["macd_signal"] = d["macd"].ewm(span=9, adjust=False).mean()
    d["macd_hist"] = d["macd"] - d["macd_signal"]
    d["vol_ratio"] = vol / vol.rolling(20).mean().replace(0, np.nan)

    d["future_close"] = close.shift(-horizon)
    future_ret = (d["future_close"] / close) - 1.0
    d["future_ret"] = future_ret
    # Unknown future -> NaN target (not a fake 0/down label).
    d["target"] = (future_ret > 0).astype(float).where(future_ret.notna())
    return d


def train_and_predict_ensemble(hist: pd.DataFrame, horizon: int = 20) -> dict:
    hist = clean_ohlcv(hist)
    if hist.empty:
        return {"ok": False, "error": "No valid price history after validation."}
    horizon = max(1, int(horizon)) if isinstance(horizon, (int, float)) else 20
    df = build_features(hist, horizon=horizon)
    if df.empty:
        return {"ok": False, "error": "Could not build features from the supplied history."}
    feat_cols = [
        "ret_1d", "ret_5d", "ret_10d", "ret_20d",
        "dist_sma20", "dist_sma50", "ma_cross",
        "vol_10", "vol_20", "rsi_14",
        "macd", "macd_signal", "macd_hist", "vol_ratio",
    ]
    df_clean = df.replace([np.inf, -np.inf], np.nan).dropna(subset=feat_cols + ["target"]).copy()
    if len(df_clean) < 250:
        return {"ok": False, "error": "Not enough history for honest walk-forward validation (need 250+ trading days)."}

    X = df_clean[feat_cols].values
    y = df_clean["target"].astype(int).values

    # Purged Walk-Forward Validation (prevents overlapping label leakage)
    n_splits = 4
    n = len(df_clean)
    fold_size = n // (n_splits + 2)
    fold_accs, base_accs = [], []

    for i in range(n_splits):
        train_end = (i + 2) * fold_size
        test_start = train_end + horizon  # purge gap = horizon
        test_end = min(test_start + fold_size, n)
        if test_end - test_start < 20:
            continue

        X_tr, y_tr = X[:train_end], y[:train_end]
        X_te, y_te = X[test_start:test_end], y[test_start:test_end]
        if len(np.unique(y_tr)) < 2 or len(y_te) == 0:
            continue

        m_xgb = xgb.XGBClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric="logloss",
        )
        m_rf = RandomForestClassifier(n_estimators=150, max_depth=5, random_state=42, n_jobs=-1)
        m_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

        m_xgb.fit(X_tr, y_tr)
        m_rf.fit(X_tr, y_tr)
        m_lr.fit(X_tr, y_tr)

        p_te = (
            0.50 * m_xgb.predict_proba(X_te)[:, 1]
            + 0.30 * m_rf.predict_proba(X_te)[:, 1]
            + 0.20 * m_lr.predict_proba(X_te)[:, 1]
        )
        preds = (p_te >= 0.5).astype(int)
        fold_accs.append(accuracy_score(y_te, preds))
        base_accs.append(float(np.mean(y_te == 1)))  # "Always UP" baseline

    test_acc = float(np.mean(fold_accs)) * 100.0 if fold_accs else 50.0
    baseline_acc = float(np.mean(base_accs)) * 100.0 if base_accs else 50.0
    beats_baseline = test_acc > max(52.0, baseline_acc + 1.0)

    if len(np.unique(y)) < 2:
        return {"ok": False, "error": "Target has only one class in this window — cannot train a classifier."}

    # Final fit for live probability
    m_xgb = xgb.XGBClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric="logloss",
    )
    m_rf = RandomForestClassifier(n_estimators=150, max_depth=5, random_state=42, n_jobs=-1)
    m_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    m_xgb.fit(X, y)
    m_rf.fit(X, y)
    m_lr.fit(X, y)

    latest_frame = df.replace([np.inf, -np.inf], np.nan).dropna(subset=feat_cols)
    if latest_frame.empty:
        return {"ok": False, "error": "No complete feature row available for the live prediction."}
    latest_row = latest_frame.iloc[[-1]][feat_cols].values
    prob_up = float(
        0.50 * m_xgb.predict_proba(latest_row)[:, 1][0]
        + 0.30 * m_rf.predict_proba(latest_row)[:, 1][0]
        + 0.20 * m_lr.predict_proba(latest_row)[:, 1][0]
    ) * 100.0

    # Confidence Gate: never force BUY/SELL on noise
    if not beats_baseline:
        signal = "HOLD / NO SIGNAL"
        reason = f"Model ({test_acc:.1f}%) did not beat baseline ({baseline_acc:.1f}%). Refusing to guess."
    elif prob_up >= 60.0:
        signal = "BUY"
        reason = f"Model beat baseline ({test_acc:.1f}% vs {baseline_acc:.1f}%) with strong upward edge."
    elif prob_up <= 40.0:
        signal = "SELL / AVOID"
        reason = f"Model beat baseline ({test_acc:.1f}% vs {baseline_acc:.1f}%) with strong downward edge."
    else:
        signal = "HOLD"
        reason = f"Probability ({prob_up:.1f}%) is too close to neutral (40%–60%)."

    curr_p = float(hist["Close"].iloc[-1])
    vol_series = df["vol_20"].replace([np.inf, -np.inf], np.nan).dropna()
    vol_20 = float(vol_series.iloc[-1]) if not vol_series.empty else 0.0
    if not np.isfinite(vol_20) or vol_20 <= 0:
        vol_20 = 0.0
    exp_ret = (prob_up - 50.0) / 50.0 * vol_20 * np.sqrt(horizon)
    exp_ret = float(np.clip(exp_ret, -0.6, 0.6))
    pred_p = curr_p * (1.0 + exp_ret)

    return {
        "ok": True,
        "signal": signal,
        "reason": reason,
        "prob_up": prob_up,
        "prob_down": 100.0 - prob_up,
        "test_acc": test_acc,
        "baseline_acc": baseline_acc,
        "beats_baseline": beats_baseline,
        "curr_price": curr_p,
        "pred_price": pred_p,
        "exp_change_pct": exp_ret * 100.0,
        "horizon": horizon,
    }


def make_live_chart(hist: pd.DataFrame, ticker: str, pred_price: float | None = None, horizon: int = 20):
    df = hist.copy()
    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.05, row_heights=[0.75, 0.25]
    )
    fig.add_trace(
        go.Candlestick(
            x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
            name=ticker, increasing_line_color="#00C805", decreasing_line_color="#FF3B30"
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA20"], name="20-Day Avg", line=dict(color="#38BDF8", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA50"], name="50-Day Avg", line=dict(color="#F59E0B", width=1.4)), row=1, col=1)
    if pred_price is not None:
        future_dt = df.index[-1] + pd.Timedelta(days=int(horizon * 1.4))
        fig.add_trace(
            go.Scatter(
                x=[df.index[-1], future_dt],
                y=[float(df["Close"].iloc[-1]), float(pred_price)],
                mode="lines+markers",
                name=f"{horizon}D Estimate (not guaranteed)",
                line=dict(color="#A855F7", width=2.5, dash="dash"),
                marker=dict(size=8),
            ),
            row=1, col=1,
        )
    if "Volume" in df.columns:
        fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color="rgba(148,163,184,0.35)"), row=2, col=1)
    fig.update_layout(
        template="plotly_dark",
        height=520,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def make_prob_gauge(prob_up: float):
    color = "#00C805" if prob_up >= 60 else ("#FF3B30" if prob_up <= 40 else "#F59E0B")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_up,
            number={"suffix": "%", "font": {"size": 28}},
            title={"text": "Chance Price Goes UP", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 40], "color": "rgba(255,59,48,0.2)"},
                    {"range": [40, 60], "color": "rgba(245,158,11,0.2)"},
                    {"range": [60, 100], "color": "rgba(0,200,5,0.2)"},
                ],
                "threshold": {"line": {"color": "white", "width": 2}, "thickness": 0.75, "value": 50},
            },
        )
    )
    fig.update_layout(template="plotly_dark", height=220, margin=dict(l=15, r=15, t=40, b=10))
    return fig


def make_accuracy_bar(test_acc: float, baseline_acc: float):
    fig = go.Figure(
        data=[
            go.Bar(name="Always-UP Baseline", x=["Baseline"], y=[baseline_acc], marker_color="#64748B", text=[f"{baseline_acc:.1f}%"], textposition="auto"),
            go.Bar(name="ML Ensemble", x=["ML Model"], y=[test_acc], marker_color="#00C805" if test_acc > baseline_acc else "#FF3B30", text=[f"{test_acc:.1f}%"], textposition="auto"),
        ]
    )
    fig.update_layout(
        template="plotly_dark",
        title={"text": "Accuracy vs Baseline", "font": {"size": 14}},
        yaxis={"range": [0, 100], "title": "%"},
        height=220,
        margin=dict(l=15, r=15, t=40, b=15),
        showlegend=False,
    )
    return fig


def make_price_compare_bar(curr_p: float, pred_p: float, horizon: int):
    color = "#00C805" if pred_p >= curr_p else "#FF3B30"
    fig = go.Figure(
        data=[
            go.Bar(
                x=["Current Price", f"Target ({horizon}D)"],
                y=[curr_p, pred_p],
                marker_color=["#38BDF8", color],
                text=[f"{curr_p:,.2f}", f"{pred_p:,.2f}"],
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        template="plotly_dark",
        title={"text": f"Price Projection ({horizon}D)", "font": {"size": 14}},
        height=220,
        margin=dict(l=15, r=15, t=40, b=15),
        showlegend=False,
    )
    return fig
