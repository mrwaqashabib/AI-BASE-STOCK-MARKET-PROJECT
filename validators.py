"""
validators.py — shared "never trust the input" helpers.

Every helper here is total: it never raises on bad/missing input. It returns
the best valid value it can, and appends a human-readable note to `issues`
(optional list) so the UI can tell the user what had to be repaired.

Used by data_engine.py, app.py, pro_ml.py, quantum_*.py and ledger_wallet.py.
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable

import numpy as np
import pandas as pd

TICKER_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=^]{0,14}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")

OHLCV_COLUMNS = ("Open", "High", "Low", "Close", "Volume")


# --------------------------------------------------------------------------- #
# scalar validation
# --------------------------------------------------------------------------- #
def is_number(value: Any) -> bool:
    """True only for a real, finite number (bools and NaN/inf rejected)."""
    if isinstance(value, bool) or value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def safe_float(value: Any, default: float | None = None) -> float | None:
    """Best-effort float. Handles '1,234.5', '12%', numpy scalars, NaN/inf."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "").replace("%", "").replace("$", "")
        if cleaned in ("", "-", "N/A", "n/a", "None", "null"):
            return default
        value = cleaned
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(out):
        return default
    return out


def safe_int(value: Any, default: int | None = None) -> int | None:
    out = safe_float(value)
    if out is None:
        return default
    try:
        return int(out)
    except (TypeError, ValueError, OverflowError):
        return default


def safe_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    text = str(value).strip()
    return text if text and text.lower() not in ("nan", "none", "null") else default


def clamp(value: Any, lo: float, hi: float, default: float | None = None) -> float | None:
    out = safe_float(value)
    if out is None:
        return default
    return max(lo, min(hi, out))


def normalise_ticker(value: Any, issues: list[str] | None = None) -> str:
    """Uppercase/trim a ticker and reject anything that could poison a query."""
    ticker = safe_str(value).upper().replace(" ", "")
    if not ticker:
        _note(issues, "Ticker is empty.")
        return ""
    if not TICKER_RE.match(ticker):
        _note(issues, f"Ignoring invalid ticker '{ticker}'.")
        return ""
    return ticker


def normalise_email(value: Any) -> str:
    email = safe_str(value).lower()
    return email if EMAIL_RE.match(email) else ""


def _note(issues: list[str] | None, message: str) -> None:
    if issues is not None and message not in issues:
        issues.append(message)


# --------------------------------------------------------------------------- #
# market data validation
# --------------------------------------------------------------------------- #
def clean_ohlcv(raw: Any, min_rows: int = 2, issues: list[str] | None = None) -> pd.DataFrame:
    """
    Turn whatever Yahoo (or a CSV) handed us into a valid OHLCV frame.

    Repairs performed: MultiIndex columns flattened, index parsed to datetime,
    numeric coercion, inf -> NaN, non-positive prices dropped, duplicate dates
    collapsed, missing O/H/L/Volume synthesised, High<Low swapped, negative
    volume zeroed, sorted ascending.
    """
    if not isinstance(raw, pd.DataFrame) or raw.empty:
        _note(issues, "No price rows returned.")
        return pd.DataFrame(columns=list(OHLCV_COLUMNS))

    df = raw.copy()

    # yfinance can return a MultiIndex (Price, Ticker) for single downloads
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(c[0]) for c in df.columns]

    df.columns = [str(c).strip() for c in df.columns]

    # find the close column whatever it is called
    close_col = _find_column(df, ("close", "adj close", "adjclose", "price", "last"))
    if close_col is None:
        _note(issues, "Price data has no Close column.")
        return pd.DataFrame(columns=list(OHLCV_COLUMNS))
    if close_col != "Close":
        df = df.rename(columns={close_col: "Close"})

    for col in OHLCV_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df[df["Close"].notna() & (df["Close"] > 0)]

    # index -> unique, sorted, tz-naive calendar dates (keep the exchange-local
    # date; converting to UTC would shift Asian markets onto the previous day).
    # Integer/Range indexes are synthetic row ids, not dates: don't collapse them.
    orig_index = df.index
    try:
        if isinstance(orig_index, pd.RangeIndex) or pd.api.types.is_integer_dtype(orig_index):
            df.index = pd.RangeIndex(len(df))
        else:
            idx = pd.to_datetime(orig_index, errors="coerce")
            if getattr(idx, "tz", None) is not None:
                idx = idx.tz_localize(None)
            df.index = idx.normalize()
    except Exception:
        _note(issues, "Price index could not be parsed as dates.")
        df.index = pd.RangeIndex(len(df))
    df = df[~pd.isna(df.index)]
    df = df[~df.index.duplicated(keep="last")].sort_index()

    if df.empty:
        _note(issues, "No valid positive prices after cleaning.")
        return pd.DataFrame(columns=list(OHLCV_COLUMNS))

    close = df["Close"]
    if "Open" not in df.columns or df["Open"].isna().all():
        df["Open"] = close
        _note(issues, "Open price missing — filled from Close.")
    else:
        df["Open"] = df["Open"].fillna(close)

    if "High" not in df.columns or df["High"].isna().all():
        df["High"] = df[["Open", "Close"]].max(axis=1)
        _note(issues, "High price missing — derived from Open/Close.")
    else:
        df["High"] = df["High"].fillna(df[["Open", "Close"]].max(axis=1))

    if "Low" not in df.columns or df["Low"].isna().all():
        df["Low"] = df[["Open", "Close"]].min(axis=1)
        _note(issues, "Low price missing — derived from Open/Close.")
    else:
        df["Low"] = df["Low"].fillna(df[["Open", "Close"]].min(axis=1))

    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    else:
        df["Volume"] = df["Volume"].fillna(0.0).clip(lower=0.0)

    # High must be >= max(Open, Close) and Low <= min(Open, Close)
    bad_high = df["High"] < df[["Open", "Close"]].max(axis=1)
    bad_low = df["Low"] > df[["Open", "Close"]].min(axis=1)
    if bad_high.any() or bad_low.any():
        df.loc[bad_high, "High"] = df.loc[bad_high, ["Open", "Close"]].max(axis=1)
        df.loc[bad_low, "Low"] = df.loc[bad_low, ["Open", "Close"]].min(axis=1)
        _note(issues, "Repaired inconsistent High/Low values.")

    if len(df) < min_rows:
        _note(issues, f"Only {len(df)} valid price row(s); {min_rows} preferred.")

    return df[list(OHLCV_COLUMNS)]


def _find_column(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for name in candidates:
        if name in lookup:
            return lookup[name]
    return None


def clean_prices(raw: Any, min_rows: int = 2, issues: list[str] | None = None) -> pd.Series:
    """Validated Close-price series (never raises, may be empty)."""
    df = clean_ohlcv(raw, min_rows=min_rows, issues=issues)
    if df.empty:
        return pd.Series(dtype=float)
    series = pd.to_numeric(df["Close"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return series[series > 0].sort_index()


def returns_from_prices(prices: pd.Series, issues: list[str] | None = None) -> pd.Series:
    """Finite daily returns only (drops zero/negative denominators)."""
    if not isinstance(prices, pd.Series) or len(prices) < 2:
        _note(issues, "Not enough prices to compute returns.")
        return pd.Series(dtype=float)
    prev = prices.shift(1)
    rets = (prices - prev) / prev.where(prev > 0)
    rets = rets.replace([np.inf, -np.inf], np.nan).dropna()
    return rets


def annualised_stats(prices: pd.Series, issues: list[str] | None = None) -> dict:
    """
    Mean/vol/Sharpe with every degenerate case handled.
    Returns annualised fractions (0.12 == 12%), not percentages.
    """
    rets = returns_from_prices(prices, issues)
    out = {
        "mu_daily": 0.0,
        "sigma_daily": 0.0,
        "ann_return": 0.0,
        "ann_vol": 0.0,
        "sharpe": 0.0,
        "n_returns": int(len(rets)),
        "reliable": False,
    }
    if len(rets) < 2:
        _note(issues, "Too few returns for risk statistics.")
        return out

    mu = safe_float(rets.mean(), 0.0)
    sigma = safe_float(rets.std(ddof=1), 0.0)
    out["mu_daily"] = mu or 0.0
    out["sigma_daily"] = sigma or 0.0
    out["ann_return"] = (mu or 0.0) * 252.0
    out["ann_vol"] = (sigma or 0.0) * math.sqrt(252.0)
    if sigma and sigma > 0:
        out["sharpe"] = (mu or 0.0) / sigma * math.sqrt(252.0)
    else:
        _note(issues, "Zero volatility — Sharpe set to 0.")
    out["reliable"] = len(rets) >= 30 and bool(sigma)
    return out


def z_to_probability(z: Any, lo: float = 1.0, hi: float = 99.0) -> float:
    """Normal CDF as a bounded percentage (never 0/100, never NaN)."""
    z = safe_float(z, 0.0) or 0.0
    p = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))) * 100.0
    return max(lo, min(hi, p))


def confidence_label(n_points: int, r2: float | None = None) -> str:
    """Coarse, honest confidence grade shown next to every prediction."""
    if n_points >= 250 and (r2 is None or r2 >= 0.30):
        return "High"
    if n_points >= 60:
        return "Medium"
    return "Low"


def linear_forecast(prices: pd.Series, fit_n: int = 90, horizon: int = 30) -> dict:
    """
    Least-squares trend forecast with guards.

    Returns slope/intercept/prediction/R2 and a `capped` flag. Extrapolated
    moves beyond +/-60% over the horizon are clamped, because a straight line
    through 90 noisy days is not a price target.
    """
    out = {"slope": 0.0, "intercept": 0.0, "pred": None, "r2": 0.0, "capped": False}
    if not isinstance(prices, pd.Series) or prices.empty:
        return out

    y = prices.tail(max(2, int(fit_n))).to_numpy(dtype=float)
    y = y[np.isfinite(y)]
    if len(y) < 2:
        return out

    x = np.arange(len(y), dtype=float)
    try:
        slope, intercept = np.polyfit(x, y, 1)
    except Exception:
        return out

    slope = safe_float(slope, 0.0) or 0.0
    intercept = safe_float(intercept, 0.0) or 0.0
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    pred = slope * (len(y) - 1 + max(1, int(horizon))) + intercept
    curr = float(y[-1])
    if not math.isfinite(pred):
        pred = curr
    # clamp absurd extrapolations to +/-60% of the last price
    low, high = curr * 0.4, curr * 1.6
    if pred < low or pred > high:
        pred = max(low, min(high, pred))
        out["capped"] = True

    out.update({"slope": slope, "intercept": intercept, "pred": pred, "r2": max(0.0, min(1.0, r2))})
    return out


def normalise_news(raw: Any, limit: int = 8) -> list[dict]:
    """
    Flatten Yahoo Finance's two news schemas into [{title, link, publisher}].
    Missing keys can never raise here.
    """
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        content = item.get("content") if isinstance(item.get("content"), dict) else {}
        title = safe_str(item.get("title")) or safe_str(content.get("title"))
        if not title:
            continue
        link = (
            safe_str(item.get("link"))
            or safe_str(content.get("canonicalUrl", {}).get("url") if isinstance(content.get("canonicalUrl"), dict) else "")
            or safe_str(item.get("url"))
            or "#"
        )
        provider = content.get("provider") if isinstance(content.get("provider"), dict) else {}
        publisher = (
            safe_str(item.get("publisher"))
            or safe_str(provider.get("displayName"))
            or "Yahoo Finance"
        )
        out.append({"title": title, "link": link, "publisher": publisher})
        if len(out) >= limit:
            break
    return out


def validate_frame(df: Any, required: Iterable[str], min_rows: int = 1, issues: list[str] | None = None) -> pd.DataFrame:
    """Generic guard for tabular results before they reach the UI."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        _note(issues, "Empty table.")
        return pd.DataFrame(columns=list(required))
    missing = [c for c in required if c not in df.columns]
    if missing:
        _note(issues, f"Table missing column(s): {', '.join(missing)}.")
        for col in missing:
            df = df.assign(**{col: np.nan})
    if len(df) < min_rows:
        _note(issues, f"Only {len(df)} row(s) available.")
    return df
