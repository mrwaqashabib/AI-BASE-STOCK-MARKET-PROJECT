"""
data_engine.py — resilient market-data access.

Yahoo Finance is flaky: it rate-limits (HTTP 429), returns empty frames, drops
columns, and sometimes hands back MultiIndex columns. Every function here
validates and repairs what it receives, retries with several periods, falls
back to `yf.download`, and caches results briefly so a Streamlit rerun does not
hammer the API.
"""

from __future__ import annotations

import time

import pandas as pd
import yfinance as yf

from validators import (
    clean_ohlcv,
    normalise_news,
    normalise_ticker,
    safe_float,
    safe_str,
)

SEARCH_COLUMNS = ["Symbol", "Name", "Exchange", "Type"]
PERIODS = ("1y", "2y", "5y", "6mo", "3mo", "1mo", "5d")
CACHE_TTL = 120  # seconds
_CACHE: dict[tuple, tuple[float, object]] = {}


def _cache_get(key: tuple):
    hit = _CACHE.get(key)
    if hit and (time.time() - hit[0]) < CACHE_TTL:
        return hit[1]
    return None


def _cache_set(key: tuple, value):
    if len(_CACHE) > 256:
        _CACHE.clear()
    _CACHE[key] = (time.time(), value)
    return value


def search_global_stocks(query, max_results=12):
    """Ticker/company search that always returns a DataFrame with stable columns."""
    text = safe_str(query)
    if not text:
        return pd.DataFrame(columns=SEARCH_COLUMNS)

    key = ("search", text.lower(), int(max_results))
    cached = _cache_get(key)
    if cached is not None:
        return cached.copy()

    rows, seen = [], set()
    try:
        search = yf.Search(text, max_results=max_results)
        for quote in (getattr(search, "quotes", None) or []):
            if not isinstance(quote, dict):
                continue
            sym = normalise_ticker(quote.get("symbol"))
            if not sym or sym in seen:
                continue
            seen.add(sym)
            rows.append({
                "Symbol": sym,
                "Name": safe_str(quote.get("shortname")) or safe_str(quote.get("longname")) or sym,
                "Exchange": safe_str(quote.get("exchange"), "N/A"),
                "Type": safe_str(quote.get("quoteType"), "N/A"),
            })
    except Exception:
        rows = []

    # Fallback: treat the raw text as a ticker so search never dead-ends.
    if not rows:
        sym = normalise_ticker(text)
        if sym:
            rows.append({"Symbol": sym, "Name": sym, "Exchange": "N/A", "Type": "N/A"})

    return _cache_set(key, pd.DataFrame(rows, columns=SEARCH_COLUMNS)).copy()


def fetch_history(ticker, min_rows=20, periods=None):
    """
    Validated OHLCV history for any ticker.

    Tries progressively longer periods, then a plain `yf.download` fallback.
    Returns `(DataFrame, issues)`. The frame is empty (never None) when Yahoo
    has nothing usable, and `issues` explains why.
    """
    sym = normalise_ticker(ticker)
    if not sym:
        return pd.DataFrame(), ["No valid ticker supplied."]

    period_list = tuple(periods) if periods else PERIODS
    key = ("hist", sym, int(min_rows), period_list)
    cached = _cache_get(key)
    if cached is not None:
        frame, issues = cached
        return frame.copy(), list(issues)

    issues: list[str] = []
    best = pd.DataFrame()
    best_issues: list[str] = []

    for period in period_list:
        try:
            raw = yf.Ticker(sym).history(period=period, auto_adjust=True)
        except Exception as exc:  # rate limit, network, delisted...
            issues.append(f"{period}: {type(exc).__name__}")
            continue

        cleaned = clean_ohlcv(raw)
        if len(cleaned) > len(best):
            best = cleaned
        if len(cleaned) >= min_rows:
            break

    if len(best) < min_rows:
        try:
            raw = yf.download(sym, period="2y", auto_adjust=True, progress=False)
            cleaned = clean_ohlcv(raw)
            if len(cleaned) > len(best):
                best = cleaned
        except Exception as exc:
            issues.append(f"download: {type(exc).__name__}")

    if best.empty:
        best_issues = ["No price history available for this symbol."]
    elif len(best) < min_rows:
        best_issues = [f"Only {len(best)} trading day(s) available (wanted {min_rows})."]

    if issues and best.empty:
        best_issues = best_issues or []
        best_issues.append("Yahoo Finance did not respond with usable data.")

    _cache_set(key, (best, best_issues))
    return best.copy(), list(best_issues)


def latest_price(ticker):
    """Last valid close, or None. Never raises."""
    hist, _ = fetch_history(ticker, min_rows=2)
    if hist.empty:
        return None
    return safe_float(hist["Close"].iloc[-1])


def _fill(info: dict, key: str, value) -> None:
    """Set a key only when it is currently missing or invalid."""
    current = info.get(key)
    if key in ("longName", "shortName", "currency", "sector", "industry"):
        if not safe_str(current):
            info[key] = value
    elif not isinstance(current, bool) and safe_float(current) is None:
        info[key] = value


def get_company_details(ticker):
    """
    Returns `(info, hist, news)`.

    - `info` is always a dict, back-filled from price history when Yahoo's
      quoteSummary is missing (very common on PSX / small caps).
    - `hist` is always a validated OHLCV DataFrame (may be empty).
    - `news` is always a list of {title, link, publisher} dicts.
    """
    sym = normalise_ticker(ticker)
    if not sym:
        return {}, pd.DataFrame(), []

    hist, _issues = fetch_history(sym, min_rows=20)

    info: dict = {}
    try:
        raw_info = yf.Ticker(sym).info
        if isinstance(raw_info, dict):
            info = dict(raw_info)
    except Exception:
        info = {}

    if not hist.empty:
        closes = hist["Close"]
        curr = safe_float(closes.iloc[-1])
        if curr:
            _fill(info, "regularMarketPrice", curr)
            _fill(info, "previousClose", safe_float(closes.iloc[-2], curr))
            _fill(info, "fiftyTwoWeekHigh", safe_float(closes.tail(252).max(), curr))
            _fill(info, "fiftyTwoWeekLow", safe_float(closes.tail(252).min(), curr))
        _fill(info, "currency", "USD")
        _fill(info, "longName", sym)

    news_raw = []
    try:
        news_raw = yf.Ticker(sym).news or []
    except Exception:
        news_raw = []

    return info, hist, normalise_news(news_raw, limit=8)


def get_returns_matrix(tickers, period="1y"):
    """Aligned close matrix + returns for a basket of tickers (validated)."""
    symbols = [t for t in (normalise_ticker(x) for x in (tickers or [])) if t]
    if not symbols:
        return pd.DataFrame(), pd.DataFrame()

    closes = {}
    for sym in symbols:
        hist, _ = fetch_history(sym, min_rows=20)
        if not hist.empty:
            closes[sym] = hist["Close"]

    if len(closes) < 2:
        return pd.DataFrame(), pd.DataFrame()

    data = pd.DataFrame(closes).sort_index().ffill().dropna()
    if len(data) < 15:
        return pd.DataFrame(), pd.DataFrame()
    return data, data.pct_change().dropna()
