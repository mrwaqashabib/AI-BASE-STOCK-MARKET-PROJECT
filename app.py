import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import financedatabase as fd
import plotly.graph_objects as go
import math
from data_engine import search_global_stocks, get_company_details, fetch_history
from paper_trading import load_trades, record_trade, clear_trades
from validators import (
    annualised_stats,
    clean_prices,
    clamp,
    confidence_label,
    linear_forecast,
    normalise_ticker,
    returns_from_prices,
    safe_float,
    safe_str,
    z_to_probability,
)

st.set_page_config(page_title="Yahoo Finance Clone — Quantum Math Terminal", layout="wide")

from auth import auth_sidebar_controls
auth_sidebar_controls()

# --- User Dashboard, Tokenized Card & Blockchain Ledger ---
from ledger_wallet import render_wallet_and_dashboard
if st.sidebar.checkbox("Open My Dashboard / Card Wallet", value=False):
    if not st.session_state.get("authenticated"):
        st.warning("Please log in to open your dashboard / card wallet.")
        st.stop()
    render_wallet_and_dashboard(st.session_state.get("auth_user"))
    st.stop()



# Hide Streamlit heading anchor/link icons permanently
st.markdown("""
<style>
[data-testid="stHeaderActionElements"] { display: none !important; }
a.anchor-link { display: none !important; }
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
    .stApp { background-color: #0b0e11; color: #f0f2f5; }
    .yf-logo { font-size: 26px; font-weight: 800; color: #7e57c2; }
    .yf-logo span { color: #ffffff; font-weight: 600; }
    .yf-card {
        background-color: #14181f; border: 1px solid #22262c;
        border-radius: 8px; padding: 12px; margin-bottom: 10px;
    }
    .yf-pos { color: #00b894; font-weight: 600; font-size: 12px; }
    .yf-neg { color: #ff5b5b; font-weight: 600; font-size: 12px; }
    .yf-news-box {
        background-color: #14181f; border: 1px solid #22262c;
        border-radius: 8px; padding: 14px; margin-bottom: 10px;
    }
    .yf-news-box a { color: #ffffff; text-decoration: none; font-weight: 700; font-size: 15px; }
    .yf-news-box a:hover { color: #7e57c2; }
</style>
""", unsafe_allow_html=True)

COUNTRY_SUFFIX = {
    "Pakistan": ".KA",
    "India": ".NS",
    "Saudi Arabia": ".SR",
    "United Kingdom": ".L",
    "Germany": ".DE",
    "Japan": ".T",
    "United States": "",
    "Canada": ".TO",
    "Australia": ".AX",
    "China": ".SS",
    "Hong Kong": ".HK",
}

def get_benchmark_index(symbol):
    sym = symbol.upper()
    if sym.endswith(".KA"):
        return ("KSE 100", "^KSE")
    if sym.endswith(".NS") or sym.endswith(".BO"):
        return ("NIFTY 50", "^NSEI")
    if sym.endswith(".L"):
        return ("FTSE 100", "^FTSE")
    if sym.endswith(".DE"):
        return ("DAX", "^GDAXI")
    if sym.endswith(".T"):
        return ("Nikkei 225", "^N225")
    if sym.endswith(".HK"):
        return ("Hang Seng", "^HSI")
    if sym.endswith(".TO"):
        return ("TSX", "^GSPTSE")
    if sym.endswith(".AX"):
        return ("ASX 200", "^AXJO")
    if sym.endswith(".SR"):
        return ("TASI", "^TASI.SR")
    return ("S&P 500 (World Benchmark)", "^GSPC")

if "portfolio" not in st.session_state:
    st.session_state.portfolio = []
if "active_ticker" not in st.session_state:
    st.session_state.active_ticker = "AAPL"
if "page" not in st.session_state:
    st.session_state.page = "Home"
if "show_analysis" not in st.session_state:
    st.session_state.show_analysis = False

# ---------------- FAST MATH + QUANTUM-STYLE ANALYSIS ENGINE ----------------
def run_fast_math_quantum(hist, info, risk_level="Medium"):
    """
    Quantum-style scoring engine with built-in validation.

    Never returns None and never raises on bad data: always returns a dict
    with `ok`, `issues`, `confidence` and best-effort metrics so the UI can
    render a degraded-but-valid result instead of crashing or showing nothing.
    """
    issues: list[str] = []
    info = info if isinstance(info, dict) else {}
    prices = clean_prices(hist, min_rows=2, issues=issues)
    n = len(prices)

    if n == 0:
        return {
            "ok": False, "issues": issues or ["No valid price data."],
            "data_points": 0, "confidence": "None", "forecast_capped": False,
            "curr": None, "pred_30d": None, "pred_move_pct": 0.0, "future_y": [],
            "prob_up": 50.0, "r2": 0.0, "ann_return": 0.0, "ann_vol": 0.0,
            "sharpe": 0.0, "t_stat": 0.0, "p_val": 1.0, "range_pos": 50.0,
            "qubo_energy": 0.0, "qubo_score": 0.0, "verdict": "NO DATA",
        }

    curr = float(prices.iloc[-1])
    stats = annualised_stats(prices, issues)
    mu, sigma = stats["mu_daily"], stats["sigma_daily"]

    # 30-day drift probability (clamped 1..99 so bad data cannot claim 100%)
    mu_30 = mu * 30.0
    sig_30 = sigma * math.sqrt(30.0)
    z = (mu_30 / sig_30) if sig_30 > 0 else 0.0
    prob_up = z_to_probability(z)

    # Trend forecast with guard against absurd extrapolation
    fc = linear_forecast(prices, fit_n=min(90, n), horizon=30)
    pred_30d = fc["pred"] if fc["pred"] is not None else curr
    pred_move_pct = ((pred_30d - curr) / curr) * 100.0 if curr > 0 else 0.0
    if fc["capped"]:
        issues.append("Forecast move was extreme and has been capped at +/-60%.")

    fit_len = min(90, n)
    future_x = np.arange(fit_len, fit_len + 30, dtype=float)
    future_y = fc["slope"] * future_x + fc["intercept"]

    # t-stat / two-sided p-value on daily returns
    rets = returns_from_prices(prices)
    t_stat, p_val = 0.0, 1.0
    if len(rets) >= 2 and sigma > 0:
        t_stat = mu / (sigma / math.sqrt(len(rets)))
        p_val = max(0.0, min(1.0, math.erfc(abs(t_stat) / math.sqrt(2.0))))

    # 52-week range: prefer Yahoo info, fall back to price history, keep sane
    high_52 = safe_float(info.get("fiftyTwoWeekHigh"))
    low_52 = safe_float(info.get("fiftyTwoWeekLow"))
    if high_52 is None or high_52 <= 0:
        high_52 = float(prices.tail(252).max())
    if low_52 is None or low_52 <= 0:
        low_52 = float(prices.tail(252).min())
    high_52 = max(high_52, curr)
    low_52 = min(low_52, curr)
    range_pos = ((curr - low_52) / (high_52 - low_52) * 100.0) if high_52 > low_52 else 50.0
    range_pos = max(0.0, min(100.0, range_pos))

    risk_lambda = {"Low": 1.8, "Medium": 1.0, "High": 0.45}.get(risk_level, 1.0)
    qubo_energy = (mu * 252.0) - (risk_lambda * (sigma ** 2) * 252.0)
    # Risk-adjusted score: normalize by annualized volatility so thresholds
    # are comparable across stocks.
    ann_vol_dec = max(stats["ann_vol"], 1e-6)
    qubo_score = qubo_energy / ann_vol_dec

    enough = n >= 20
    if not enough:
        issues.append(f"Only {n} price point(s) available — verdict downgraded (need 20+).")
        verdict = "HOLD (LOW DATA)"
    elif qubo_score > 0.45 and prob_up >= 55 and range_pos < 75:
        verdict = "STRONG BUY"
    elif qubo_score > 0.12 and range_pos <= 65:
        verdict = "BUY"
    elif range_pos >= 80 or (qubo_score < -0.15 and prob_up < 45):
        verdict = "SELL / WAIT"
    else:
        verdict = "HOLD"

    return {
        "ok": n >= 5,
        "issues": issues,
        "data_points": n,
        "confidence": confidence_label(n, fc["r2"]),
        "forecast_capped": fc["capped"],
        "curr": curr, "pred_30d": pred_30d, "pred_move_pct": pred_move_pct,
        "future_y": future_y, "prob_up": prob_up, "r2": fc["r2"],
        "ann_return": stats["ann_return"] * 100.0,
        "ann_vol": stats["ann_vol"] * 100.0,
        "sharpe": stats["sharpe"],
        "t_stat": t_stat, "p_val": p_val, "range_pos": range_pos,
        "qubo_energy": qubo_energy, "qubo_score": qubo_score, "verdict": verdict,
    }

# Top Logo + Global Search
top1, top2 = st.columns([1.4, 2.6])
with top1:
    st.markdown('<div class="yf-logo">yahoo/<span>finance</span></div>', unsafe_allow_html=True)
with top2:
    search_query = st.text_input(
        "Search", value="", placeholder="Search tickers, companies, or crypto (e.g., Apple, Tata, BTC-USD, SYS.KA)...",
        label_visibility="collapsed"
    )

if search_query.strip():
    results_df = search_global_stocks(search_query.strip(), max_results=10)
    if not results_df.empty:
        opts = [f"{r['Symbol']} — {r['Name']} ({r['Exchange']})" for _, r in results_df.iterrows()]
        choice = st.selectbox("Select Quote:", opts)
        st.session_state.active_ticker = choice.split(" — ")[0].strip()

# Clickable Top Navigation
nav_items = ["Home", "Markets", "News", "Calendar", "Crypto", "My Calculator"]
nav_cols = st.columns(len(nav_items))
for i, item in enumerate(nav_items):
    btn_type = "primary" if st.session_state.page == item else "secondary"
    if nav_cols[i].button(item, width="stretch", type=btn_type, key=f"nav_{item}"):
        st.session_state.page = item
        st.rerun()

st.divider()

@st.cache_data(ttl=120)
def fetch_quotes(symbol_list):
    rows = []
    for name, sym in symbol_list:
        try:
            h = yf.Ticker(sym).history(period="5d")
            if not h.empty:
                curr = float(h["Close"].iloc[-1])
                prev = float(h["Close"].iloc[-2]) if len(h) > 1 else curr
                diff = curr - prev
                pct = (diff / prev) * 100 if prev else 0.0
                rows.append({"Name": name, "Symbol": sym, "Price": round(curr, 2), "Change": round(diff, 2), "Change %": round(pct, 2)})
        except Exception:
            pass
    return rows

@st.cache_data(ttl=86400)
def load_countries():
    equities = fd.Equities()
    opts = equities.show_options()["country"] if hasattr(equities, "show_options") else fd.show_options("equities")["country"]
    countries = sorted([c for c in opts if isinstance(c, str)])
    for priority in ["United States", "India", "Saudi Arabia", "Pakistan"]:
        if priority not in countries:
            countries.insert(0, priority)
    return countries

@st.cache_data(ttl=3600)
def get_all_stocks_by_country(country_name):
    if country_name == "Pakistan":
        psx = [
            ("SYS.KA", "Systems Limited", "Technology", "PSX"),
            ("OGDC.KA", "Oil & Gas Development Co.", "Energy", "PSX"),
            ("MEBL.KA", "Meezan Bank Limited", "Banking", "PSX"),
            ("FFC.KA", "Fauji Fertilizer Company", "Fertilizer", "PSX"),
            ("MARI.KA", "Mari Energies Limited", "Energy", "PSX"),
            ("UBL.KA", "United Bank Limited", "Banking", "PSX"),
            ("LUCK.KA", "Lucky Cement Limited", "Cement", "PSX"),
            ("PPL.KA", "Pakistan Petroleum Limited", "Energy", "PSX"),
            ("MCB.KA", "MCB Bank Limited", "Banking", "PSX"),
            ("HBL.KA", "Habib Bank Limited", "Banking", "PSX"),
            ("ENGROH.KA", "Engro Holdings Limited", "Conglomerate", "PSX"),
            ("EFERT.KA", "Engro Fertilizers Limited", "Fertilizer", "PSX"),
            ("HUBC.KA", "Hub Power Company", "Power", "PSX"),
            ("PSO.KA", "Pakistan State Oil", "Energy", "PSX"),
            ("TRG.KA", "TRG Pakistan Limited", "Technology", "PSX"),
            ("BAFL.KA", "Bank Alfalah Limited", "Banking", "PSX"),
            ("BAHL.KA", "Bank AL Habib Limited", "Banking", "PSX"),
            ("AKBL.KA", "Askari Bank Limited", "Banking", "PSX"),
            ("NBP.KA", "National Bank of Pakistan", "Banking", "PSX"),
            ("FABL.KA", "Faysal Bank Limited", "Banking", "PSX"),
            ("INDU.KA", "Indus Motor Company", "Auto", "PSX"),
            ("MTL.KA", "Millat Tractors Limited", "Auto", "PSX"),
            ("SAZEW.KA", "Sazgar Engineering", "Auto", "PSX"),
            ("AIRLINK.KA", "Air Link Communication", "Technology", "PSX"),
            ("ABOT.KA", "Abbott Laboratories", "Pharma", "PSX"),
            ("NESTLE.KA", "Nestle Pakistan", "Food", "PSX"),
            ("ILP.KA", "Interloop Limited", "Textile", "PSX"),
            ("MLCF.KA", "Maple Leaf Cement", "Cement", "PSX"),
            ("DGKC.KA", "D.G. Khan Cement", "Cement", "PSX"),
            ("FCCL.KA", "Fauji Cement Company", "Cement", "PSX"),
        ]
        return pd.DataFrame(psx, columns=["Symbol", "Name", "Sector", "Exchange"])
    equities = fd.Equities()
    df = equities.select(country=country_name)
    if df.empty:
        return pd.DataFrame()
    df = df.reset_index().rename(columns={"symbol": "Symbol", "name": "Name", "sector": "Sector", "exchange": "Exchange"})
    cols = [c for c in ["Symbol", "Name", "Sector", "Exchange"] if c in df.columns]
    return df[cols].dropna(subset=["Symbol"]).reset_index(drop=True)

# Sidebar Settings (Budget starts at 0)
st.sidebar.header("Calculator Settings")
budget = st.sidebar.number_input("Enter Your Budget", min_value=0.0, value=0.0, step=100.0)
risk_level = st.sidebar.selectbox("Risk Tolerance", ["Low", "Medium", "High"], index=1)
st.sidebar.divider()
st.sidebar.subheader("My Watchlist")
if st.session_state.portfolio:
    for t in st.session_state.portfolio:
        c1, c2 = st.sidebar.columns([3, 1])
        if c1.button(t, key=f"wl_{t}", width="stretch"):
            st.session_state.active_ticker = t
            st.session_state.page = "Home"
            st.rerun()
        if c2.button("✕", key=f"rm_{t}"):
            st.session_state.portfolio.remove(t)
            st.rerun()
else:
    st.sidebar.info("Add stocks from Home or Markets.")

ticker = normalise_ticker(st.session_state.active_ticker) or "AAPL"
st.session_state.active_ticker = ticker
page = st.session_state.page

# ---------------- PAGE 1: HOME ----------------
if page == "Home":
    strip = fetch_quotes([
        ("S&P 500", "^GSPC"), ("Dow 30", "^DJI"), ("Nasdaq", "^IXIC"),
        ("VIX", "^VIX"), ("Bitcoin", "BTC-USD"), ("Gold", "GC=F")
    ])
    if strip:
        cols = st.columns(len(strip))
        for i, q in enumerate(strip):
            with cols[i]:
                cls = "yf-pos" if q["Change"] >= 0 else "yf-neg"
                st.markdown(f"""
                <div class="yf-card">
                    <b>{q['Name']}</b><br>
                    <span style="font-size:15px;font-weight:700;">{q['Price']:,.2f}</span><br>
                    <span class="{cls}">{q['Change']:+.2f} ({q['Change %']:+.2f}%)</span>
                </div>
                """, unsafe_allow_html=True)

    info, hist, news = get_company_details(ticker)
    if not hist.empty:
        res = run_fast_math_quantum(hist, info, risk_level)
        currency = safe_str(info.get("currency"), "USD")
        curr = float(hist["Close"].iloc[-1])
        prev = float(hist["Close"].iloc[-2]) if len(hist) > 1 else curr
        diff = curr - prev
        pct = (diff / prev) * 100 if prev else 0.0

        if res["issues"]:
            with st.expander(f"Data validation: {len(res['issues'])} item(s) auto-repaired", expanded=False):
                for issue in res["issues"]:
                    st.caption(f"- {issue}")

        left, right = st.columns([2.2, 1.1])
        with left:
            h1, h2 = st.columns([3, 1])
            with h1:
                st.subheader(f"{safe_str(info.get('longName'), ticker)} ({ticker})")
                st.metric("Live Price", f"{currency} {curr:,.2f}", f"{diff:+.2f} ({pct:+.2f}%)")
                st.caption(f"Verdict: **{res['verdict']}** · Confidence: **{res['confidence']}** · Data points: {res['data_points']}")
            with h2:
                if ticker not in st.session_state.portfolio:
                    if st.button("+ Add to Watchlist", type="primary", width="stretch"):
                        st.session_state.portfolio.append(ticker)
                        st.rerun()
                else:
                    st.success("In Watchlist")

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=hist.index, y=hist["Close"], mode="lines", name="Past & Current", line=dict(color="#00b894" if hist["Close"].iloc[-1] >= hist["Close"].iloc[0] else "#ff5b5b", width=2)))
            if res["ok"] and len(res["future_y"]):
                future_dates = pd.date_range(start=hist.index[-1] + pd.Timedelta(days=1), periods=len(res["future_y"]), freq="B")
                fig.add_trace(go.Scatter(x=future_dates, y=res["future_y"], mode="lines", name="30D Regression Forecast", line=dict(dash="dash", color="#3498db", width=2)))
            fig.update_layout(template="plotly_dark", height=360, paper_bgcolor="#14181f", plot_bgcolor="#14181f", margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, width="stretch")

            if st.button("Analyze", type="primary", width="stretch", key="btn_analyze_home"):
                st.session_state.show_analysis = True

            if st.session_state.show_analysis and res["ok"]:
                st.markdown("### Quantum Math & Profit/Loss Analysis")
                is_profit = hist["Close"].iloc[-1] >= hist["Close"].iloc[0]
                net_m = safe_float(info.get("profitMargins"))

                # Contrarian + Risk-Adjusted Strategy Logic
                if is_profit and res["range_pos"] >= 70:
                    strat_title = "SELL / TAKE PROFIT"
                    strat_color = "warning"
                    reason = (
                        f"Company is in PROFIT (+{((hist['Close'].iloc[-1]-hist['Close'].iloc[0])/hist['Close'].iloc[0]*100):.1f}%) "
                        f"and trading near its 52-week HIGH ({res['range_pos']:.1f}%). "
                        f"Risk/Volatility is {res['ann_vol']:.1f}%. Locking in profit reduces downside reversal risk."
                    )
                elif (not is_profit) and res["range_pos"] <= 40 and res["prob_up"] >= 45:
                    strat_title = "BUY THE DIP (LOW-PRICE OPPORTUNITY)"
                    strat_color = "success"
                    reason = (
                        f"Company is currently in LOSS/DIP near its 52-week LOW ({res['range_pos']:.1f}%). "
                        f"Regression 30D target is {currency} {res['pred_30d']:,.2f} ({res['pred_move_pct']:+.2f}%). "
                        f"Quantum QUBO Score is {res['qubo_energy']:+.3f} — favorable entry if you accept {res['ann_vol']:.1f}% volatility."
                    )
                elif not is_profit:
                    strat_title = "WAIT / HIGH RISK"
                    strat_color = "error"
                    reason = (
                        f"Company is in LOSS and downward momentum is still active (p-value = {res['p_val']:.4f}, "
                        f"Profit Prob. = {res['prob_up']:.1f}%). Avoid rushing in until trend stabilizes."
                    )
                else:
                    strat_title = "HOLD / ACCUMULATE"
                    strat_color = "info"
                    reason = (
                        f"Company is in steady PROFIT at mid-range ({res['range_pos']:.1f}% of 52W range). "
                        f"Sharpe Ratio: {res['sharpe']:.2f}, 30D Profit Probability: {res['prob_up']:.1f}%."
                    )

                if strat_color == "success":
                    st.success(f"**Strategy: {strat_title}** — {reason}")
                elif strat_color == "warning":
                    st.warning(f"**Strategy: {strat_title}** — {reason}")
                elif strat_color == "error":
                    st.error(f"**Strategy: {strat_title}** — {reason}")
                else:
                    st.info(f"**Strategy: {strat_title}** — {reason}")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Status", "IN PROFIT" if is_profit else "IN LOSS")
                m2.metric("Prob. Profit (30D)", f"{res['prob_up']:.1f}%")
                m3.metric("30D Target", f"{currency} {res['pred_30d']:,.2f}", f"{res['pred_move_pct']:+.2f}%")
                m4.metric("Risk (Ann. Vol)", f"{res['ann_vol']:.1f}%")

                st.markdown("#### Quick Budget & Shares Action")
                qa1, qa2, qa3 = st.columns([1.2, 1.2, 1])
                with qa1:
                    q_budget = st.number_input(f"Enter Budget ({currency})", min_value=0.0, value=float(budget), step=100.0, key="home_q_budget")
                with qa2:
                    q_shares = int(q_budget // curr) if (q_budget > 0 and curr > 0) else 0
                    st.metric("Whole Shares You Can Buy", f"{q_shares:,}", f"@ {currency} {curr:,.2f}")
                with qa3:
                    st.write("")
                    if st.button("Open Full Calculator & Shares →", width="stretch", key="home_to_calc"):
                        st.session_state.page = "My Calculator"
                        st.rerun()
            elif st.session_state.show_analysis:
                st.warning("Not enough valid price data to run the full analysis for this ticker.")

            st.markdown("### Top Headlines")
            if news:
                for item in news[:5]:
                    title = safe_str(item.get("title"), "Market Update")
                    link = safe_str(item.get("link"), "#")
                    st.markdown(f'<div class="yf-news-box"><a href="{link}" target="_blank">{title}</a></div>', unsafe_allow_html=True)
            else:
                st.caption("No recent headlines available.")
            if st.button("Open My Calculator →", type="primary", width="stretch"):
                st.session_state.page = "My Calculator"
                st.rerun()
    else:
        st.error(f"No data found for {ticker}. Yahoo Finance may be rate-limiting — try again shortly.")

# ---------------- PAGE 2: MARKETS ----------------
elif page == "Markets":
    st.subheader("Global Markets Explorer (All Listed Companies)")
    try:
        countries = load_countries()
        default_idx = countries.index("Pakistan") if "Pakistan" in countries else 0
        selected_country = st.selectbox("Select Country / Region:", countries, index=default_idx)
        suffix = COUNTRY_SUFFIX.get(selected_country, "")

        with st.spinner(f"Loading all listed companies in {selected_country}..."):
            df_country = get_all_stocks_by_country(selected_country)

        if not df_country.empty:
            st.success(f"Found **{len(df_country):,}** listed companies in **{selected_country}** (Exchange suffix: `{suffix or 'none'}`)")
            filter_q = st.text_input("Filter companies by name, symbol, or sector:", "")
            if filter_q.strip():
                mask = (
                    df_country["Symbol"].astype(str).str.contains(filter_q, case=False, na=False) |
                    df_country["Name"].astype(str).str.contains(filter_q, case=False, na=False)
                )
                if "Sector" in df_country.columns:
                    mask = mask | df_country["Sector"].astype(str).str.contains(filter_q, case=False, na=False)
                show_df = df_country[mask]
            else:
                show_df = df_country

            st.dataframe(show_df, width="stretch", hide_index=True, height=260)

            c_sel, c_custom = st.columns([2, 1])
            chosen_sym = None
            with c_sel:
                pick_opts = [f"{r['Symbol']} — {r['Name']}" for _, r in show_df.head(500).iterrows()]
                if pick_opts:
                    chosen = st.selectbox("Select a company to view live graph & status:", pick_opts)
                    chosen_sym = chosen.split(" — ")[0].strip()
            with c_custom:
                custom_raw = st.text_input(
                    f"Or type any symbol (auto `{suffix or 'US'}`):",
                    placeholder="e.g., MARI or 2222"
                ).upper().strip()
                if custom_raw:
                    chosen_sym = custom_raw if (not suffix or custom_raw.endswith(suffix)) else f"{custom_raw}{suffix}"

            if chosen_sym:
                st.session_state.active_ticker = chosen_sym
                info_c, hist_c, _ = get_company_details(chosen_sym)
                if not hist_c.empty:
                    res_c = run_fast_math_quantum(hist_c, info_c, risk_level)
                    if res_c["issues"]:
                        with st.expander(f"Data validation: {len(res_c['issues'])} item(s) auto-repaired", expanded=False):
                            for issue in res_c["issues"]:
                                st.caption(f"- {issue}")
                    fig_c = go.Figure()
                    fig_c.add_trace(go.Scatter(x=hist_c.index, y=hist_c["Close"], mode="lines", name="Live & Past", line=dict(color="#00b894", width=2)))
                    if res_c["ok"] and len(res_c["future_y"]):
                        fdates = pd.date_range(start=hist_c.index[-1] + pd.Timedelta(days=1), periods=len(res_c["future_y"]), freq="B")
                        fig_c.add_trace(go.Scatter(x=fdates, y=res_c["future_y"], mode="lines", name="30D Forecast", line=dict(dash="dash", color="#3498db")))
                    fig_c.update_layout(template="plotly_dark", height=300, title=f"{chosen_sym} — Current Position & 30D Forecast", paper_bgcolor="#14181f", plot_bgcolor="#14181f")
                    st.plotly_chart(fig_c, width="stretch")

                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Current Status", res_c["verdict"])
                    c2.metric("52W Range Position", f"{res_c['range_pos']:.1f}%")
                    c3.metric("Probability of Profit", f"{res_c['prob_up']:.1f}%")
                    c4.metric("p-value (Significance)", f"{res_c['p_val']:.4f}")
                    st.caption(f"Confidence: **{res_c['confidence']}** · Data points: {res_c['data_points']}")
                else:
                    st.warning(f"No live price history returned from Yahoo Finance for {chosen_sym}.")
    except Exception as e:
        st.error(f"Could not load global database: {e}")

# ---------------- PAGE 3: NEWS (COUNTRY-WISE LIVE + TICKER NEWS) ----------------
elif page == "News":
    st.subheader("Live Global Market News (By Country / Region)")
    import urllib.request
    import urllib.parse
    import xml.etree.ElementTree as ET

    news_regions = {
        "Pakistan": ("PK", "PK:en", "Pakistan stock market PSX business"),
        "United States": ("US", "US:en", "US stock market Wall Street finance"),
        "India": ("IN", "IN:en", "India stock market NSE BSE business"),
        "Saudi Arabia": ("SA", "SA:en", "Saudi Arabia Tadawul stock market business"),
        "United Kingdom": ("GB", "GB:en", "UK FTSE stock market business"),
        "Germany": ("DE", "DE:en", "Germany DAX stock market business"),
        "Japan": ("JP", "JP:en", "Japan Nikkei stock market business"),
        "China": ("CN", "CN:en", "China stock market economy finance"),
        "Canada": ("CA", "CA:en", "Canada TSX stock market business"),
        "Australia": ("AU", "AU:en", "Australia ASX stock market business"),
        "Global / World": ("US", "US:en", "global stock market world finance"),
    }

    n1, n2 = st.columns([2, 1.2])
    with n1:
        selected_news_region = st.selectbox("Select Country / Region for Live News:", list(news_regions.keys()), index=0)
    with n2:
        news_mode = st.radio("News Mode", ["Region News", f"Ticker ({ticker})"], horizontal=True)

    if news_mode == "Region News":
        gl, ceid, query = news_regions[selected_news_region]
        q_enc = urllib.parse.quote(query)
        rss_url = f"https://news.google.com/rss/search?q={q_enc}&hl=en-{gl}&gl={gl}&ceid={ceid}"
        try:
            req = urllib.request.Request(rss_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                xml_data = resp.read()
            root = ET.fromstring(xml_data)
            items = root.findall("./channel/item")[:15]
            if items:
                st.success(f"Showing **{len(items)} live headlines** for **{selected_news_region}**")
                for it in items:
                    title = it.findtext("title", "Market Update")
                    link = it.findtext("link", "#")
                    pub_date = it.findtext("pubDate", "")
                    source_el = it.find("source")
                    source_name = source_el.text if source_el is not None else "Google News"
                    st.markdown(
                        f'<div class="yf-news-box"><a href="{link}" target="_blank">{title}</a>'
                        f'<br><small style="color:#9aa4b2;">Source: {source_name} | {pub_date}</small></div>',
                        unsafe_allow_html=True
                    )
            else:
                st.info(f"No live headlines found for {selected_news_region}.")
        except Exception as e:
            st.error(f"Could not fetch live news for {selected_news_region}: {e}")
    else:
        st.caption(f"Showing Yahoo Finance headlines for active ticker: **{ticker}**")
        _, _, news = get_company_details(ticker)
        if news:
            for item in news:
                title = safe_str(item.get("title"), "Market News")
                link = safe_str(item.get("link"), "#")
                publisher = safe_str(item.get("publisher"), "Yahoo Finance")
                st.markdown(
                    f'<div class="yf-news-box"><a href="{link}" target="_blank">{title}</a>'
                    f'<br><small style="color:#9aa4b2;">Source: {publisher}</small></div>',
                    unsafe_allow_html=True
                )
        else:
            st.info(f"No recent Yahoo Finance news available for {ticker}.")

# ---------------- PAGE 4: CALENDAR (COUNTRY-WISE + TICKER) ----------------
elif page == "Calendar":
    st.subheader("Earnings & Events Calendar (By Country / Region)")

    cal_regions = {
        "Pakistan": ["SYS.KA", "OGDC.KA", "MEBL.KA", "FFC.KA", "LUCK.KA", "UBL.KA", "HBL.KA", "PPL.KA"],
        "United States": ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "JPM"],
        "India": ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS", "SBIN.NS"],
        "Saudi Arabia": ["2222.SR", "1120.SR", "2010.SR", "7010.SR", "1180.SR"],
        "United Kingdom": ["SHEL.L", "AZN.L", "HSBA.L", "ULVR.L", "BP.L"],
        "Germany": ["SAP.DE", "SIE.DE", "ALV.DE", "DTE.DE", "BMW.DE"],
        "Japan": ["7203.T", "6758.T", "9984.T", "8306.T"],
    }

    c1, c2 = st.columns([2, 1.2])
    with c1:
        selected_cal_region = st.selectbox("Select Country / Region for Events Calendar:", list(cal_regions.keys()), index=0)
    with c2:
        cal_mode = st.radio("Calendar Mode", ["Region Events", f"Ticker ({ticker})"], horizontal=True)

    if cal_mode == "Region Events":
        sym_list = cal_regions[selected_cal_region]
        with st.spinner(f"Fetching upcoming earnings & dividend events for {selected_cal_region}..."):
            rows = []
            for sym in sym_list:
                try:
                    t_obj = yf.Ticker(sym)
                    cal = t_obj.calendar
                    if isinstance(cal, dict) and cal:
                        e_date = cal.get("Earnings Date", "N/A")
                        if isinstance(e_date, list):
                            e_date = ", ".join(str(d) for d in e_date)
                        div_date = cal.get("Dividend Date", "N/A")
                        ex_div = cal.get("Ex-Dividend Date", "N/A")
                        rows.append({
                            "Symbol": sym,
                            "Earnings Date": str(e_date),
                            "Dividend Date": str(div_date),
                            "Ex-Dividend Date": str(ex_div),
                        })
                    else:
                        rows.append({
                            "Symbol": sym,
                            "Earnings Date": "No upcoming date",
                            "Dividend Date": "-",
                            "Ex-Dividend Date": "-",
                        })
                except Exception:
                    pass
        if rows:
            st.success(f"Showing **{len(rows)} companies** calendar for **{selected_cal_region}**")
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        else:
            st.info(f"No calendar events returned for {selected_cal_region}.")
    else:
        st.caption(f"Showing Yahoo Finance calendar for active ticker: **{ticker}**")
        try:
            cal = yf.Ticker(ticker).calendar
            if isinstance(cal, dict) and cal:
                rows = [{"Event / Metric": k, "Value": str(v)} for k, v in cal.items()]
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            elif hasattr(cal, "empty") and not cal.empty:
                st.dataframe(cal, width="stretch")
            else:
                st.info(f"No upcoming calendar events found for {ticker}.")
        except Exception:
            st.info(f"Calendar data is not available for {ticker}.")

# ---------------- PAGE 5: CRYPTO ----------------
elif page == "Crypto":
    st.subheader("Live Cryptocurrency Markets")
    cryptos = fetch_quotes([
        ("Bitcoin", "BTC-USD"), ("Ethereum", "ETH-USD"),
        ("Solana", "SOL-USD"), ("BNB", "BNB-USD"), ("XRP", "XRP-USD")
    ])
    if cryptos:
        cols = st.columns(len(cryptos))
        for i, q in enumerate(cryptos):
            with cols[i]:
                cls = "yf-pos" if q["Change"] >= 0 else "yf-neg"
                st.markdown(f"""
                <div class="yf-card">
                    <b>{q['Name']}</b><br>
                    <span style="font-size:15px;font-weight:700;">${q['Price']:,.2f}</span><br>
                    <span class="{cls}">{q['Change']:+.2f} ({q['Change %']:+.2f}%)</span>
                </div>
                """, unsafe_allow_html=True)
                if st.button(f"Analyze {q['Symbol']}", key=f"cr_{q['Symbol']}", width="stretch"):
                    st.session_state.active_ticker = q["Symbol"]
                    st.session_state.page = "My Calculator"
                    st.rerun()

# ---------------- PAGE 6: MY CALCULATOR (PROFIT/LOSS vs INDEX + SHARE LOT PICKER) ----------------
elif page == "My Calculator":
    st.subheader(f"My Budget Calculator & Live World Trade Status — {ticker}")
    calc_flash = st.session_state.pop("calc_flash", None)
    if calc_flash:
        st.success(calc_flash)

    info, hist, _ = get_company_details(ticker)
    if hist.empty:
        st.error(f"No valid price data for {ticker}. Yahoo Finance may be rate-limiting — try again shortly.")
    else:
        prices = clean_prices(hist, min_rows=2)
        curr = float(prices.iloc[-1])
        first_p = float(prices.iloc[0])
        company_perf_pct = ((curr - first_p) / first_p * 100.0) if first_p > 0 else 0.0
        currency = safe_str(info.get("currency"), "USD")
        res = run_fast_math_quantum(hist, info, risk_level)

        # World Index Comparison (validated fetch, degrades to 0% if unavailable)
        idx_name, idx_sym = get_benchmark_index(ticker)
        idx_perf_pct = 0.0
        idx_hist, _ = fetch_history(idx_sym, min_rows=5)
        if not idx_hist.empty:
            idx_first = float(idx_hist["Close"].iloc[0])
            idx_last = float(idx_hist["Close"].iloc[-1])
            if idx_first > 0:
                idx_perf_pct = (idx_last - idx_first) / idx_first * 100.0
        alpha_vs_idx = company_perf_pct - idx_perf_pct

        # Company Fundamentals: Profit/Loss & Total Shares
        net_margin = safe_float(info.get("profitMargins"))
        shares_out = safe_float(info.get("sharesOutstanding"))
        float_shares = safe_float(info.get("floatShares"))
        mcap = safe_float(info.get("marketCap"))

        if res["issues"]:
            with st.expander(f"Data validation: {len(res['issues'])} item(s) auto-repaired", expanded=False):
                for issue in res["issues"]:
                    st.caption(f"- {issue}")

        st.markdown("### 1. Live World Trade & Index Position")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Live Price", f"{currency} {curr:,.2f}")
        k2.metric(
            "Company Status (6M)",
            "PROFIT" if company_perf_pct >= 0 else "LOSS",
            f"{company_perf_pct:+.2f}%"
        )
        k3.metric(
            f"vs {idx_name}",
            "OUTPERFORM" if alpha_vs_idx >= 0 else "UNDERPERFORM",
            f"{alpha_vs_idx:+.2f}% alpha"
        )
        k4.metric(
            "Net Profit Margin",
            f"{net_margin*100:+.2f}%" if net_margin is not None else "N/A",
            "Profitable" if (net_margin is not None and net_margin > 0) else ("Loss" if net_margin is not None else "")
        )

        # Shares Available on Market
        st.markdown("### 2. Company Total Shares Available (Yahoo Finance)")
        s1, s2, s3 = st.columns(3)
        s1.metric("Shares Outstanding", f"{shares_out:,.0f}" if shares_out else "N/A")
        s2.metric("Public Float Shares", f"{float_shares:,.0f}" if float_shares else "N/A")
        s3.metric("Market Cap", f"{currency} {mcap:,.0f}" if mcap else "N/A")

        st.divider()
        c1, c2 = st.columns([1.2, 1.2])
        with c1:
            st.markdown("### 3. Budget & Share Lot Selector")
            user_budget = st.number_input(
                f"Enter Your Budget ({currency})",
                min_value=0.0, value=float(budget), step=100.0
            )
            max_whole_shares = int(user_budget // curr) if (user_budget > 0 and curr > 0) else 0
            max_frac_shares = (user_budget / curr) if (user_budget > 0 and curr > 0) else 0.0

            st.info(
                f"With **{currency} {user_budget:,.2f}**, you can buy up to "
                f"**{max_whole_shares:,} whole shares** (or **{max_frac_shares:,.4f}** fractional shares) "
                f"at **{currency} {curr:,.2f}** each."
            )

            # Clickable Share Lot Table
            lot_sizes = [1, 5, 10, 25, 50, 100, 250, 500, 1000]
            if max_whole_shares > 0 and max_whole_shares not in lot_sizes:
                lot_sizes.append(max_whole_shares)
            lot_sizes = sorted(lot_sizes)

            lot_rows = []
            for qty in lot_sizes:
                total_cost = qty * curr
                affordable = "YES (Fits Budget)" if (user_budget >= total_cost and user_budget > 0) else "No"
                lot_rows.append({
                    "Shares": qty,
                    "Price / Share": f"{currency} {curr:,.2f}",
                    "Total Cost": f"{currency} {total_cost:,.2f}",
                    "Fits Your Budget?": affordable
                })
            st.dataframe(pd.DataFrame(lot_rows), width="stretch", hide_index=True, height=230)

            selected_qty = st.selectbox(
                "Select a share quantity from the list to buy:",
                options=lot_sizes,
                index=lot_sizes.index(max_whole_shares) if max_whole_shares in lot_sizes else 0
            )
            sel_cost = selected_qty * curr
            leftover = user_budget - sel_cost
            st.write(f"**Selected:** {selected_qty:,} shares = **{currency} {sel_cost:,.2f}** | **Remaining Budget:** {currency} {leftover:,.2f}")

            if st.button(f"Buy {selected_qty:,} Shares (Paper Trade)", type="primary", width="stretch"):
                if user_budget >= sel_cost and selected_qty > 0:
                    record_trade(ticker, "BUY", float(selected_qty), curr)
                    st.session_state["calc_flash"] = (
                        f"Recorded BUY: {selected_qty:,} shares of {ticker} @ {currency} {curr:,.2f}"
                    )
                    st.rerun()
                else:
                    st.warning("Your budget is less than the cost of this share lot. Enter a higher budget or pick fewer shares.")

        st.divider()
        st.markdown("### Live Analysis & Prediction")
        st.caption("Live market analysis combining Fundamentals, Trend Forecast, Risk-Adjusted Score & ML Model.")
        horizon = st.selectbox("Prediction Horizon", [5, 10, 20, 30], index=2, format_func=lambda x: f"{x} Trading Days", key="live_cal_horizon")
        if st.button(f"Analyze {ticker}", type="primary", width="stretch", key="btn_live_cal_train"):
            with st.spinner(f"Fetching live Yahoo Finance data & training directly on {ticker}..."):
                hist_long, hist_issues = fetch_history(ticker, min_rows=120, periods=("10y", "5y", "2y", "1y"))
                info_live = info if isinstance(info, dict) else {}

                if hist_long.empty or len(hist_long) < 120:
                    st.warning("Not enough live Yahoo Finance history (need 120+ trading days) for this ticker.")
                else:
                    c = clean_prices(hist_long, min_rows=120)
                    curr_p = float(c.iloc[-1])

                    # 1. Fundamental Health (Live) — missing fundamentals count as 0, never crash
                    nm = safe_float(info_live.get("profitMargins"))
                    rg = safe_float(info_live.get("revenueGrowth"))
                    pe = safe_float(info_live.get("trailingPE"))
                    f_score = int(nm is not None and nm > 0.10) + int(rg is not None and rg > 0.05) + int(pe is not None and 0 < pe < 30)
                    f_sig = "BUY" if f_score >= 2 else ("SELL" if f_score == 0 else "HOLD")

                    # 2. Regression Forecast with guard against absurd extrapolation
                    fc = linear_forecast(c, fit_n=min(90, len(c)), horizon=horizon)
                    pred_p = fc["pred"] if fc["pred"] is not None else curr_p
                    r_sig = "BUY" if pred_p > curr_p else "SELL"

                    # 3. Quantum QUBO Risk-Adjusted Score
                    stats_l = annualised_stats(c)
                    risk_l = {"Low": 1.8, "Medium": 1.0, "High": 0.45}.get(risk_level, 1.0)
                    qubo = (stats_l["mu_daily"] * 252) - (risk_l * (stats_l["sigma_daily"] ** 2) * 252)
                    q_sig = "BUY" if qubo > 0.05 else ("SELL" if qubo < -0.05 else "HOLD")

                    # 4. In-Memory Live ML Model (trained fresh, validated)
                    sma20 = c.rolling(20).mean()
                    sma50 = c.rolling(50).mean()
                    future = c.shift(-horizon)
                    ml_feature_cols = ["r5", "r10", "dist20", "trend"]
                    feat_df = pd.DataFrame({
                        "r5": c.pct_change(5),
                        "r10": c.pct_change(10),
                        "dist20": (c - sma20) / sma20,
                        "trend": (sma20 - sma50) / sma50,
                        "y": (future > c).astype(float).where(future.notna()),
                    }).replace([np.inf, -np.inf], np.nan)
                    feat_df = feat_df.dropna(subset=ml_feature_cols)

                    prob_up = 50.0
                    te_acc = 0.0
                    ml_ok = False
                    trainable_ml = feat_df.dropna(subset=["y"])
                    if len(trainable_ml) >= 60 and trainable_ml["y"].nunique() >= 2:
                        live_x = feat_df[ml_feature_cols].iloc[[-1]].to_numpy(dtype=float)
                        X = trainable_ml[ml_feature_cols].to_numpy(dtype=float)
                        y = trainable_ml["y"].to_numpy(dtype=float)
                        split = int(len(X) * 0.8)
                        if split > 5 and len(X) - split > 5 and len(np.unique(y[:split])) >= 2:
                            X_tr, y_tr = X[:split], y[:split]
                            X_te, y_te = X[split:], y[split:]
                            # Fit scaler on training data only (no look-ahead leakage).
                            mean_x = X_tr.mean(axis=0)
                            std_x = X_tr.std(axis=0) + 1e-8
                            X_tr = (X_tr - mean_x) / std_x
                            X_te = (X_te - mean_x) / std_x
                            live_x = (live_x - mean_x) / std_x
                            w = np.zeros(X_tr.shape[1]); b = 0.0
                            for _ in range(120):
                                pr = 1.0 / (1.0 + np.exp(-np.clip(X_tr @ w + b, -20, 20)))
                                err = pr - y_tr
                                w -= 0.1 * (X_tr.T @ err) / len(X_tr)
                                b -= 0.1 * np.mean(err)
                            p_te = 1.0 / (1.0 + np.exp(-np.clip(X_te @ w + b, -20, 20)))
                            te_acc = float(np.mean((p_te >= 0.5) == y_te)) * 100.0
                            prob_up = float(1.0 / (1.0 + np.exp(-np.clip(live_x @ w + b, -20, 20)))[0]) * 100.0
                            ml_ok = True

                    if not ml_ok:
                        st.warning("ML model skipped: not enough clean samples or only one outcome class in this window. Showing trend-only estimate.")
                        prob_up = float(clamp(z_to_probability((stats_l["mu_daily"] * horizon) / (stats_l["sigma_daily"] * math.sqrt(horizon) if stats_l["sigma_daily"] > 0 else 1.0)), 1.0, 99.0, 50.0))

                    prob_down = 100.0 - prob_up
                    exp_change_pct = ((pred_p - curr_p) / curr_p) * 100.0 if curr_p > 0 else 0.0

                    if prob_up >= 60:
                        st.success(f"### Recommendation: BUY  |  Profit Chance: {prob_up:.1f}%")
                        st.info(
                            f"**If you BUY now:** Price is expected to move toward **{pred_p:,.2f}** "
                            f"({exp_change_pct:+.1f}%) in the next {horizon} trading days.\n\n"
                            f"**Risk if it drops:** Around **{prob_down:.1f}%** chance it moves lower instead."
                        )
                    elif prob_up <= 40:
                        st.error(f"### Recommendation: SELL / AVOID  |  Profit Chance: {prob_up:.1f}%")
                        st.warning(
                            f"**If you BUY now:** High chance (**{prob_down:.1f}%**) the price could fall. "
                            f"Estimated price in {horizon} trading days: **{pred_p:,.2f}** ({exp_change_pct:+.1f}%).\n\n"
                            f"**If you SELL / Wait:** You protect your money from a likely drop."
                        )
                    else:
                        st.warning(f"### Recommendation: HOLD / WAIT  |  Profit Chance: {prob_up:.1f}%")
                        st.info(
                            f"**Current Outlook:** Market is unsure (**{prob_up:.1f}%** chance up vs **{prob_down:.1f}%** chance down).\n\n"
                            f"**Estimated price in {horizon} days:** **{pred_p:,.2f}** ({exp_change_pct:+.1f}%)."
                        )

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Chance Price Goes UP", f"{prob_up:.1f}%")
                    c2.metric("Chance Price Goes DOWN", f"{prob_down:.1f}%")
                    c3.metric(f"Expected Price ({horizon}D)", f"{pred_p:,.2f}", f"{exp_change_pct:+.1f}%")
                    st.caption(f"Confidence: **{confidence_label(len(c), fc['r2'])}** · Samples: {len(c)} · ML test accuracy: {te_acc:.1f}%" if ml_ok else f"Confidence: **{confidence_label(len(c), fc['r2'])}** · Samples: {len(c)}")

        st.divider()
        st.markdown("### Paper Trading Log")
        trades = load_trades()
        if not trades.empty:
            st.dataframe(trades, width="stretch", hide_index=True)
            if st.button("Clear Log"):
                clear_trades()
                st.rerun()
        else:
            st.info("No virtual trades yet.")
