import numpy as np
import pandas as pd


def _compute_metrics(tickers, mu, sigma):
    if not tickers:
        return 0.0, 0.0, 0.0
    try:
        w = np.array([1.0 / len(tickers)] * len(tickers))
        port_ret = float(np.nan_to_num(np.dot(w, mu[tickers].values)))
        cov_sub = np.nan_to_num(sigma.loc[tickers, tickers].values.astype(float))
        variance = float(np.dot(w.T, np.dot(cov_sub, w)))
        port_vol = float(np.sqrt(max(variance, 0.0)))
        sharpe = (port_ret / port_vol) if port_vol > 0 else 0.0
        return port_ret, port_vol, sharpe
    except Exception:
        return 0.0, 0.0, 0.0


ALLOC_COLS = ["Ticker", "Price ($)", "Shares to Buy", "Amount ($)", "Weight (%)", "Exp. Annual Return (%)"]
CMP_COLS = ["Strategy", "Stocks", "Exp. Annual Return (%)", "Risk / Volatility (%)", "Sharpe Ratio"]


def optimize_portfolio(tickers, prices_df, returns_df, budget, risk_level="Medium"):
    tickers = [t for t in dict.fromkeys(tickers or [])
               if t in getattr(returns_df, "columns", []) and t in getattr(prices_df, "columns", [])]
    if not tickers:
        return pd.DataFrame(columns=ALLOC_COLS), "No valid tickers", pd.DataFrame(columns=CMP_COLS)

    returns_df = returns_df[tickers].replace([np.inf, -np.inf], np.nan)
    prices_df = prices_df[tickers].replace([np.inf, -np.inf], np.nan).ffill()
    if returns_df.dropna(how="all").empty or prices_df.dropna(how="all").empty:
        return pd.DataFrame(columns=ALLOC_COLS), "No valid price history", pd.DataFrame(columns=CMP_COLS)

    mu = (returns_df.mean() * 252).fillna(0.0)
    sigma = (returns_df.cov() * 252).fillna(0.0)
    budget = float(budget) if isinstance(budget, (int, float)) and np.isfinite(budget) else 0.0
    q_map = {"Low": 1.0, "Medium": 0.5, "High": 0.2}
    q = q_map.get(risk_level, 0.5)
    n = len(tickers)
    target_k = max(1, min(3, n))
    selected = []
    method = "Classical Risk-Return Fallback"

    scores_classical = mu - q * np.diag(sigma)
    classical_selected = scores_classical.nlargest(target_k).index.tolist()

    try:
        from qiskit_optimization import QuadraticProgram
        from qiskit_optimization.algorithms import MinimumEigenOptimizer

        qp = QuadraticProgram()
        for t in tickers:
            qp.binary_var(name=t)

        linear = {tickers[i]: float(mu.iloc[i]) for i in range(n)}
        quadratic = {
            (tickers[i], tickers[j]): float(-q * sigma.iloc[i, j])
            for i in range(n) for j in range(n)
        }
        qp.maximize(linear=linear, quadratic=quadratic)
        qp.linear_constraint(linear={t: 1 for t in tickers}, sense="<=", rhs=target_k, name="budget_count")

        # 1) Real QAOA on a statevector simulator
        try:
            from qiskit_algorithms import QAOA
            from qiskit_algorithms.optimizers import COBYLA
            from qiskit.primitives import StatevectorSampler

            sampler = StatevectorSampler(seed=42, default_shots=2048)
            qaoa = QAOA(sampler=sampler, optimizer=COBYLA(maxiter=80), reps=1)
            result = MinimumEigenOptimizer(qaoa).solve(qp)
            cand = [tickers[i] for i in range(n) if result.x[i] > 0.5]
            if cand:
                selected = cand[:target_k]
                method = "Qiskit QAOA (Statevector Sampler)"
        except Exception:
            selected = []

        # 2) Exact QUBO eigensolver fallback
        if not selected:
            from qiskit_algorithms import NumPyMinimumEigensolver

            solver = MinimumEigenOptimizer(NumPyMinimumEigensolver())
            result = solver.solve(qp)
            selected = [tickers[i] for i in range(n) if result.x[i] > 0.5]
            method = "Qiskit QUBO (Exact Eigensolver)"
    except Exception:
        selected = []

    if not selected:
        selected = classical_selected
        method = "Classical Risk-Return Fallback"

    q_ret, q_vol, q_sharpe = _compute_metrics(selected, mu, sigma)
    k_ret, k_vol, k_sharpe = _compute_metrics(classical_selected, mu, sigma)
    c_ret, c_vol, c_sharpe = _compute_metrics(tickers, mu, sigma)

    comparison_df = pd.DataFrame([
        {
            "Strategy": method,
            "Stocks": ", ".join(selected),
            "Exp. Annual Return (%)": round(q_ret * 100, 2),
            "Risk / Volatility (%)": round(q_vol * 100, 2),
            "Sharpe Ratio": round(q_sharpe, 2),
        },
        {
            "Strategy": f"Classical Risk-Return Top-{target_k}",
            "Stocks": ", ".join(classical_selected),
            "Exp. Annual Return (%)": round(k_ret * 100, 2),
            "Risk / Volatility (%)": round(k_vol * 100, 2),
            "Sharpe Ratio": round(k_sharpe, 2),
        },
        {
            "Strategy": "Classical Equal-Weight (All)",
            "Stocks": ", ".join(tickers),
            "Exp. Annual Return (%)": round(c_ret * 100, 2),
            "Risk / Volatility (%)": round(c_vol * 100, 2),
            "Sharpe Ratio": round(c_sharpe, 2),
        },
    ])

    per_stock_budget = budget / len(selected)
    latest_prices = prices_df.ffill().iloc[-1]

    allocation = []
    for t in selected:
        price = float(latest_prices.get(t, 0.0) or 0.0)
        if not np.isfinite(price) or price <= 0:
            price = 0.0
        shares = (per_stock_budget / price) if price > 0 else 0.0
        allocation.append({
            "Ticker": t,
            "Price ($)": round(price, 2),
            "Shares to Buy": round(shares, 4),
            "Amount ($)": round(per_stock_budget, 2),
            "Weight (%)": round((1 / len(selected)) * 100, 1),
            "Exp. Annual Return (%)": round(float(mu[t]) * 100, 2)
        })

    return pd.DataFrame(allocation), method, comparison_df
