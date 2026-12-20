import numpy as np
import pandas as pd

from data_engine import fetch_history

MAX_QUBITS = 8  # statevector simulation is exponential in qubit count


def fetch_portfolio_data(tickers, period="6mo"):
    closes = {}
    for t in tickers:
        try:
            # Use the validated engine so retries/periods/cleaning/date alignment
            # are consistent across every market (incl. PSX .KA).
            h, _ = fetch_history(t, min_rows=20, periods=tuple(dict.fromkeys((str(period), "1y", "2y"))))
            if not h.empty and len(h) >= 20:
                s = h["Close"].dropna()
                closes[t] = s[~s.index.duplicated(keep="last")]
        except Exception:
            pass
    if len(closes) < 2:
        return None, None, None
    # Align all markets cleanly and forward-fill weekend/holiday gaps
    df = pd.DataFrame(closes).sort_index().ffill().dropna()
    if len(df) < 15:
        return None, None, None
    returns = df.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    if len(returns) < 5:
        return None, None, None
    mu = np.nan_to_num(returns.mean().values * 252, nan=0.0)
    cov = np.nan_to_num(returns.cov().values * 252, nan=0.0)
    if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(cov))):
        return None, None, None
    return list(df.columns), mu, cov


def solve_qaoa_portfolio(tickers, risk_level="Medium", budget=10000.0):
    tickers = [str(t).strip().upper() for t in (tickers or []) if str(t).strip()]
    if not tickers:
        return None
    try:
        budget = float(budget)
        if not np.isfinite(budget) or budget < 0:
            budget = 0.0
    except (TypeError, ValueError):
        budget = 0.0
    valid_tickers, mu, cov = fetch_portfolio_data(tickers)
    if valid_tickers is None or len(valid_tickers) < 2:
        return None

    risk_lambda = {"Low": 1.8, "Medium": 1.0, "High": 0.45}.get(risk_level, 1.0)

    # Cap the problem size so the statevector circuit stays fast
    truncated = False
    if len(valid_tickers) > MAX_QUBITS:
        solo = mu - risk_lambda * np.diag(cov)
        keep = np.argsort(solo)[::-1][:MAX_QUBITS]
        valid_tickers = [valid_tickers[i] for i in keep]
        mu = mu[keep]
        cov = cov[np.ix_(keep, keep)]
        truncated = True

    n = len(valid_tickers)
    # Cardinality constraint: pick at most half the universe (max 5)
    max_pick = max(1, min(5, (n + 1) // 2))

    def base_energy(x):
        if np.sum(x) == 0:
            return 1e6
        return float(risk_lambda * (x @ cov @ x) - (mu @ x))

    # Penalty strength large enough to make cardinality violations expensive
    scale = max(float(np.max(np.abs(mu))), float(np.max(np.abs(cov))), 1e-6)
    penalty = 2.0 * scale * n

    def energy(x):
        """QUBO objective + cardinality penalty P * (sum(x) - max_pick)^2."""
        e = base_energy(x)
        if e >= 1e6:
            return e
        violation = np.sum(x) - max_pick
        return float(e + penalty * violation * violation)

    # Exact optimum over all feasible subsets (for honest comparison)
    best_exact_e = float("inf")
    best_exact_x = None
    for mask in range(1, 1 << n):
        x = np.array([(mask >> i) & 1 for i in range(n)], dtype=float)
        if np.sum(x) > max_pick:
            continue
        e = base_energy(x)
        if e < best_exact_e:
            best_exact_e = e
            best_exact_x = x

    used_qiskit = False
    best_x = None
    best_e = float("inf")
    probs_map = {}
    opt_angles = None

    try:
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector
        from scipy.optimize import minimize

        used_qiskit = True
        # Precompute QAOA cost coefficients including the cardinality penalty
        h_lin = -mu + risk_lambda * np.diag(cov) + penalty * (1.0 - 2.0 * max_pick)
        j_quad = 2.0 * risk_lambda * cov + 2.0 * penalty

        def build_circuit(gamma, beta):
            qc = QuantumCircuit(n)
            qc.h(range(n))
            for i in range(n):
                qc.rz(2 * gamma * h_lin[i], i)
            for i in range(n):
                for j in range(i + 1, n):
                    qc.rzz(2 * gamma * j_quad[i, j], i, j)
            for i in range(n):
                qc.rx(2 * beta, i)
            return qc

        def expected_energy(params):
            gamma, beta = params
            sv = Statevector.from_instruction(build_circuit(gamma, beta))
            p_dict = sv.probabilities_dict()
            total = 0.0
            for bitstr, p in p_dict.items():
                if p < 1e-9:
                    continue
                x = np.array([int(ch) for ch in bitstr[::-1]], dtype=float)
                total += p * energy(x)
            return total

        # Optimize QAOA angles with COBYLA from a couple of starting points
        best_result = None
        for start in ([0.5, 0.5], [1.2, 0.8]):
            r = minimize(expected_energy, start, method="COBYLA",
                         options={"maxiter": 80, "rhobeg": 0.3})
            if best_result is None or r.fun < best_result.fun:
                best_result = r

        opt_angles = best_result.x.tolist()
        sv = Statevector.from_instruction(build_circuit(*opt_angles))
        probs_map = sv.probabilities_dict()

        # Pick the lowest-energy measured state that satisfies the cardinality constraint
        for bitstr, p in probs_map.items():
            if p < 1e-9:
                continue
            x = np.array([int(ch) for ch in bitstr[::-1]], dtype=float)
            if np.sum(x) == 0 or np.sum(x) > max_pick:
                continue
            e = base_energy(x)
            if e < best_e:
                best_e = e
                best_x = x
    except Exception:
        used_qiskit = False

    if best_x is None:
        if best_exact_x is not None:
            best_x = best_exact_x
            best_e = best_exact_e
        else:
            best_x = np.zeros(n)
            best_x[0] = 1.0
            best_e = base_energy(best_x)

    selected = [valid_tickers[i] for i in range(n) if best_x[i] == 1]
    alloc = (budget / len(selected)) if (budget > 0 and selected) else 0.0

    gap = (best_e - best_exact_e) if best_exact_e != float("inf") else 0.0
    approx_ratio = None
    if best_exact_e != float("inf"):
        denom = max(abs(best_exact_e), 1e-9)
        approx_ratio = max(0.0, min(1.0, 1.0 - max(0.0, gap) / denom))

    rows = []
    for i, t in enumerate(valid_tickers):
        pick = bool(best_x[i] == 1)
        rows.append({
            "Ticker": t,
            "Annualized Return": f"{mu[i]*100:+.1f}%",
            "Volatility": f"{np.sqrt(cov[i, i])*100:.1f}%",
            "QAOA Decision": "BUY (1)" if pick else "SKIP (0)",
            "Budget Allocation": f"${alloc:,.2f}" if (pick and budget > 0) else "-"
        })

    engine = "Qiskit QAOA (Statevector Circuit)" if used_qiskit else "Exact QUBO Solver (NumPy)"
    return {
        "engine": engine,
        "energy": best_e,
        "selected": selected,
        "bitstring": "".join(str(int(v)) for v in best_x),
        "table": pd.DataFrame(rows),
        "max_pick": max_pick,
        "exact_optimum_energy": None if best_exact_e == float("inf") else best_exact_e,
        "optimality_gap": gap,
        "approx_ratio": approx_ratio,
        "angles": opt_angles,
        "truncated": truncated,
    }
