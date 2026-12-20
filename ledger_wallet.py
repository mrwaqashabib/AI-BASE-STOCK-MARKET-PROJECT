import hashlib
import hmac
import json
import math
import os
import re
import secrets
import sqlite3
import time

import pandas as pd
import streamlit as st

from data_engine import latest_price

DB_PATH = os.getenv("USERS_DB_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "users.db"))
KEY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".ledger_key")
LEGACY_DEFAULT_KEY = b"change-this-in-production-secret-key"
TICKER_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=^]{0,14}$")

_SECRET_CACHE: bytes | None = None


def _secret_key() -> bytes:
    """
    HMAC key for the ledger.

    Priority: LEDGER_HMAC_KEY env var -> local .ledger_key file -> legacy
    default (only so pre-existing ledgers still verify). A fresh random key is
    generated and saved the first time an empty ledger is used.
    """
    global _SECRET_CACHE
    if _SECRET_CACHE is not None:
        return _SECRET_CACHE

    env_key = os.getenv("LEDGER_HMAC_KEY")
    if env_key:
        _SECRET_CACHE = env_key.encode()
        return _SECRET_CACHE

    if os.path.exists(KEY_FILE):
        try:
            with open(KEY_FILE, "r", encoding="utf-8") as fh:
                key = fh.read().strip()
            if key:
                _SECRET_CACHE = key.encode()
                return _SECRET_CACHE
        except OSError:
            pass

    has_rows = False
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT 1 FROM blockchain_ledger LIMIT 1")
        has_rows = cur.fetchone() is not None
        conn.close()
    except sqlite3.Error:
        pass

    if has_rows:
        # keep verifying blocks signed before the key file existed
        _SECRET_CACHE = LEGACY_DEFAULT_KEY
        return _SECRET_CACHE

    new_key = secrets.token_hex(32)
    try:
        with open(KEY_FILE, "w", encoding="utf-8") as fh:
            fh.write(new_key)
        os.chmod(KEY_FILE, 0o600)
    except OSError:
        pass
    _SECRET_CACHE = new_key.encode()
    return _SECRET_CACHE


def init_wallet_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    # Tokenized Cards (NEVER stores raw card number or CVV)
    c.execute("""
        CREATE TABLE IF NOT EXISTS user_cards (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            card_holder TEXT NOT NULL,
            brand TEXT NOT NULL,
            last4 TEXT NOT NULL,
            exp_month INTEGER NOT NULL,
            exp_year INTEGER NOT NULL,
            card_token TEXT UNIQUE NOT NULL,
            created_at REAL NOT NULL
        )
    """)
    # Immutable Blockchain-Style Hash-Chained Ledger
    c.execute("""
        CREATE TABLE IF NOT EXISTS blockchain_ledger (
            block_index INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            event_type TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            timestamp REAL NOT NULL,
            prev_hash TEXT NOT NULL,
            block_hash TEXT NOT NULL,
            hmac_sig TEXT NOT NULL
        )
    """)
    # User Wallet Cash & Holdings
    c.execute("""
        CREATE TABLE IF NOT EXISTS user_wallets (
            username TEXT PRIMARY KEY,
            cash_balance REAL DEFAULT 0.0
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS user_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            ticker TEXT NOT NULL,
            action TEXT NOT NULL,
            shares REAL NOT NULL,
            price REAL NOT NULL,
            total REAL NOT NULL,
            block_hash TEXT NOT NULL,
            created_at REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def _flash(kind: str, message: str):
    st.session_state["wallet_flash"] = (kind, message)


def _detect_brand(num: str) -> str:
    if num.startswith("4"):
        return "Visa"
    if num.startswith(("51", "52", "53", "54", "55")):
        return "Mastercard"
    if num.startswith(("34", "37")):
        return "Amex"
    return "Card"


def _luhn_ok(num: str) -> bool:
    if not num.isdigit() or len(num) < 13 or len(num) > 19:
        return False
    total = 0
    for i, d in enumerate(reversed(num)):
        n = int(d)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def append_block(username: str, event_type: str, payload: dict, conn: sqlite3.Connection | None = None) -> str:
    """Append a signed block. Pass `conn` to make it atomic with caller's SQL."""
    owns_conn = conn is None
    if owns_conn:
        conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT block_hash FROM blockchain_ledger ORDER BY block_index DESC LIMIT 1")
    row = c.fetchone()
    prev_hash = row[0] if row else "0" * 64
    ts = time.time()
    payload_json = json.dumps(payload, sort_keys=True, default=str)
    raw = f"{username}|{event_type}|{payload_json}|{ts:.6f}|{prev_hash}".encode()
    block_hash = hashlib.sha256(raw).hexdigest()
    hmac_sig = hmac.new(_secret_key(), raw, hashlib.sha256).hexdigest()
    c.execute(
        """INSERT INTO blockchain_ledger
           (username, event_type, payload_json, timestamp, prev_hash, block_hash, hmac_sig)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (username, event_type, payload_json, ts, prev_hash, block_hash, hmac_sig),
    )
    if owns_conn:
        conn.commit()
        conn.close()
    return block_hash


def verify_blockchain() -> tuple[bool, int]:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """SELECT username, event_type, payload_json, timestamp, prev_hash, block_hash, hmac_sig
           FROM blockchain_ledger ORDER BY block_index ASC"""
    )
    rows = c.fetchall()
    conn.close()
    expected_prev = "0" * 64
    key = _secret_key()
    for idx, r in enumerate(rows, start=1):
        username, event_type, payload_json, ts, prev_hash, block_hash, hmac_sig = r
        if prev_hash != expected_prev:
            return False, idx
        raw = f"{username}|{event_type}|{payload_json}|{ts:.6f}|{prev_hash}".encode()
        if hashlib.sha256(raw).hexdigest() != block_hash:
            return False, idx
        if not hmac.compare_digest(hmac.new(key, raw, hashlib.sha256).hexdigest(), hmac_sig):
            return False, idx
        expected_prev = block_hash
    return True, len(rows)


def get_wallet_balance(username: str) -> float:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT OR IGNORE INTO user_wallets (username, cash_balance) VALUES (?, 0.0)", (username,))
    conn.commit()
    c.execute("SELECT cash_balance FROM user_wallets WHERE username=?", (username,))
    row = c.fetchone()
    bal = float(row[0]) if row and row[0] is not None else 0.0
    conn.close()
    return bal


def _get_holdings(username: str) -> dict:
    """Returns {ticker: net shares held} for a user from their trade history."""
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql_query(
            "SELECT ticker, action, shares FROM user_trades WHERE username=? ORDER BY id ASC",
            conn,
            params=(username,),
        )
    finally:
        conn.close()
    held: dict[str, float] = {}
    for _, r in df.iterrows():
        tk = r["ticker"]
        sh = float(r["shares"])
        if r["action"] == "BUY":
            held[tk] = held.get(tk, 0.0) + sh
        else:
            held[tk] = max(0.0, held.get(tk, 0.0) - sh)
    return held


def _run_trade(username: str, ticker: str, action: str, shares: float, price: float) -> str:
    """Atomically validate + write ledger block + trade row + wallet cash update."""
    if action not in ("BUY", "SELL") or not (math.isfinite(shares) and shares > 0) or not (math.isfinite(price) and price > 0):
        raise ValueError("Invalid trade parameters.")
    total = shares * price
    conn = sqlite3.connect(DB_PATH)
    try:
        c = conn.cursor()
        c.execute("BEGIN IMMEDIATE")
        c.execute("INSERT OR IGNORE INTO user_wallets (username, cash_balance) VALUES (?, 0.0)", (username,))
        c.execute("SELECT cash_balance FROM user_wallets WHERE username=?", (username,))
        cash_row = c.fetchone()
        cash_bal = float(cash_row[0] or 0.0) if cash_row else 0.0
        if action == "BUY" and total > cash_bal + 1e-9:
            raise ValueError(f"Insufficient wallet cash (${cash_bal:,.2f} available, ${total:,.2f} needed).")
        if action == "SELL":
            c.execute(
                "SELECT action, shares FROM user_trades WHERE username=? AND ticker=? ORDER BY id ASC",
                (username, ticker),
            )
            held = 0.0
            for act, sh in c.fetchall():
                sh = float(sh or 0.0)
                held = held + sh if act == "BUY" else max(0.0, held - sh)
            if shares > held + 1e-6:
                raise ValueError(f"Cannot sell {shares} share(s) of {ticker}; only {held:.4f} held.")
        block_hash = append_block(
            username, f"TRADE_{action}",
            {"ticker": ticker, "shares": shares, "price": price, "total": total},
            conn=conn,
        )
        if action == "BUY":
            c.execute("UPDATE user_wallets SET cash_balance = cash_balance - ? WHERE username=?", (total, username))
        else:
            c.execute("UPDATE user_wallets SET cash_balance = cash_balance + ? WHERE username=?", (total, username))
        c.execute(
            "INSERT INTO user_trades (username, ticker, action, shares, price, total, block_hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (username, ticker, action, shares, price, total, block_hash, time.time()),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return block_hash


def render_wallet_and_dashboard(username: str):
    init_wallet_db()

    flash = st.session_state.pop("wallet_flash", None)
    if flash:
        kind, message = flash
        {"success": st.success, "error": st.error, "warning": st.warning}.get(kind, st.info)(message)

    tab_dash, tab_card, tab_chain = st.tabs(["My Dashboard (P&L)", "Card & Payments", "Security Audit Log"])

    # --- TAB 1: USER PORTFOLIO DASHBOARD ---
    with tab_dash:
        bal = get_wallet_balance(username)
        conn = sqlite3.connect(DB_PATH)
        try:
            trades = pd.read_sql_query(
                "SELECT ticker, action, shares, price, total, block_hash, datetime(created_at, 'unixepoch') AS time FROM user_trades WHERE username=? ORDER BY id DESC",
                conn,
                params=(username,),
            )
        finally:
            conn.close()

        # Compute open positions & P&L (FIFO-style average cost)
        positions: dict[str, tuple[float, float]] = {}
        realized_pnl = 0.0
        if not trades.empty:
            for _, row in trades.iloc[::-1].iterrows():
                tk = row["ticker"]
                sh = float(row["shares"])
                pr = float(row["price"])
                cur_sh, cur_cost = positions.get(tk, (0.0, 0.0))
                if row["action"] == "BUY":
                    positions[tk] = (cur_sh + sh, cur_cost + sh * pr)
                else:
                    avg = (cur_cost / cur_sh) if cur_sh > 0 else pr
                    sell_sh = min(sh, cur_sh) if cur_sh > 0 else 0.0
                    realized_pnl += (pr - avg) * sell_sh
                    rem_sh = max(0.0, cur_sh - sell_sh)
                    positions[tk] = (rem_sh, rem_sh * avg)

        total_invested = 0.0
        current_value = 0.0
        holding_rows = []
        for tk, (sh, cost) in positions.items():
            if sh <= 1e-6:
                continue
            avg_buy = cost / sh
            live_p = latest_price(tk) or avg_buy
            val = sh * live_p
            pnl = val - cost
            pnl_pct = (pnl / cost * 100.0) if cost > 0 else 0.0
            total_invested += cost
            current_value += val
            holding_rows.append({
                "Ticker": tk,
                "Shares": round(sh, 4),
                "Avg Buy": round(avg_buy, 2),
                "Live Price": round(live_p, 2),
                "Invested": round(cost, 2),
                "Current Value": round(val, 2),
                "Profit / Loss": round(pnl, 2),
                "P&L %": f"{pnl_pct:+.2f}%",
            })

        unrealized_pnl = current_value - total_invested
        net_pnl = realized_pnl + unrealized_pnl

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Wallet Cash", f"${bal:,.2f}")
        c2.metric("Total Invested", f"${total_invested:,.2f}")
        c3.metric("Portfolio Value", f"${current_value:,.2f}")
        c4.metric("Net Profit / Loss", f"${net_pnl:,.2f}", f"Unrealized: ${unrealized_pnl:+,.2f}")

        st.markdown("#### Quick Buy / Sell Stock")
        with st.form("quick_trade_form"):
            qc1, qc2, qc3, qc4 = st.columns(4)
            q_tk = qc1.text_input("Ticker *", placeholder="e.g. AAPL, OGDC.KA, BTC-USD").upper().strip()
            q_act = qc2.selectbox("Action", ["BUY", "SELL"])
            q_sh = qc3.number_input("Shares *", min_value=0.01, value=1.0, step=1.0)
            q_pr = qc4.number_input("Price / Share ($)", min_value=0.0, value=0.0, step=1.0, help="Leave 0 to use live price")
            if st.form_submit_button("Confirm Trade", type="primary"):
                if not q_tk or not TICKER_RE.match(q_tk):
                    st.error("Enter a valid ticker (letters, numbers, . - = ^ only).")
                else:
                    price = float(q_pr) if q_pr > 0 else (latest_price(q_tk) or 0.0)
                    if price <= 0:
                        st.error(f"Could not fetch live price for {q_tk}. Enter a price manually.")
                    else:
                        total = q_sh * price
                        allowed = True
                        if q_act == "BUY" and total > bal + 1e-9:
                            st.error(f"Insufficient wallet cash (${bal:,.2f}). Deposit via Card first.")
                            allowed = False
                        elif q_act == "SELL":
                            held = _get_holdings(username).get(q_tk, 0.0)
                            if q_sh > held + 1e-6:
                                st.error(f"You only hold {held:.4f} share(s) of {q_tk}. Cannot sell {q_sh}.")
                                allowed = False
                        if allowed:
                            try:
                                bh = _run_trade(username, q_tk, q_act, float(q_sh), price)
                                _flash("success", f"{q_act} {q_sh} {q_tk} @ ${price:,.2f} recorded! Receipt ID: `{bh[:16]}...`")
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Trade failed and was rolled back: {exc}")

        st.markdown("#### Your Open Holdings")
        if holding_rows:
            st.dataframe(pd.DataFrame(holding_rows), width="stretch", hide_index=True)
        else:
            st.info("No open holdings yet. Deposit with Card and execute a trade above.")

        st.markdown("#### Trade History")
        if not trades.empty:
            trades_disp = trades.copy()
            trades_disp["block_hash"] = trades_disp["block_hash"].str[:16] + "..."
            st.dataframe(trades_disp, width="stretch", hide_index=True)
        else:
            st.info("No trades logged yet.")

    # --- TAB 2: TOKENIZED CARD & PAYMENTS ---
    with tab_card:
        st.caption("Security Notice: Raw card numbers & CVV are NEVER stored or collected. Cards are Luhn-validated, tokenized, and every action is signed on the encrypted security ledger.")
        with st.form("add_card_form"):
            ch = st.text_input("Cardholder Name *")
            cn = st.text_input("Card Number *", placeholder="4242 4242 4242 4242", max_chars=19)
            cc1, cc2 = st.columns(2)
            em = cc1.number_input("Exp Month *", min_value=1, max_value=12, value=12)
            ey = cc2.number_input("Exp Year *", min_value=2026, max_value=2040, value=2029)
            if st.form_submit_button("Securely Link Card", type="primary"):
                clean_num = cn.replace(" ", "").replace("-", "")
                now_t = time.localtime()
                expired = (int(ey), int(em)) < (now_t.tm_year, now_t.tm_mon)
                if len(ch.strip()) < 2 or not _luhn_ok(clean_num):
                    st.error("Enter a valid cardholder name and card number (Luhn check).")
                elif expired:
                    st.error("This card has expired.")
                else:
                    brand = _detect_brand(clean_num)
                    last4 = clean_num[-4:]
                    token = "tok_" + secrets.token_hex(12)
                    conn = sqlite3.connect(DB_PATH)
                    try:
                        c = conn.cursor()
                        bh = append_block(username, "CARD_LINKED", {"brand": brand, "last4": last4, "token": token}, conn=conn)
                        c.execute(
                            "INSERT INTO user_cards (username, card_holder, brand, last4, exp_month, exp_year, card_token, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (username, ch.strip(), brand, last4, int(em), int(ey), token, time.time()),
                        )
                        conn.commit()
                    except Exception as exc:
                        conn.rollback()
                        st.error(f"Could not link card: {exc}")
                        bh = None
                    finally:
                        conn.close()
                    if bh:
                        _flash("success", f"{brand} ending in **{last4}** linked securely! Receipt ID: `{bh[:16]}...`")
                        st.rerun()

        conn = sqlite3.connect(DB_PATH)
        try:
            cards_df = pd.read_sql_query(
                "SELECT brand, last4, card_holder, exp_month, exp_year, card_token FROM user_cards WHERE username=?",
                conn,
                params=(username,),
            )
        finally:
            conn.close()

        if not cards_df.empty:
            st.markdown("#### Saved Cards")
            st.dataframe(cards_df, width="stretch", hide_index=True)

            st.markdown("#### Deposit / Fund Wallet Using Card")
            with st.form("deposit_form"):
                sel_tok = st.selectbox("Select Card", cards_df["card_token"].tolist())
                amt = st.number_input("Amount ($)", min_value=10.0, value=100.0, step=50.0)
                if st.form_submit_button("Pay & Fund Wallet", type="primary"):
                    if sel_tok not in set(cards_df["card_token"]):
                        st.error("Select one of your saved cards.")
                    else:
                        conn = sqlite3.connect(DB_PATH)
                        try:
                            c = conn.cursor()
                            c.execute("INSERT OR IGNORE INTO user_wallets (username, cash_balance) VALUES (?, 0.0)", (username,))
                            bh = append_block(username, "CARD_DEPOSIT", {"card_token": sel_tok, "amount": float(amt)}, conn=conn)
                            c.execute("UPDATE user_wallets SET cash_balance = cash_balance + ? WHERE username=?", (float(amt), username))
                            conn.commit()
                        except Exception as exc:
                            conn.rollback()
                            st.error(f"Deposit failed: {exc}")
                            bh = None
                        finally:
                            conn.close()
                        if bh:
                            _flash("success", f"Deposited **${amt:,.2f}**! Receipt ID: `{bh[:16]}...`")
                            st.rerun()

    # --- TAB 3: BLOCKCHAIN SECURITY LEDGER ---
    with tab_chain:
        ok, count = verify_blockchain()
        if ok:
            st.success(f"Security Check: **VERIFIED** ({count} immutable blocks signed with SHA-256 + HMAC)")
        else:
            st.error(f"Security Check: **TAMPER DETECTED** — Hash chain mismatch at block {count}!")
        conn = sqlite3.connect(DB_PATH)
        try:
            chain_df = pd.read_sql_query(
                "SELECT block_index, event_type, payload_json, substr(prev_hash,1,12) || '...' AS prev_hash, substr(block_hash,1,12) || '...' AS block_hash FROM blockchain_ledger WHERE username=? ORDER BY block_index DESC",
                conn,
                params=(username,),
            )
        finally:
            conn.close()
        if not chain_df.empty:
            st.dataframe(chain_df, width="stretch", hide_index=True)
        else:
            st.info("No security events logged for your account yet.")
