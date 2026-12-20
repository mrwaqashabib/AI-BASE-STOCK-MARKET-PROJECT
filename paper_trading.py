import os
import pandas as pd
from datetime import datetime

PORTFOLIO_FILE = os.path.join(os.path.dirname(__file__), "portfolio.csv")
COLUMNS = ["Date", "Ticker", "Action", "Shares", "Price", "Total"]

def load_trades():
    if os.path.exists(PORTFOLIO_FILE):
        try:
            return pd.read_csv(PORTFOLIO_FILE)
        except Exception:
            pass
    return pd.DataFrame(columns=COLUMNS)

def record_trade(ticker, action, shares, price):
    df = load_trades()
    new_row = {
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Ticker": ticker,
        "Action": action.upper(),
        "Shares": round(float(shares), 4),
        "Price": round(float(price), 2),
        "Total": round(float(shares) * float(price), 2),
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(PORTFOLIO_FILE, index=False)
    return df

def clear_trades():
    df = pd.DataFrame(columns=COLUMNS)
    df.to_csv(PORTFOLIO_FILE, index=False)
    return df
