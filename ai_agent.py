from validators import safe_float


def generate_ai_insight(ticker, info, hist, risk_level):
    info = info if isinstance(info, dict) else {}
    if hist.empty or len(hist) < 20:
        return "HOLD", 50, "Not enough historical data to generate a strong signal."

    current_price = hist["Close"].iloc[-1]
    sma_20 = hist["Close"].rolling(20).mean().iloc[-1]
    sma_50 = hist["Close"].rolling(50).mean().iloc[-1] if len(hist) >= 50 else sma_20

    bullish_trend = current_price > sma_20 > sma_50
    pe = safe_float(info.get("trailingPE"))

    if bullish_trend:
        signal = "BUY"
        confidence = 78 if risk_level != "Low" else 65
        reason = (
            f"{ticker} is trading above both its 20-day (${sma_20:.2f}) and 50-day (${sma_50:.2f}) moving averages, "
            f"showing upward momentum. Suitable for a {risk_level} risk profile with position sizing."
        )
    elif current_price < sma_20 and current_price < sma_50:
        signal = "SELL / WAIT"
        confidence = 70
        reason = (
            f"{ticker} is trading below key moving averages (${sma_20:.2f} / ${sma_50:.2f}), "
            f"indicating downward pressure. Consider waiting for a reversal before deploying new capital."
        )
    else:
        signal = "HOLD"
        confidence = 60
        reason = (
            f"{ticker} is showing mixed momentum near ${current_price:.2f}. "
            f"Maintain current exposure and monitor upcoming macro/earnings news."
        )

    if pe:
        reason += f" Current P/E ratio is {pe:.1f}."

    return signal, confidence, reason
