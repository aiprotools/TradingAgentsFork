from langchain_core.tools import tool
from typing import Annotated
import pandas as pd
import yfinance as yf


@tool
def get_options_chain(
    ticker: Annotated[str, "ticker symbol of the company"],
    curr_date: Annotated[str, "current date in yyyy-mm-dd format"],
) -> str:
    """Retrieve the options chain (calls and puts) for the two nearest expiry dates.
    Returns strike, volume, open interest, implied volatility, bid/ask, and in-the-money status."""
    try:
        stock = yf.Ticker(ticker)
        expiries = stock.options
        if not expiries:
            return f"No options data available for {ticker}."

        selected = expiries[:2]
        frames = []
        for expiry in selected:
            chain = stock.option_chain(expiry)
            cols = ["strike", "volume", "openInterest", "impliedVolatility", "inTheMoney", "bid", "ask"]
            calls = chain.calls[cols].copy()
            puts = chain.puts[cols].copy()
            calls["type"] = "call"
            puts["type"] = "put"
            calls["expiry"] = expiry
            puts["expiry"] = expiry
            frames.extend([calls, puts])

        df = pd.concat(frames).reset_index(drop=True)
        return f"Options chain for {ticker}:\n{df.to_string()}"
    except Exception as e:
        return f"Error retrieving options chain for {ticker}: {str(e)}"


@tool
def get_options_metrics(
    ticker: Annotated[str, "ticker symbol of the company"],
    curr_date: Annotated[str, "current date in yyyy-mm-dd format"],
) -> str:
    """Compute key options sentiment metrics for the nearest expiry:
    Put/Call Ratio (volume and open interest), average implied volatility,
    IV skew (OTM puts vs OTM calls), and max pain strike.
    Includes an interpretation guide for each metric."""
    try:
        stock = yf.Ticker(ticker)
        expiries = stock.options
        if not expiries:
            return f"No options data available for {ticker}."

        nearest = expiries[0]
        chain = stock.option_chain(nearest)
        calls = chain.calls
        puts = chain.puts

        total_call_vol = calls["volume"].fillna(0).sum()
        total_put_vol = puts["volume"].fillna(0).sum()
        pcr_vol = total_put_vol / total_call_vol if total_call_vol > 0 else float("nan")

        total_call_oi = calls["openInterest"].fillna(0).sum()
        total_put_oi = puts["openInterest"].fillna(0).sum()
        pcr_oi = total_put_oi / total_call_oi if total_call_oi > 0 else float("nan")

        avg_call_iv = calls["impliedVolatility"].mean()
        avg_put_iv = puts["impliedVolatility"].mean()

        info = stock.fast_info
        current_price = getattr(info, "last_price", None) or getattr(info, "regular_market_price", None)

        iv_skew = None
        if current_price:
            otm_put_iv = puts[puts["strike"] < current_price]["impliedVolatility"].mean()
            otm_call_iv = calls[calls["strike"] > current_price]["impliedVolatility"].mean()
            if pd.notna(otm_put_iv) and pd.notna(otm_call_iv):
                iv_skew = otm_put_iv - otm_call_iv

        all_strikes = sorted(set(calls["strike"].tolist() + puts["strike"].tolist()))
        max_pain_strike = None
        min_pain = float("inf")
        for s in all_strikes:
            call_pain = ((s - calls["strike"]) * calls["openInterest"].fillna(0)).clip(lower=0).sum()
            put_pain = ((puts["strike"] - s) * puts["openInterest"].fillna(0)).clip(lower=0).sum()
            total = call_pain + put_pain
            if total < min_pain:
                min_pain = total
                max_pain_strike = s

        lines = [
            f"Options Metrics for {ticker} — Expiry: {nearest}",
            f"Current Price:              ${current_price:.2f}" if current_price else "Current Price: N/A",
            f"Put/Call Ratio (Volume):    {pcr_vol:.3f}" if pd.notna(pcr_vol) else "Put/Call Ratio (Volume): N/A",
            f"Put/Call Ratio (OI):        {pcr_oi:.3f}" if pd.notna(pcr_oi) else "Put/Call Ratio (OI): N/A",
            f"Avg Call IV:                {avg_call_iv:.1%}" if pd.notna(avg_call_iv) else "Avg Call IV: N/A",
            f"Avg Put IV:                 {avg_put_iv:.1%}" if pd.notna(avg_put_iv) else "Avg Put IV: N/A",
            f"IV Skew (OTM put - call):   {iv_skew:.4f}" if iv_skew is not None else "IV Skew: N/A",
            f"Max Pain Strike:            ${max_pain_strike}",
            "",
            "Interpretation Guide:",
            "  PCR > 1.0  → bearish sentiment (more protective puts than calls)",
            "  PCR < 0.7  → bullish sentiment (more calls than puts)",
            "  High IV    → market pricing in a large upcoming move",
            "  Positive IV Skew → downside protection being bought; bearish bias",
            "  Max Pain   → stock tends to gravitate toward this level near expiry",
        ]
        return "\n".join(lines)
    except Exception as e:
        return f"Error computing options metrics for {ticker}: {str(e)}"
