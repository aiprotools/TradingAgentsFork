from langchain_core.tools import tool
from typing import Annotated
import requests
import pandas as pd


@tool
def get_google_trends(
    company_name: Annotated[str, "company or product name to search Google Trends for"],
    curr_date: Annotated[str, "current date in yyyy-mm-dd format"],
) -> str:
    """Retrieve Google Trends search interest for a company or product over the past 90 days.
    Returns a weekly time series (interest 0-100) and the top related search queries.
    High/rising interest signals growing consumer demand; falling interest may signal product fatigue."""
    try:
        from pytrends.request import TrendReq

        pt = TrendReq(hl="en-US", tz=0)
        pt.build_payload([company_name], timeframe="today 3-m")

        interest = pt.interest_over_time()
        if interest.empty:
            return f"No Google Trends data found for '{company_name}'."

        interest = interest.drop(columns=["isPartial"], errors="ignore")

        related = pt.related_queries()
        top_block = ""
        entry = related.get(company_name, {})
        if entry and entry.get("top") is not None:
            top_df = entry["top"].head(10)
            top_block = f"\nTop related queries:\n{top_df.to_string(index=False)}"

        rising_block = ""
        if entry and entry.get("rising") is not None:
            rising_df = entry["rising"].head(10)
            rising_block = f"\nRising related queries:\n{rising_df.to_string(index=False)}"

        return (
            f"Google Trends for '{company_name}' (last 90 days):\n"
            f"{interest.to_string()}"
            f"{top_block}"
            f"{rising_block}"
        )
    except Exception as e:
        return f"Error retrieving Google Trends for '{company_name}': {str(e)}"


@tool
def get_sec_revenue_segments(
    ticker: Annotated[str, "ticker symbol of the company"],
    curr_date: Annotated[str, "current date in yyyy-mm-dd format"],
) -> str:
    """Retrieve annual revenue figures and available business segment data from
    SEC EDGAR XBRL filings (free, no API key required).
    Returns the last 5 annual revenue data points and any segment-level revenue fields reported."""
    try:
        headers = {"User-Agent": "TradingAgents research@tradingagents.ai"}

        # Resolve ticker → CIK
        resp = requests.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers=headers,
            timeout=15,
        )
        resp.raise_for_status()

        ticker_clean = ticker.upper().split(".")[0]
        cik = None
        company_name = ticker
        for entry in resp.json().values():
            if entry["ticker"].upper() == ticker_clean:
                cik = str(entry["cik_str"]).zfill(10)
                company_name = entry["title"]
                break

        if not cik:
            return f"CIK not found for ticker {ticker} in SEC EDGAR."

        # Fetch XBRL company facts
        facts_resp = requests.get(
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json",
            headers=headers,
            timeout=30,
        )
        facts_resp.raise_for_status()
        us_gaap = facts_resp.json().get("facts", {}).get("us-gaap", {})

        lines = [f"SEC Revenue Data for {company_name} ({ticker})"]

        # Try common revenue XBRL concepts in priority order
        revenue_concepts = [
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues",
            "SalesRevenueNet",
            "SalesRevenueGoodsNet",
        ]
        found = False
        for concept in revenue_concepts:
            if concept not in us_gaap:
                continue
            usd_entries = us_gaap[concept].get("units", {}).get("USD", [])
            annual = [
                e for e in usd_entries
                if e.get("form") == "10-K" and e.get("end", "") <= curr_date
            ]
            annual.sort(key=lambda x: x["end"], reverse=True)
            annual = annual[:5]
            if annual:
                lines.append(f"\nAnnual Revenue ({concept}):")
                for e in annual:
                    lines.append(f"  {e['end']}: ${e['val'] / 1e9:.2f}B")
                found = True
                break

        if not found:
            lines.append("No standard annual revenue XBRL data found.")

        # Surface any segment-specific revenue fields
        segment_fields = [k for k in us_gaap if "Segment" in k and "Revenue" in k]
        if segment_fields:
            lines.append(f"\nSegment revenue fields available in XBRL:")
            for field in segment_fields[:10]:
                usd_entries = us_gaap[field].get("units", {}).get("USD", [])
                recent = [
                    e for e in usd_entries
                    if e.get("form") in ("10-K", "10-Q") and e.get("end", "") <= curr_date
                ]
                recent.sort(key=lambda x: x["end"], reverse=True)
                if recent:
                    latest = recent[0]
                    lines.append(f"  {field}: ${latest['val'] / 1e9:.2f}B (period: {latest['end']})")

        return "\n".join(lines)
    except Exception as e:
        return f"Error fetching SEC data for {ticker}: {str(e)}"
