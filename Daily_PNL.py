"""
Vanguard Portfolio Daily P&L Tracker
=====================================
Usage:
    python portfolio_tracker.py --csv path/to/vanguard_holdings.csv

What it does:
    1. Parses your Vanguard CSV export for ticker symbols and share counts
    2. Pulls today's 1-minute intraday data from yFinance for each holding
    3. Computes gain/loss from market open price to the most recent price
    4. Prints a per-position and total portfolio summary
"""

import argparse
import sys
import re
from datetime import datetime

import pandas as pd
import yfinance as yf
import pytz


# ── Vanguard CSV parser ────────────────────────────────────────────────────────

def parse_vanguard_csv(filepath: str) -> pd.DataFrame:
    """
    Parse a Vanguard brokerage holdings CSV export.

    Vanguard CSVs have a metadata header before the actual holdings table.
    This function scans until it finds the header row (which contains 'Symbol'),
    then reads the holdings from there, stopping at any trailing summary rows.

    Returns a DataFrame with columns: symbol, shares
    """
    # Find the line index where the real header starts
    header_line = None
    with open(filepath, "r", encoding="utf-8-sig") as f:
        lines = f.readlines()

    for i, line in enumerate(lines):
        # The holdings header row contains 'Symbol' as a column name
        if re.search(r'"?Symbol"?', line, re.IGNORECASE):
            header_line = i
            break

    if header_line is None:
        raise ValueError(
            "Could not find a 'Symbol' header row in the CSV. "
            "Make sure you are using a Vanguard brokerage holdings export."
        )

    # Read from the header line onward
    df = pd.read_csv(filepath, skiprows=header_line, thousands=",")

    # Normalise column names: strip whitespace and quotes
    df.columns = [c.strip().strip('"').lower().replace(" ", "_") for c in df.columns]

    # Keep only rows that look like real holdings:
    # - 'symbol' must be a non-empty string that isn't 'Total' or similar
    # - 'shares' (or equivalent) must be numeric
    if "symbol" not in df.columns:
        raise ValueError(f"Expected 'Symbol' column. Found: {df.columns.tolist()}")

    # Vanguard sometimes uses 'shares' or '# shares' — find it
    shares_col = next(
        (c for c in df.columns if "share" in c and "#" not in c), None
    )
    if shares_col is None:
        raise ValueError(
            f"Cannot find a shares column. Available columns: {df.columns.tolist()}"
        )

    # Drop rows where symbol is blank, 'Total', or non-string
    df = df[df["symbol"].notna()]
    df = df[df["symbol"].astype(str).str.strip() != ""]
    df = df[~df["symbol"].astype(str).str.lower().str.contains("total")]

    # Convert shares to numeric, drop any rows that fail
    df[shares_col] = pd.to_numeric(
        df[shares_col].astype(str).str.replace(",", ""), errors="coerce"
    )
    df = df[df[shares_col].notna() & (df[shares_col] > 0)]

    holdings = df[["symbol", shares_col]].copy()
    holdings.columns = ["symbol", "shares"]
    holdings["symbol"] = holdings["symbol"].astype(str).str.strip()

    return holdings.reset_index(drop=True)


# ── yFinance price fetcher ─────────────────────────────────────────────────────

def fetch_intraday(symbol: str) -> dict:
    """
    Fetch today's intraday 1-minute data for a single ticker.

    Returns a dict with:
        open_price   : first traded price at market open today
        current_price: most recent traded price
        pct_change   : percentage change from open to now
        error        : None if successful, error message string otherwise
    """
    try:
        ticker = yf.Ticker(symbol)
        # period="1d" + interval="1m" gives every minute of today's session
        hist = ticker.history(period="1d", interval="1m")

        if hist.empty:
            return {"error": f"No intraday data returned for {symbol}"}

        open_price    = float(hist["Open"].iloc[0])   # first candle open
        current_price = float(hist["Close"].iloc[-1]) # most recent close

        if open_price == 0:
            return {"error": f"Open price is 0 for {symbol} — market may be closed"}

        pct_change = (current_price - open_price) / open_price * 100

        return {
            "open_price":    open_price,
            "current_price": current_price,
            "pct_change":    pct_change,
            "error":         None,
        }

    except Exception as e:
        return {"error": str(e)}


# ── Portfolio calculator ───────────────────────────────────────────────────────

def calculate_portfolio_pnl(holdings: pd.DataFrame) -> pd.DataFrame:
    """
    For each holding, fetch intraday prices and calculate:
        - position value at open
        - position value now
        - dollar gain/loss today
        - percentage gain/loss today

    Returns an enriched DataFrame with all columns, plus a summary dict.
    """
    rows = []

    print(f"\nFetching prices for {len(holdings)} positions...\n")

    for _, row in holdings.iterrows():
        symbol = row["symbol"]
        shares = row["shares"]

        if symbol == "VMFXX":
            continue

        print(f"  {symbol:<10} {shares:>10.4f} shares  ...", end=" ", flush=True)

        price_data = fetch_intraday(symbol)

        if price_data["error"]:
            print(f"ERROR — {price_data['error']}")
            rows.append({
                "symbol":        symbol,
                "shares":        shares,
                "open_price":    None,
                "current_price": None,
                "open_value":    None,
                "current_value": None,
                "dollar_pnl":    None,
                "pct_pnl":       None,
                "error":         price_data["error"],
            })
        else:
            open_price    = price_data["open_price"]
            current_price = price_data["current_price"]
            open_value    = open_price    * shares
            current_value = current_price * shares
            dollar_pnl    = current_value - open_value
            pct_pnl       = price_data["pct_change"]

            print(
                f"open=${open_price:.2f}  now=${current_price:.2f}  "
                f"{'▲' if dollar_pnl >= 0 else '▼'} ${abs(dollar_pnl):.2f} "
                f"({pct_pnl:+.2f}%)"
            )

            rows.append({
                "symbol":        symbol,
                "shares":        shares,
                "open_price":    open_price,
                "current_price": current_price,
                "open_value":    open_value,
                "current_value": current_value,
                "dollar_pnl":    dollar_pnl,
                "pct_pnl":       pct_pnl,
                "error":         None,
            })

    return pd.DataFrame(rows)

def print_summary(results: pd.DataFrame) -> None:
    """
    Print a formatted summary table and portfolio totals.
    """
    # Separate clean results from errored ones
    clean  = results[results["error"].isna()].copy()
    errors = results[results["error"].notna()].copy()

    et = datetime.now(pytz.timezone("US/Eastern"))
    print(f"\n{'─'*65}")
    print(f"  PORTFOLIO DAILY P&L  —  {et.strftime('%A %b %d, %Y  %I:%M %p ET')}")
    print(f"{'─'*65}")

    if clean.empty:
        print("  No valid price data retrieved.")
    else:
        # Column headers
        print(f"  {'Symbol':<8} {'Shares':>10} {'Open':>9} {'Now':>9} "
              f"{'$ P&L':>11} {'% P&L':>8}")
        print(f"  {'─'*8} {'─'*10} {'─'*9} {'─'*9} {'─'*11} {'─'*8}")

        for _, row in clean.iterrows():
            arrow = "▲" if row["dollar_pnl"] >= 0 else "▼"
            print(
                f"  {row['symbol']:<8} "
                f"{row['shares']:>10.4f} "
                f"${row['open_price']:>8.2f} "
                f"${row['current_price']:>8.2f} "
                f"{arrow} ${abs(row['dollar_pnl']):>9.2f} "
                f"{row['pct_pnl']:>+7.2f}%"
            )

        # Totals
        total_open    = clean["open_value"].sum()
        total_current = clean["current_value"].sum()
        total_pnl     = clean["dollar_pnl"].sum()
        total_pct     = (total_pnl / total_open * 100) if total_open != 0 else 0
        arrow         = "▲" if total_pnl >= 0 else "▼"

        print(f"  {'─'*8} {'─'*10} {'─'*9} {'─'*9} {'─'*11} {'─'*8}")
        print(
            f"  {'TOTAL':<8} "
            f"{'':>10} "
            f"${total_open:>8.2f} "
            f"${total_current:>8.2f} "
            f"{arrow} ${abs(total_pnl):>9.2f} "
            f"{total_pct:>+7.2f}%"
        )

    if not errors.empty:
        print(f"\n  Positions with errors (excluded from totals):")
        for _, row in errors.iterrows():
            print(f"    {row['symbol']}: {row['error']}")

    print(f"{'─'*65}\n")


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Calculate daily P&L for a Vanguard brokerage portfolio."
    )
    parser.add_argument(
        "--csv",
        required=True,
        help="Path to your Vanguard holdings CSV export.",
    )
    args = parser.parse_args()

    # 1. Parse CSV
    print(f"\nReading holdings from: {args.csv}")
    try:
        holdings = parse_vanguard_csv(args.csv)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        sys.exit(1)

    print(f"Found {len(holdings)} positions:")
    for _, row in holdings.iterrows():
        print(f"  {row['symbol']:<10} {row['shares']:.4f} shares")

    # 2. Fetch prices and calculate P&L
    results = calculate_portfolio_pnl(holdings)

    # 3. Print summary
    print_summary(results)

    # 4. Optionally save results to CSV
    out_path = "daily_pnl.csv"
    results.to_csv(out_path, index=False)
    print(f"  Full results saved to: {out_path}\n")

if __name__ == "__main__":
    main()