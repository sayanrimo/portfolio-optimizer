# portfolio_utils/data_loader.py
import yfinance as yf
import pandas as pd

def _debug_columns_info(data):
    """Return a short string describing the DataFrame columns (for helpful errors)."""
    if data is None:
        return "<no data>"
    try:
        cols = list(data.columns)
        # If MultiIndex, show tuples
        if isinstance(data.columns, pd.MultiIndex):
            cols = [tuple(c) for c in data.columns]
        return str(cols[:20]) + (", ..." if len(cols) > 20 else "")
    except Exception as e:
        return f"<could not inspect columns: {e}>"

def get_price_data(tickers, start_date, end_date):
    """
    Download Adjusted Close prices and return DataFrame (dates x tickers).
    Robustly handles:
      - single ticker (Series or DataFrame)
      - multiple tickers (MultiIndex returned by yfinance)
      - cases where 'Adj Close' isn't present (falls back to 'Close' or assumes columns are tickers)
    Returns:
      pd.DataFrame with columns = tickers (strings)
    Raises:
      ValueError with helpful message if no usable price columns found.
    """
    # Download raw data
    data = yf.download(tickers, start=start_date, end=end_date, progress=False, threads=True, auto_adjust=False)

    if data is None or data.empty:
        raise ValueError(f"No data downloaded for tickers={tickers} in {start_date}..{end_date}.")

    # If yfinance returns a MultiIndex (common when multiple tickers), try to extract 'Adj Close'
    try:
        if isinstance(data.columns, pd.MultiIndex):
            # Preferred: level 0 contains 'Adj Close'
            level0 = list(data.columns.get_level_values(0))
            # find exact 'Adj Close' ignoring case/spaces
            matches = [lvl for lvl in set(level0) if str(lvl).strip().lower() in ("adj close", "adj_close", "adjusted close", "adjusted_close", "adjclose")]
            if matches:
                chosen = matches[0]
                df = data[chosen]
            elif "Adj Close" in set(level0):
                df = data["Adj Close"]
            else:
                # fallback: if second level contains tickers and first level contains OHLC names, try to locate 'Close' or 'Adjusted'
                if "Close" in set(level0):
                    df = data["Close"]
                else:
                    # As a last resort, try to reshape: some versions may return (ticker, field) ordering
                    # Try to find any level that looks like a price field and pick it
                    possible_price_levels = [lvl for lvl in set(level0) if 'close' in str(lvl).lower() or 'adj' in str(lvl).lower()]
                    if possible_price_levels:
                        df = data[possible_price_levels[0]]
                    else:
                        raise KeyError("Adj Close not found in MultiIndex columns.")
        else:
            # Single-level columns
            if "Adj Close" in data.columns:
                df = data["Adj Close"]
            elif "Adj_Close" in data.columns:
                df = data["Adj_Close"]
            elif "Adjusted Close" in data.columns:
                df = data["Adjusted Close"]
            elif "Close" in data.columns:
                # fallback to Close if adjusted not available
                df = data["Close"]
            else:
                # Maybe data is already a table of adjusted prices (columns are tickers)
                # Heuristic: if columns match tickers, assume it's price data
                cols = [str(c).upper() for c in data.columns]
                input_tickers = [t.strip().upper() for t in (tickers if isinstance(tickers, (list, tuple)) else [tickers])]
                if all(c in input_tickers for c in cols) or len(cols) <= len(input_tickers):
                    df = data.copy()
                else:
                    raise KeyError("Could not find price columns among DataFrame columns.")
    except KeyError as e:
        # rethrow with helpful diagnostics
        colinfo = _debug_columns_info(data)
        raise KeyError(f"Failed to extract 'Adj Close' (or other price column) from yfinance result. "
                       f"Columns sample: {colinfo}. Original error: {e}") from e

    # Ensure result is a DataFrame (not a Series)
    if isinstance(df, pd.Series):
        # name the column appropriately: if tickers is a list and length 1 use that ticker name
        if isinstance(tickers, (list, tuple)) and len(tickers) == 1:
            df = df.to_frame(name=tickers[0].strip().upper())
        else:
            df = df.to_frame()

    # If columns are not the tickers, try to rename them to tickers when possible
    # For MultiIndex extraction, df.columns likely are tickers already. If not, attempt mapping:
    if list(df.columns) != [c.strip().upper() for c in df.columns]:
        try:
            df.columns = [str(c).strip().upper() for c in df.columns]
        except Exception:
            pass

    # Drop all-empty rows (days with no data across all tickers)
    df = df.dropna(how="all")
    if df.empty:
        raise ValueError(f"After extracting price columns, no data remains. Columns: {_debug_columns_info(data)}")

    return df

def compute_returns(prices, freq="D"):
    """Compute percent returns. freq: 'D' daily, 'W' weekly, 'M' monthly."""
    if freq == "D":
        return prices.pct_change().dropna()
    elif freq == "W":
        return prices.resample("W").last().pct_change().dropna()
    else:
        return prices.resample("M").last().pct_change().dropna()
