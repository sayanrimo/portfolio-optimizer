import pandas as pd
import numpy as np

def market_crash_uniform(tickers, pct=-0.2):
    """Return dict ticker -> shock_pct (negative for drop)."""
    return {t: float(pct) for t in tickers}


def sector_specific_shock(tickers, sector_tickers=None, pct=-0.3, other_pct=-0.05):
    """
    Larger shock for tickers in `sector_tickers`, smaller shock for others.
    - tickers: list of tickers
    - sector_tickers: list of tickers to hit hard
    - pct / other_pct: negative values (e.g. -0.3 for -30%)
    """
    sector = set(sector_tickers or [])
    return {t: float(pct if t in sector else other_pct) for t in tickers}


def currency_shock_fx(tickers, fx_exposed_tickers=None, main_currency_impact=-0.1):
    """
    Apply FX shock to fx_exposed_tickers (others unaffected).
    - main_currency_impact: negative decimal (e.g. -0.1)
    """
    exposed = set(fx_exposed_tickers or [])
    return {t: float(main_currency_impact if t in exposed else 0.0) for t in tickers}


def market_crash_scaled_by_volatility(tickers, prices, uniform_pct=-0.2, vol_window=None, vol_power=1.0):
    """
    Scale a uniform crash by each asset's historical volatility.
    - prices: pd.DataFrame with columns containing tickers (dates x tickers)
    - uniform_pct: negative base shock (e.g. -0.2)
    - vol_window: number of periods to compute vol (None => use all available)
    - vol_power: exponent to tune sensitivity (1.0 linear, >1 amplifies)
    Returns dict ticker -> shock_pct (floats).
    """
    if not isinstance(prices, pd.DataFrame):
        raise ValueError("prices must be a pandas DataFrame indexed by date with ticker columns.")
    
    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        raise ValueError(f"Tickers missing from prices DataFrame: {missing}")

    rets = prices[tickers].pct_change().dropna()
    if vol_window is not None and vol_window > 0:
        rets = rets.tail(vol_window)

    vol = rets.std(ddof=1)  # sample std per ticker
    vol = vol.replace(0.0, vol.mean() * 1e-6)  # avoid exact zero vol

    scale = (vol ** vol_power)
    scale_mean = float(scale.mean())
    if scale_mean == 0 or np.isnan(scale_mean):
        scale_mean = 1.0

    scale = scale / scale_mean
    shocks = {t: float(uniform_pct * float(scale.loc[t])) for t in tickers}
    return shocks


def market_crash_scaled_by_beta(tickers, prices, market_ticker, uniform_pct=-0.2, lookback=None):
    """
    Scale a uniform crash by each asset's beta to a market series.
    - prices: pd.DataFrame with ticker columns (must include market_ticker)
    - market_ticker: column name in prices representing market (e.g., 'SPY')
    - uniform_pct: negative base shock
    - lookback: number of periods to compute beta (None => use all)
    Returns dict ticker -> shock_pct (floats).
    """
    if not isinstance(prices, pd.DataFrame):
        raise ValueError("prices must be a pandas DataFrame indexed by date with ticker columns.")
    
    if market_ticker not in prices.columns:
        raise ValueError(f"market_ticker '{market_ticker}' not found in prices DataFrame.")
    
    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        raise ValueError(f"Tickers missing from prices DataFrame: {missing}")

    rets = prices[tickers + [market_ticker]].pct_change().dropna()

    # Reduce to lookback window if specified
    if lookback is not None and lookback > 0:
        rets = rets.tail(lookback)

    # If too little data, default all betas to 1
    if len(rets) < 2:
        return {t: float(uniform_pct) for t in tickers}

    mret = rets[market_ticker]

    # Market variance as float
    mvar = mret.var(ddof=1)
    try:
        mvar = float(mvar)
    except Exception:
        mvar = float(np.nan)

    betas = {}
    if mvar == 0.0 or np.isnan(mvar):
        betas = {t: 1.0 for t in tickers}
    else:
        for t in tickers:
            cov = rets[t].cov(mret)
            try:
                cov = float(cov)
            except Exception:
                cov = float(np.nan)
            beta = cov / mvar if not np.isnan(cov) else 1.0
            betas[t] = float(beta if np.isfinite(beta) else 1.0)

    # Normalize betas so mean(beta) == 1
    bvals = np.array(list(betas.values()), dtype=float)
    mean_b = float(bvals.mean()) if bvals.size > 0 else 1.0
    norm = bvals / mean_b if mean_b != 0.0 and not np.isnan(mean_b) else np.ones_like(bvals)

    shocks = {tickers[i]: float(uniform_pct * norm[i]) for i in range(len(tickers))}
    return shocks

