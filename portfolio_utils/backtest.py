import pandas as pd
import numpy as np

def compute_portfolio_shock_result(alloc, shock_dict):
    """Compute immediate portfolio-level shock and loss metrics (unit portfolio)."""
    tickers = list(alloc.keys())
    w = np.array([alloc[t] for t in tickers], dtype=float)
    # normalize
    if w.sum() == 0:
        w = np.ones_like(w)/len(w)
    else:
        w = w / w.sum()
    shocks = np.array([shock_dict.get(t, 0.0) for t in tickers], dtype=float)
    port_return_under_shock = float(np.dot(w, shocks))
    loss_pct = -port_return_under_shock if port_return_under_shock < 0 else 0.0
    value_before = 1.0
    value_after = value_before * (1 + port_return_under_shock)
    loss_abs = max(value_before - value_after, 0.0)
    details = {tickers[i]: {"weight": float(w[i]), "shock": float(shocks[i]), "contribution": float(w[i]*shocks[i])} for i in range(len(tickers))}
    return {"portfolio_return_under_shock": port_return_under_shock, "loss_pct": loss_pct, "loss_abs": loss_abs, "value_before": value_before, "value_after": value_after, "details": details}

def build_portfolio_shock_series(index, alloc, shock_dict):
    """Return a pd.Series aligned with index with the portfolio-level shock applied at the last index."""
    s = pd.Series(0.0, index=index)
    tickers = list(alloc.keys())
    w = np.array([alloc[t] for t in tickers], dtype=float)
    if w.sum() == 0:
        w = np.ones_like(w)/len(w)
    else:
        w = w / w.sum()
    shocks = np.array([shock_dict.get(t, 0.0) for t in tickers], dtype=float)
    port_shock = float(np.dot(w, shocks))
    s.iloc[-1] = port_shock
    return s

def simulate_shock_and_rebalance(returns, alloc, shock_dict=None, uniform_shock=None, rebalance_after_days=None, rebalance_to='target'):
    """
    Simulate shock applied at last returns date, then optionally rebalance after N periods.
    Returns dict with 'value_series' and metadata.
    """
    tickers = list(alloc.keys())
    w = pd.Series(alloc)
    if w.sum() == 0:
        w = pd.Series({t: 1.0/len(tickers) for t in tickers})
    else:
        w = w / w.sum()
    rets = returns[tickers].copy()
    port_rets = (rets * w).sum(axis=1)

    # compute shock
    if shock_dict is not None:
        shocks = pd.Series([shock_dict.get(t, 0.0) for t in tickers], index=tickers)
        port_shock = float((w * shocks).sum())
    else:
        port_shock = float(uniform_shock)

    port_rets_shocked = port_rets.copy()
    port_rets_shocked.iloc[-1] = port_rets_shocked.iloc[-1] + port_shock

    value = (1 + port_rets_shocked).cumprod()

    if not rebalance_after_days:
        return {"value_series": value, "port_shock": port_shock, "rebalance": False}

    idx_last = rets.index.get_indexer([rets.index[-1]])[0]
    rebalance_idx = idx_last + rebalance_after_days
    if rebalance_idx >= len(rets):
        return {"value_series": value, "port_shock": port_shock, "rebalance": False, "note": "rebalance date out of range"}

    rebalance_date = rets.index[rebalance_idx]
    value_at_rebalance = value.loc[rebalance_date]

    if rebalance_to == 'equal':
        new_w = pd.Series({t: 1.0/len(tickers) for t in tickers})
    else:
        new_w = w.copy()

    # build post-rebalance returns starting next period
    post_rets = rets.loc[rebalance_date:]
    post_port_rets = (post_rets * new_w).sum(axis=1)
    post_value = (1 + post_port_rets).cumprod() * value_at_rebalance

    combined = pd.concat([value.loc[:rebalance_date].iloc[:-1], post_value])
    combined = combined[~combined.index.duplicated(keep='first')]
    return {"value_series": combined, "port_shock": port_shock, "rebalance": True, "rebalance_date": rebalance_date}
