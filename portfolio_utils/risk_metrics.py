import numpy as np
import pandas as pd
from scipy.stats import norm

def portfolio_performance(weights_dict, returns, risk_free_rate=0.0, periods_per_year=252):
    cols = list(weights_dict.keys())
    w = np.array([weights_dict[c] for c in cols])
    rets = returns[cols]
    mean = rets.mean() * periods_per_year
    port_return = float(w.dot(mean))
    cov = rets.cov() * periods_per_year
    vol = float((w.T @ cov.values @ w) ** 0.5)
    sharpe = None if vol == 0 else float((port_return - risk_free_rate) / vol)
    return {"annual_return": port_return, "annual_volatility": vol, "sharpe": sharpe}

def value_at_risk(returns, weights_dict, confidence_level=0.95, method="historical"):
    cols = list(weights_dict.keys())
    w = np.array([weights_dict[c] for c in cols])
    port_returns = (returns[cols] * w).sum(axis=1).dropna()
    if method == "historical":
        q = np.percentile(port_returns, (1 - confidence_level) * 100)
        var = -q
    else:
        mu = port_returns.mean()
        sigma = port_returns.std()
        tail_q = norm.ppf(1 - confidence_level)
        var = -(mu + sigma * tail_q)
    return float(max(var, 0.0))

def expected_shortfall(returns, weights_dict, confidence_level=0.95, method="historical"):
    cols = list(weights_dict.keys())
    w = np.array([weights_dict[c] for c in cols])
    port_returns = (returns[cols] * w).sum(axis=1).dropna()
    if method == "historical":
        threshold = np.percentile(port_returns, (1 - confidence_level) * 100)
        tail = port_returns[port_returns <= threshold]
        if len(tail) == 0:
            return 0.0
        es = -tail.mean()
    else:
        mu = port_returns.mean()
        sigma = port_returns.std()
        alpha = 1 - confidence_level
        z = norm.ppf(alpha)
        pdf_z = norm.pdf(z)
        es = -(mu + sigma * (pdf_z / alpha))
    return float(max(es, 0.0))
