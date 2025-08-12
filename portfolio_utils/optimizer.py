# portfolio_utils/optimizer.py
import numpy as np
import pandas as pd
from scipy.optimize import minimize

def equal_weight_portfolio(tickers):
    n = len(tickers)
    return {t: 1.0 / n for t in tickers}

def _annualize_returns_and_cov(returns, periods_per_year=252):
    """
    returns: DataFrame of periodic returns (e.g., daily)
    returns mean as periodic mean; convert to annual by multiplying periods_per_year.
    cov is sample covariance of periodic returns; convert to annual by multiplying periods_per_year.
    """
    mu_periodic = returns.mean()  # periodic mean
    mu_annual = mu_periodic * periods_per_year
    cov_periodic = returns.cov()
    cov_annual = cov_periodic * periods_per_year
    return mu_annual.values, cov_annual.values, returns.columns.tolist()

def optimize_mean_variance(returns, allow_short=False, periods_per_year=252, regularize=1e-6):
    """
    Minimum-variance portfolio (no target return):
    w* ∝ Σ^{-1} 1
    If allow_short is False, negative weights are clipped and re-normalized (simple long-only approx).
    Returns dict ticker->weight.
    """
    mu_annual, cov_annual, tickers = _annualize_returns_and_cov(returns, periods_per_year)
    # regularize cov in case it's near-singular
    cov = cov_annual.copy()
    cov = cov + np.eye(len(cov)) * regularize
    ones = np.ones(len(tickers))
    # solve Sigma x = ones  (more stable than explicit inverse)
    try:
        raw = np.linalg.solve(cov, ones)
    except np.linalg.LinAlgError:
        cov += np.eye(len(cov)) * (regularize * 10)
        raw = np.linalg.solve(cov, ones)
    w = raw / raw.sum()
    if not allow_short:
        w = np.clip(w, 0, None)
        if w.sum() == 0:
            w = np.ones_like(w) / len(w)
        else:
            w = w / w.sum()
    return {tickers[i]: float(w[i]) for i in range(len(tickers))}

def _min_variance_given_target(cov, mu, target, allow_short=False):
    """
    Solve: minimize w^T cov w  subject to sum(w)=1 and mu^T w = target.
    mu and target are in the same units (annual).
    cov is the annual covariance matrix.
    """
    n = len(mu)
    # objective
    def obj(w):
        return float(w @ cov @ w)

    # constraints
    cons = (
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        {"type": "eq", "fun": lambda w: float(w @ mu) - target},
    )
    # bounds
    if allow_short:
        bounds = tuple((None, None) for _ in range(n))
    else:
        bounds = tuple((0.0, 1.0) for _ in range(n))

    # initial guess: equal-weight
    x0 = np.ones(n) / n

    res = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol":1e-9, "maxiter":1000})
    if not res.success:
        # fallback: try a relaxed tolerance or use result.x anyway
        # raise RuntimeError(f"Optimization failed: {res.message}")
        pass
    w = res.x
    # normalize if small numerical drift
    if not allow_short:
        w = np.clip(w, 0.0, None)
    if abs(w.sum() - 1.0) > 1e-8:
        w = w / w.sum()
    return w

def optimize_target_return(returns, target_return_annual, allow_short=False, periods_per_year=252, regularize=1e-6):
    """
    Find the minimum-variance portfolio that achieves a given annual target return.

    - returns: DataFrame of periodic returns (e.g., daily).
    - target_return_annual: desired annual return (e.g., 0.12 for 12% p.a.).
    - allow_short: if False, enforce long-only via bounds [0,1].
    - periods_per_year: used to annualize means and covariances.
    Returns dict ticker->weight.
    """
    mu_annual, cov_annual, tickers = _annualize_returns_and_cov(returns, periods_per_year)
    cov = cov_annual + np.eye(len(cov_annual)) * regularize
    w = _min_variance_given_target(cov, mu_annual, float(target_return_annual), allow_short=allow_short)
    return {tickers[i]: float(w[i]) for i in range(len(tickers))}

def efficient_frontier(returns, num_points=50, allow_short=False, periods_per_year=252, regularize=1e-6):
    """
    Compute an efficient frontier (list of portfolios) by sweeping target annual returns.

    Returns:
      dict with keys:
        - 'targets': array of target annual returns used
        - 'weights': list of weight dicts (one per point)
        - 'rets': array of achieved annual returns
        - 'vols': array of annual volatilities
    Notes:
      The target range is chosen between min(asset_annual_return) and max(asset_annual_return).
      For long-only the frontier will be within that range.
    """
    mu_annual, cov_annual, tickers = _annualize_returns_and_cov(returns, periods_per_year)
    cov = cov_annual + np.eye(len(cov_annual)) * regularize

    # use individual asset annual returns to set target grid
    asset_rets = mu_annual
    tmin = float(asset_rets.min())
    tmax = float(asset_rets.max())
    if tmin == tmax:
        # degenerate: all assets have same mean -> small range around that
        tmin = tmin - 0.01
        tmax = tmax + 0.01

    targets = np.linspace(tmin, tmax, num_points)
    weights_list = []
    rets = []
    vols = []
    for tr in targets:
        try:
            w = _min_variance_given_target(cov, mu_annual, tr, allow_short=allow_short)
        except Exception:
            # fallback to minimum-variance if problem fails
            w = np.linalg.solve(cov, np.ones(len(mu_annual)))
            w = w / w.sum()
        # compute achieved return and volatility (annual)
        port_ret = float(w @ mu_annual)
        port_vol = float(np.sqrt(w @ cov @ w))
        weights_list.append({tickers[i]: float(w[i]) for i in range(len(tickers))})
        rets.append(port_ret)
        vols.append(port_vol)

    return {"targets": targets, "weights": weights_list, "rets": np.array(rets), "vols": np.array(vols)}
