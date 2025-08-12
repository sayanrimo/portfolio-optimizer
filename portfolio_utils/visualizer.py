import matplotlib.pyplot as plt
import pandas as pd

def compute_drawdown(series):
    peak = series.cummax()
    drawdown = (series - peak) / peak
    return drawdown

def plot_price_series(prices):
    fig, ax = plt.subplots(figsize=(10,4))
    prices.plot(ax=ax)
    ax.set_title("Price Series")
    return fig

def plot_cumulative_returns(returns, alloc):
    weights = pd.Series(alloc)
    port = (returns[weights.index] * weights).sum(axis=1)
    cum = (1 + port).cumprod()
    fig, ax = plt.subplots(figsize=(10,4))
    cum.plot(ax=ax)
    ax.set_title("Cumulative Portfolio Growth")
    return fig

def plot_drawdown_comparison(returns, alloc_opt, alloc_eq, shock_series=None, rebalance_after_days=None):
    w_opt = pd.Series(alloc_opt)
    w_eq = pd.Series(alloc_eq)
    port_opt = (returns[w_opt.index] * w_opt).sum(axis=1)
    port_eq = (returns[w_eq.index] * w_eq).sum(axis=1)
    if shock_series is not None:
        port_opt = port_opt.add(shock_series, fill_value=0)
        port_eq = port_eq.add(shock_series, fill_value=0)
    cum_opt = (1 + port_opt).cumprod()
    cum_eq = (1 + port_eq).cumprod()

    # optional naive rebalance (handled in backtest for realistic sim)
    draw_opt = compute_drawdown(cum_opt)
    draw_eq = compute_drawdown(cum_eq)

    fig, ax = plt.subplots(figsize=(10,5))
    draw_opt.plot(ax=ax, label="Optimized drawdown")
    draw_eq.plot(ax=ax, label="Equal-weight drawdown")
    ax.set_ylabel("Drawdown")
    ax.legend()
    return fig
