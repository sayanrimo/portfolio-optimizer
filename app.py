import streamlit as st
import pandas as pd
import io
from portfolio_utils import data_loader, optimizer, risk_metrics, visualizer, scenarios, backtest, report_generator

st.set_page_config(page_title="Portfolio Optimization & Stress Testing", layout="wide")
st.title("Portfolio Optimization & Stress Testing Dashboard")

# Sidebar - data / settings
st.sidebar.header("Data & Period")
tickers_text = st.sidebar.text_input("Tickers (comma separated)", "AAPL,MSFT,GOOGL,AMZN")
start_date = st.sidebar.date_input("Start date", value=pd.to_datetime("2019-01-01"))
end_date = st.sidebar.date_input("End date", value=pd.to_datetime("2024-12-31"))
freq = st.sidebar.selectbox("Return frequency", ["D", "W", "M"], index=0)

if st.sidebar.button("Load prices"):
    tickers = [t.strip().upper() for t in tickers_text.split(",") if t.strip()]
    prices = data_loader.get_price_data(tickers, start_date, end_date)
    returns = data_loader.compute_returns(prices, freq=freq)
    st.session_state["prices"] = prices
    st.session_state["returns"] = returns
    st.session_state["tickers"] = tickers

if "prices" not in st.session_state:
    st.info("Please load price data using the sidebar.")
    st.stop()

prices = st.session_state["prices"]
returns = st.session_state["returns"]
tickers = st.session_state["tickers"]

# Layout: tabs
tab_opt, tab_risk, tab_scen, tab_backtest, tab_report = st.tabs(
    ["Optimization", "Risk Metrics", "Scenarios & Stress Test", "Backtest & Rebalance", "Download Report"]
)

with tab_opt:
    st.header("Portfolio Optimization")
    st.write("Choose an optimization method. You can compute a minimum-variance portfolio, an equal-weight portfolio, a portfolio that meets a target annual return, or compute an efficient frontier.")

    algo = st.selectbox("Method", ["Minimum-variance", "Equal-weight", "Target-return (min variance)", "Efficient frontier"])

    # Common option: allow shorting
    allow_short = st.checkbox("Allow short (negative) weights", value=False)

    # Containers for outputs
    alloc = None
    frontier_result = None

    if algo == "Equal-weight":
        alloc = optimizer.equal_weight_portfolio(tickers)

    elif algo == "Minimum-variance":
        alloc = optimizer.optimize_mean_variance(returns, allow_short=allow_short)

    elif algo == "Target-return (min variance)":
        st.write("Find the minimum-variance portfolio that achieves a target **annual** return.")
        # let user enter target annual return as percent or decimal
        target_pct = st.number_input("Target annual return (%)", min_value=-100.0, max_value=500.0, value=12.0, step=0.5)
        target_annual = float(target_pct) / 100.0
        try:
            alloc = optimizer.optimize_target_return(returns, target_return_annual=target_annual, allow_short=allow_short)
        except Exception as e:
            st.error(f"Target-return optimization failed: {e}")
            st.stop()

    else:  # Efficient frontier
        st.write("Compute an efficient frontier (min variance for a range of target returns).")
        num_points = st.slider("Number of frontier points", min_value=10, max_value=200, value=50, step=5)
        frontier_result = optimizer.efficient_frontier(returns, num_points=num_points, allow_short=allow_short)

        # show frontier plot (volatility on x, return on y)
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(frontier_result["vols"], frontier_result["rets"], marker="o", markersize=4, linestyle='-')
        ax.set_xlabel("Annual Volatility")
        ax.set_ylabel("Annual Return")
        ax.set_title("Efficient Frontier")
        ax.grid(True)

        # Let user pick a point on frontier
        idx = st.slider("Pick a frontier point index", 0, len(frontier_result["weights"]) - 1, int(len(frontier_result["weights"]) // 2))
        chosen_weights = frontier_result["weights"][idx]
        chosen_ret = frontier_result["rets"][idx]
        chosen_vol = frontier_result["vols"][idx]
        # highlight chosen point
        ax.scatter([chosen_vol], [chosen_ret], color="red", s=50, zorder=5)
        st.pyplot(fig)

        st.subheader("Chosen frontier point")
        st.write(f"Index: {idx} — Annual return: {chosen_ret:.4f}, Annual vol: {chosen_vol:.4f}")
        alloc = chosen_weights

    # Show allocation and performance if available
    if alloc is not None:
        st.subheader("Allocation")
        st.table(pd.DataFrame.from_dict(alloc, orient="index", columns=["weight"]))

        perf = risk_metrics.portfolio_performance(alloc, returns)
        st.subheader("Annualized performance (from historical returns)")
        st.json(perf)

        # quick download of weights (pass CSV string to download_button)
        weights_df = pd.DataFrame.from_dict(alloc, orient="index", columns=["weight"])
        csv_str = weights_df.to_csv()  # string
        st.download_button(
            "Download allocation CSV",
            data=csv_str,
            file_name="allocation.csv",
            mime="text/csv"
        )
    else:
        st.info("No allocation computed yet. Select a method and run.")

with tab_risk:
    st.header("Risk Metrics (VaR & ES)")
    var_method = st.selectbox("VaR method", ["historical", "parametric"])
    show_es = st.checkbox("Also compute Expected Shortfall (ES)", value=True)

    st.write("Selected portfolio (from Optimization tab):")
    st.table(pd.DataFrame.from_dict(alloc, orient="index", columns=["weight"]))

    var95 = risk_metrics.value_at_risk(returns, alloc, 0.95, method=var_method)
    var99 = risk_metrics.value_at_risk(returns, alloc, 0.99, method=var_method)
    st.metric("VaR (95%)", f"{var95:.4f}")
    st.metric("VaR (99%)", f"{var99:.4f}")

    if show_es:
        es95 = risk_metrics.expected_shortfall(returns, alloc, 0.95, method=var_method)
        es99 = risk_metrics.expected_shortfall(returns, alloc, 0.99, method=var_method)
        st.metric("ES (95%)", f"{es95:.4f}")
        st.metric("ES (99%)", f"{es99:.4f}")

    st.subheader("Return series (first rows)")
    st.dataframe(returns.head())

with tab_scen:
    st.header("Scenario Library & Stress Test")

    # Scenario selector (added scaled/ beta options)
    scenario_choice = st.selectbox(
        "Choose scenario",
        [
            "Market Crash (uniform)",
            "Market Crash (volatility-scaled)",
            "Market Crash (beta-scaled)",
            "Sector-specific",
            "Currency shock"
        ],
    )

    # Common: uniform magnitude
    pct = st.slider("Base crash magnitude (%)", 5, 60, 20) / 100.0

    # Build scenario dict (ticker -> shock_pct)
    scenario = None

    if scenario_choice == "Market Crash (uniform)":
        st.info("Uniform shock applies the same % drop to every asset — all portfolios will show the same immediate % loss.")
        scenario = scenarios.market_crash_uniform(tickers, pct=-pct)

    elif scenario_choice == "Market Crash (volatility-scaled)":
        vol_power = st.number_input("Volatility scaling power (vol^power, 1.0 = linear)", min_value=0.0, value=1.0, step=0.1)
        st.write("This scales the base crash by each asset's historical volatility so higher-vol assets get hit harder.")
        # requires prices DataFrame
        scenario = scenarios.market_crash_scaled_by_volatility(tickers, prices, uniform_pct=-pct, vol_power=vol_power)

    elif scenario_choice == "Market Crash (beta-scaled)":
        st.write("Scale crash by beta to a market proxy (choose one of your tickers as market proxy).")
        market_proxy = st.selectbox("Market proxy (for beta calculation)", options=tickers, index=0)
        lookback = st.number_input("Beta lookback (periods, 0 = all available)", min_value=0, value=0, step=1)
        lb = None if lookback == 0 else int(lookback)
        scenario = scenarios.market_crash_scaled_by_beta(tickers, prices, market_ticker=market_proxy, uniform_pct=-pct, lookback=lb)

    elif scenario_choice == "Sector-specific":
        sector_ticker = st.selectbox("Ticker to hit (sector)", tickers)
        big_pct = st.slider("Sector drop (%)", 10, 80, 40) / 100.0
        other_pct = st.slider("Other assets drop (%)", 0, 30, 10) / 100.0
        scenario = scenarios.sector_specific_shock(tickers, sector_tickers=[sector_ticker], pct=-big_pct, other_pct=-other_pct)

    else:  # Currency shock
        fx_pct = st.slider("Currency EM shock (%)", 1, 40, 15) / 100.0
        fx_exposed = st.multiselect("FX-exposed tickers", options=tickers, default=tickers[:2])
        scenario = scenarios.currency_shock_fx(tickers, fx_exposed_tickers=fx_exposed, main_currency_impact=-fx_pct)

    # Allow per-asset manual overrides
    st.write("Per-asset shocks (first 10 shown)")
    st.table(pd.Series(scenario).iloc[:10].rename("shock_pct"))

    with st.expander("Manually edit per-asset shocks (overrides generated scenario)"):
        custom_shocks = {}
        any_custom = False
        for t in tickers:
            default_val = float(scenario.get(t, 0.0))
            v = st.number_input(f"Shock for {t} (decimal, e.g. -0.10 for -10%)", value=default_val, format="%.4f", key=f"custom_shock_{t}")
            custom_shocks[t] = float(v)
            if abs(v - default_val) > 1e-12:
                any_custom = True
        if any_custom:
            scenario = custom_shocks
            st.success("Using custom per-asset shocks you entered.")

    # Show application date (we apply shock at last returns index)
    shock_date = returns.index[-1]
    st.write(f"Shock will be applied at last data point: {shock_date.date()}")

    # Compute portfolio-level shock and stress test results for optimized and equal-weight
    opt_shock_res = backtest.compute_portfolio_shock_result(alloc, scenario)
    eq_alloc = optimizer.equal_weight_portfolio(tickers)
    eq_shock_res = backtest.compute_portfolio_shock_result(eq_alloc, scenario)

    st.subheader("Stress Test summary (shock applied now)")
    df_shock_summary = pd.DataFrame({
        "Portfolio": ["Optimized", "Equal-weight"],
        "Loss (%)": [opt_shock_res["loss_pct"], eq_shock_res["loss_pct"]],
        "Loss (abs on unit portfolio)": [opt_shock_res["loss_abs"], eq_shock_res["loss_abs"]]
    })
    st.table(df_shock_summary)

    # Drawdown comparison plot (shock applied)
    rebalance_days = st.number_input("Optional: rebalance after N periods (enter 0 for no rebalance)", min_value=0, value=0, step=1)
    shock_series = backtest.build_portfolio_shock_series(returns.index, alloc, scenario)  # series aligned with returns
    fig = visualizer.plot_drawdown_comparison(returns, alloc, eq_alloc, shock_series, rebalance_after_days=(rebalance_days or None))
    st.pyplot(fig)

with tab_backtest:
    st.header("Backtest: Shock + Rebalance Simulation")
    rebalance_after = st.number_input("Rebalance after (periods)", min_value=0, value=30, step=1)
    rebalance_to_equal = st.checkbox("Rebalance to equal-weight (otherwise back to optimized)", value=False)

    bt_result_opt = backtest.simulate_shock_and_rebalance(returns, alloc, shock_dict=scenario, rebalance_after_days=(rebalance_after or None),
                                                         rebalance_to=('equal' if rebalance_to_equal else 'target'))
    st.subheader("Value series (Optimized portfolio after shock and rebalance simulation)")
    st.line_chart(bt_result_opt["value_series"])
    st.write("Metadata:")
    st.json({k: v for k, v in bt_result_opt.items() if k != "value_series"})

with tab_report:
    st.header("Generate PDF Stress-Test Report")
    report_title = st.text_input("Report title", "Stress Test Report")
    include_plots = st.checkbox("Include plots in PDF", value=True)
    if st.button("Generate & Download PDF"):
        # build small set of plots to include
        figs = {}
        figs["drawdown"] = visualizer.plot_drawdown_comparison(returns, alloc, eq_alloc, shock_series, rebalance_after_days=(rebalance_days or None))
        pdf_bytes = report_generator.generate_stress_report_pdf_bytes(report_title, perf, eq_perf := risk_metrics.portfolio_performance(eq_alloc, returns),
                                                                      opt_shock_res, eq_shock_res, plots=(figs if include_plots else {}))
        st.download_button("Download PDF", data=pdf_bytes, file_name="stress_test_report.pdf", mime="application/pdf")
