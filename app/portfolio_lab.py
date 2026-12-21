"""Portfolio workspace, independent of the selected single-symbol strategy."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from archive import database
from charts import RED, lines, plot
from labs import risk_view

from quantis.backtesting.portfolio import PortfolioSettings, PortfolioStudy, run_portfolio
from quantis.portfolio.allocation import METHODS, contributions, frontier
from quantis.reporting.portfolio import bundle
from quantis.statistics.performance import display


def portfolio_inputs(data: pd.DataFrame) -> tuple[pd.DataFrame, PortfolioSettings]:
    symbols = list(data.symbol.unique())
    chosen = st.multiselect("Portfolio assets", symbols, default=symbols)
    if len(chosen) < 2:
        st.info("Choose at least two assets on a common calendar in one currency.")
        st.stop()
    universe = data[data.symbol.isin(chosen)]
    dates = universe.groupby("symbol").date.agg(["min", "max"])
    lo, hi = dates["min"].max().date(), dates["max"].min().date()
    if lo >= hi:
        raise ValueError("Assets have no common history.")
    window = st.date_input("Portfolio window", (lo, hi), min_value=lo, max_value=hi)
    if len(window) != 2:
        st.stop()
    bars = universe[universe.date.between(*map(pd.Timestamp, window))]
    if bars.symbol.nunique() != len(chosen):
        raise ValueError("All selected assets require price history in the portfolio window.")
    n = bars.date.nunique()
    if n < 5:
        raise ValueError("At least five sessions are required.")
    method = st.selectbox("Construction", METHODS, index=1)
    mode = st.selectbox(
        "Estimation",
        ["Rolling", "Expanding", "Frozen"],
        help="Rolling keeps a fixed history. Expanding adds every observed return. Frozen reuses the initial target.",
    )
    training = st.number_input(
        "Initial training returns", 2, n - 3, min(252, int(0.7 * (n - 1)), n - 3)
    )
    interval = st.number_input("Rebalance every N sessions", 1, n, max(1, min(21, n)))
    cap = st.slider("Maximum weight (%)", 1, 100, 100) / 100
    reserve = st.slider("Reserve (%)", 0, 95, 0) / 100
    target = (
        st.slider("Annual volatility ceiling (%)", 1, 50, 10) / 100
        if method == "Volatility target"
        else 0.12
    )
    with st.expander("Capital & execution"):
        capital = st.number_input("Initial capital", 1.0, 1e12, 100000.0)
        rf = st.number_input("Annual risk-free (%)", -10.0, 50.0, 3.0) / 100
        fee = st.number_input("Fees (bp)", 0.0, 100.0, 2.0)
        spread = st.number_input("Full spread (bp)", 0.0, 100.0, 4.0)
        slip = st.number_input("Slippage (bp)", 0.0, 100.0, 1.0)
    return bars, PortfolioSettings(
        method=method,
        training=training,
        interval=interval,
        mode=mode,
        reserve=reserve,
        cap=cap,
        target=target,
        capital=capital,
        rf=rf,
        fee=fee,
        spread=spread,
        slip=slip,
    )


@st.cache_data(max_entries=4, show_spinner="Simulating next-open rebalances…")
def calculate(data: pd.DataFrame, settings: str) -> PortfolioStudy:
    return run_portfolio(data, PortfolioSettings.model_validate_json(settings))


def allocation_view(study: PortfolioStudy) -> None:
    cfg = study.settings
    ledger = study.portfolio.ledger
    st.subheader("Closing weights · including drift")
    fig = go.Figure()
    for symbol, weights in study.portfolio.weights.items():
        fig.add_scatter(
            x=weights.index,
            y=weights,
            name=str(symbol),
            stackgroup="allocation",
            hovertemplate="%{y:.2%}",
        )
    fig.add_scatter(
        x=ledger.index,
        y=ledger.cash_weight,
        name="Cash reserve",
        stackgroup="allocation",
        hovertemplate="%{y:.2%}",
    )
    plot(fig, 275, True)
    st.caption(
        f"Final cash {ledger.cash_weight.iloc[-1]:.2%}  ·  Concentration {ledger.concentration.iloc[-1]:.3f}  ·  Variance shares use the evaluation sample and final weights."
    )
    st.dataframe(
        study.exposures().style.format(
            {"Closing weight": "{:.2%}", "Units": "{:,.4f}", "Variance share": "{:.2%}"},
            na_rep="N/A",
        )
    )
    st.subheader("Inspect an optimization")
    date = st.selectbox(
        "Decision close",
        study.targets.index[::-1].tolist(),
        format_func=lambda d: d.strftime("%d %b %Y"),
    )
    review = study.reviews.loc[date]
    train = study.returns.loc[review.train_start : review.train_end]
    target = study.targets.loc[date]
    st.caption(
        f"Fitted on {len(train)} returns through {review.train_end:%d %b %Y}  ·  {review.status} on {review.session:%d %b %Y}"
    )
    a, b, c = st.columns(3)
    a.metric("Estimated annual return", f"{review.annual_mean:.2%}")
    b.metric("Estimated volatility", f"{review.annual_volatility:.2%}")
    c.metric("Target cash", f"{max(0, 1 - target.sum()):.2%}")
    st.dataframe(
        pd.concat(
            [
                target.rename("Target"),
                (train.mean() * 252).rename("Annual mean"),
                contributions(train, target).rename("Variance share"),
            ],
            axis=1,
        ).style.format("{:.2%}", na_rep="N/A")
    )
    st.subheader("Annualized training covariance")
    st.dataframe((train.cov() * 252).round(6))
    st.caption(
        "Estimates are sensitive to sample noise. The frontier holds the configured reserve fixed."
    )
    if st.checkbox("Compute efficient frontier"):
        f = frontier(train, cfg.cap, cfg.reserve)
        if f.empty:
            st.info("No distinct feasible frontier points.")
        else:
            lines(f.set_index("Volatility"), 260, True)
            st.caption("Horizontal axis is annualized volatility in decimal units.")


def portfolio_view(data: pd.DataFrame, cfg: PortfolioSettings, source: str, basis: str) -> None:
    st.html(
        f'<div class="eyebrow">QUANTIS &nbsp; / &nbsp; {source} &nbsp; / &nbsp; {basis} prices</div>'
    )
    st.title("Portfolio laboratory")
    st.caption(
        f"{cfg.method}   ·   {data.symbol.nunique()} assets   ·   {cfg.mode}   /   {cfg.training} initial returns   /   Every {cfg.interval} sessions   /   {cfg.rate * 10000:g} bp per side"
    )
    if (data.groupby("symbol").close.pct_change(fill_method=None).abs() > 0.25).any():
        st.warning("Daily price move above 25%. Check corporate actions and price basis.")
    study = calculate(data, cfg.model_dump_json())
    book = study.portfolio
    ledger = book.ledger
    summary = study.summary()
    issues = study.reviews.status.str.startswith(("Skipped", "Rejected"))
    if issues.any():
        st.warning(
            f"{issues.sum()} of {len(issues)} reviews could not trade. Positions carried forward. See Execution for reasons."
        )
    for col, key in zip(
        st.columns(4), ["Total return", "Sharpe", "Max drawdown", "Volatility"], strict=True
    ):
        col.metric(key, display(key, summary.loc[key, "Portfolio"]))
    st.caption(
        f"Out of sample   ·   {ledger.index[1]:%d %b %Y} – {ledger.index[-1]:%d %b %Y}   ·   {len(ledger) - 1:,} sessions   ·   First decision at the {ledger.index[0]:%d %b %Y} close"
    )
    perf, alloc, risk, execution = st.tabs(
        ["Performance", "Allocation", "Portfolio risk", "Execution"]
    )
    with perf:
        with st.container(border=True):
            st.subheader("Cumulative return after costs")
            equity = pd.DataFrame(
                {"Portfolio": ledger.equity, "Equal weight": study.benchmark.ledger.equity}
            )
            if st.checkbox("Overlay portfolio before costs"):
                equity["Before costs"] = study.gross
            lines(equity / cfg.capital - 1, 320, True, fill=True)
        st.caption(
            "The equal-weight benchmark uses the same reserve, rebalance schedule and costs. Both accounts start in cash. Idle cash earns zero."
        )
        st.subheader("Drawdown")
        lines(
            pd.DataFrame(
                {"Portfolio": ledger.drawdown, "Equal weight": study.benchmark.ledger.drawdown}
            ),
            220,
            True,
            RED,
        )
        st.dataframe(
            pd.DataFrame(
                {
                    k: {name: display(name, v) for name, v in series.items()}
                    for k, series in summary.items()
                }
            )
        )
        st.caption(
            "N/A indicates insufficient observations or a zero denominator. HAC tests zero mean active return with five lags."
        )
    with alloc:
        allocation_view(study)
    with risk:
        risk_view(ledger, study.evaluation, book.weights.iloc[-1])
    with execution:
        a, b, c = st.columns(3)
        a.metric("Filled orders", len(book.trades))
        b.metric("Direct costs", f"{ledger.cost.sum():,.2f}")
        c.metric("Gross minus net wealth", f"{study.gross.iloc[-1] - ledger.equity.iloc[-1]:,.2f}")
        st.caption(
            "A missing open cancels the basket. Unavailable allocations skip a review. No overnight borrowing, short positions or exit charges."
        )
        st.download_button(
            "Download experiment ZIP",
            bundle(study, data, source, basis),
            "quantis-portfolio.zip",
            "application/octet-stream",
        )
        if st.button("Save portfolio experiment"):
            eid = database().save_portfolio(data, source, basis, cfg)
            st.success(f"Saved {eid}. Open Research reports to replay this portfolio.")
        st.subheader("Rebalance history")
        st.dataframe(study.reviews)
        for label, frame in [
            ("Decision weights", study.targets),
            ("Orders", book.orders),
            ("Daily ledger", ledger),
            ("Units held", book.positions),
            ("Closing weights", book.weights),
        ]:
            with st.expander(label):
                st.dataframe(frame)
                st.download_button("Export " + label, frame.to_csv(), label + ".csv")
