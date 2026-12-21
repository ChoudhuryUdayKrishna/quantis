import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from charts import RED, lines, plot

from quantis.risk.scenarios import risk, simulate, stress
from quantis.statistics.performance import display


def risk_view(
    ledger: pd.DataFrame, returns: pd.DataFrame, closing: pd.Series | None = None
) -> None:
    basket = "equal-weight universe" if closing is None else "final portfolio holdings"
    subject = "strategy" if closing is None else "portfolio"
    r = ledger["return"].iloc[1:]
    st.subheader(f"Daily {subject} losses · 95% confidence")
    for col, (name, value) in zip(st.columns(3), risk(r).items(), strict=True):
        col.metric(name, display(name, value))
    st.caption(
        "Losses are positive. Historical estimates use the empirical sample. Normal VaR assumes Gaussian simple returns."
    )
    st.subheader("Annualized volatility · 21 sessions")
    lines((r.rolling(21).std() * np.sqrt(252)).to_frame("Volatility"), 220, True)
    with st.expander(f"Stress tests · {basket}", expanded=True):
        if len(returns) < 2:
            st.warning("Need two common returns for the multi-asset scenarios.")
        else:
            st.caption(
                f"Static {basket}. The duration proxy applies to all invested assets. Cash is unshocked. These are hypothetical shocks."
            )
            a, b, c = st.columns(3)
            decline = a.slider("Uniform drop (%)", 1, 50, 10)
            duration = b.number_input("Assumed modified duration", 0.0, 30.0, 4.0)
            shift = c.number_input("Rate shift (bp)", -500, 500, 100)
            scale = a.slider("Volatility multiplier", 1.0, 3.0, 1.5)
            mix = b.slider("Blend toward +1 correlation", 0.0, 1.0, 0.5)
            shocks = st.data_editor(
                pd.DataFrame(
                    {"Shock (%)": np.linspace(-15, -5, len(returns.columns))}, index=returns.columns
                ),
                column_config={
                    "Shock (%)": st.column_config.NumberColumn(
                        min_value=-100.0, max_value=100.0, required=True
                    )
                },
                disabled=["_index"],
            )
            weights = (
                np.ones(len(shocks)) / len(shocks)
                if closing is None
                else closing.loc[shocks.index].to_numpy()
            )
            table = stress(
                returns,
                weights,
                shocks.iloc[:, 0].to_numpy() / 100,
                duration,
                shift,
                scale,
                mix,
                decline / 100,
            )
            st.dataframe(table.style.format({"Loss fraction": "{:.2%}"}), hide_index=True)
            st.caption(
                f"Concentration including cash {weights @ weights + (1 - weights.sum()) ** 2:.3f} · Return correlation"
            )
            st.dataframe(returns.corr().round(3))
    st.subheader(f"Monte Carlo · {subject} wealth")
    st.caption(
        "3,000 independent Gaussian log-return paths from final equity, seed 73. Observed mean log growth is fixed. Model scenarios cannot predict future returns."
    )
    a, b = st.columns(2)
    days = a.slider("Horizon (sessions)", 21, 504, 252)
    scale = b.slider("Log volatility multiplier", 0.5, 2.5, 1.25)
    if len(r) < 2:
        st.info("Need at least two returns.")
        return
    base = simulate(r, ledger.equity.iloc[-1], days)
    alt = simulate(r, ledger.equity.iloc[-1], days, scale=scale)
    a, b = st.columns(2)
    for col, key in zip([a, b], ["Terminal", "Loss"], strict=True):
        with col:
            st.caption(key + " distribution · shocked volatility")
            plot(
                go.Figure(
                    go.Histogram(
                        x=alt[key], nbinsx=55, marker_color=RED if key == "Loss" else "#72acff"
                    )
                ),
                225,
            )
    st.dataframe(
        pd.concat(
            {"Base": base.quantile([0.05, 0.5, 0.95]), "Shocked": alt.quantile([0.05, 0.5, 0.95])}
        ).style.format({"Loss": "{:.2%}", "Max drawdown": "{:.2%}", "Terminal": "{:,.2f}"})
    )


def regime_view(close: pd.Series, r: pd.Series, returns: pd.DataFrame) -> None:
    from quantis.regimes.labels import classify, transitions

    states = classify(close)
    st.caption(
        "Close-time states use 21-session volatility, drawdown and 63-session momentum. Performance uses the previous session’s state."
    )
    if states.dropna().empty:
        st.info("Need at least 64 sessions.")
        return
    fig = go.Figure()
    for label, index in states.groupby(states).groups.items():
        fig.add_scatter(x=index, y=close.loc[index], mode="markers", name=label, marker_size=5)
    plot(fig)
    paired = pd.concat([states.shift(), r.rename("Strategy")], axis=1).dropna()
    st.subheader("Next-session strategy returns")
    st.dataframe(paired.groupby("State").Strategy.agg(["count", "mean", "std", "min", "max"]))
    plot(
        go.Figure([go.Box(y=g.Strategy, name=label) for label, g in paired.groupby("State")]),
        245,
        True,
    )
    st.subheader("Observed transitions")
    st.dataframe(transitions(states).style.format("{:.1%}"))
    if returns.shape[1] > 1:
        corr = returns.rolling(42).corr()
        pairs = pd.concat(
            [corr.xs(name, level=1).iloc[:, :i] for i, name in enumerate(returns.columns) if i],
            axis=1,
        )
        st.subheader("Mean pairwise correlation · 42 common observations")
        lines(pairs.mean(axis=1, skipna=False).to_frame("Mean correlation"), 225)


def robustness_view(s: dict) -> None:
    if "unavailable" in s:
        st.info(s["unavailable"])
        return
    a, b, c = st.columns(3)
    a.metric("Survival score", f"{s['score']:.1f} / 100" if s["score"] is not None else "N/A")
    b.metric("Walk-forward return", f"{s['oos']:.2%}")
    c.metric("Bootstrap · 95% range", " – ".join(f"{v:.1%}" for v in s["interval"]))
    st.caption(
        "Experimental score. Equal weights for five components. N/A without trades or parameter variation. Bootstrap of full-period total return uses 1,000 circular block draws of 10 sessions."
    )
    st.dataframe(pd.DataFrame([s["components"]]).round(1), hide_index=True)
    st.subheader("Expanding training window · net return selection")
    st.caption(
        "Each fold starts in cash and enters at the first evaluation open using the prior close. No final liquidation. Selected parameter is "
        + s["parameter"]
        + "."
    )
    st.dataframe(pd.DataFrame(s["folds"]).style.format({"net": "{:.2%}"}), hide_index=True)
    for col, key, title in zip(
        st.columns(2),
        ["grid", "costs"],
        ["Sensitivity · " + s["parameter"], "Costs · extra bp per side"],
        strict=True,
    ):
        with col:
            st.subheader(title)
            items = sorted(s[key].items())
            plot(
                go.Figure(go.Bar(x=[str(x) for x, _ in items], y=[y for _, y in items])), 220, True
            )
    st.subheader("Calendar year returns · includes partial years")
    st.dataframe(pd.DataFrame([s["years"]]).style.format("{:.2%}"), hide_index=True)
