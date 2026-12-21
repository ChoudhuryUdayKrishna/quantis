from datetime import date
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from archive import database, reports_view
from charts import RED, lines, plot
from labs import regime_view, risk_view, robustness_view
from portfolio_lab import portfolio_inputs, portfolio_view
from sqlalchemy.exc import SQLAlchemyError

from quantis.backtesting.engine import compare
from quantis.data.market import diagnostics, fred, parse_macro, validate, yahoo
from quantis.database.store import now
from quantis.statistics.performance import ROOT, display, metrics, monthly
from quantis.statistics.robustness import study
from quantis.strategies.signals import HYPOTHESES, Settings

ROOT_DIR = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="QUANTIS · Research", layout="wide", page_icon="◈")
st.session_state.public_demo = bool(globals().get("PUBLIC_DEMO", False))
st.html("""<style>
[data-testid=stMainBlockContainer]{padding:3.3rem 3.5vw 3rem;max-width:1560px}
[data-testid=stSidebar]{background:#0c1728;border-right:1px solid #203049}
[data-testid=stSidebarUserContent]{padding-top:2rem}
[data-testid=stVerticalBlockBorderWrapper], [data-testid=stMetric]{border-color:#23324a!important}
[data-testid=stMetric]{background:#101d30;border:1px solid;border-radius:12px;padding:14px 18px}
[data-testid=stMetricValue]{font-size:1.85rem;font-weight:600;letter-spacing:-.04em}
[data-testid=stMetricLabel]{color:#a1b2cc}
h1{font-size:2rem!important;letter-spacing:-.035em}
h3{font-size:1.1rem!important}
.brand{font-size:23px;font-weight:750;letter-spacing:.15em;margin-bottom:22px}
.brand span{color:#74adff;font-size:30px}
.eyebrow{color:#85b6ff;font:600 11px monospace;letter-spacing:.13em;text-transform:uppercase}
[data-testid=stHeader]{background:transparent}
</style>""")


@st.cache_data
def sample():
    return validate(pd.read_csv(ROOT_DIR / "data/sample/synthetic.csv"))


def inputs():
    st.html(
        '<div class="brand"><span>◈</span> QUANTIS</div><div class="eyebrow">Research workspace</div>'
    )
    page = st.radio(
        "Section",
        [
            "Research overview",
            "Strategy performance",
            "Portfolio laboratory",
            "Risk intelligence",
            "Regime detection",
            "Robustness laboratory",
            "Research reports",
            "Market data",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    snapshot = None
    if st.session_state.public_demo:
        st.caption("Public demo · Synthetic data only. Saved experiments last for this session.")
        source = "Synthetic sample"
    else:
        source = st.selectbox(
            "Market source", ["Synthetic sample", "CSV", "Yahoo Finance", "Saved snapshot"]
        )
    if source == "Synthetic sample":
        data = sample()
        basis = "Synthetic"
    elif source == "Saved snapshot":
        cached = {x["id"]: x for x in database().catalog()}
        if not cached:
            st.info("Download history or save an experiment first.")
            st.stop()
        snapshot = st.selectbox(
            "Snapshot",
            list(cached),
            format_func=lambda k: (
                cached[k]["provider"] + " / " + cached[k]["retrieved"] + " / " + k[:6]
            ),
        )
        source = cached[snapshot]["provider"]
        basis = cached[snapshot]["basis"]
        data = database().read(snapshot)
    else:
        basis = st.selectbox("OHLC price basis", ["Adjusted", "Unadjusted"])
        if source == "CSV":
            file = st.file_uploader("Daily OHLCV with date and symbol", type="csv")
            if file is None:
                st.info("Columns required: date, symbol, open, high, low, close, volume.")
                st.stop()
            data = validate(pd.read_csv(file))
        else:
            symbols = st.text_input("Ticker list", "SPY, TLT, GLD")
            a = st.date_input("Download from", date(2020, 1, 1))
            b = st.date_input("Through", date.today())
            key = (symbols, a, b, basis)
            if st.button("Download history"):
                download = yahoo(symbols, a, b, basis == "Adjusted")
                st.session_state.feed = (
                    key,
                    download,
                    database().snapshot(download, source, basis, now()),
                )
            if st.session_state.get("feed", (None,))[0] != key:
                st.info("Download to start, or choose CSV or the synthetic sample.")
                st.stop()
            data, snapshot = st.session_state.feed[1:]
    if basis == "Unadjusted":
        st.warning(
            "Price return only. No split or dividend accounting. Use adjusted bars across actions."
        )
    if page == "Portfolio laboratory":
        universe, config = portfolio_inputs(data)
        return page, source, basis, universe, None, None, config, snapshot
    asset = st.selectbox("Instrument", data.symbol.unique())
    series = data[data.symbol == asset].set_index("date")
    low, high = series.index.min().date(), series.index.max().date()
    dates = st.date_input("Research window", (low, high), min_value=low, max_value=high)
    if len(dates) != 2:
        st.stop()
    bars = series.loc[str(dates[0]) : str(dates[1])]
    if bars.empty:
        raise ValueError("No observations in this date range.")
    strategy = st.selectbox("Strategy", list(HYPOTHESES))
    args = dict(strategy=strategy)
    with st.expander("Signal settings", expanded=False):
        st.caption(HYPOTHESES[strategy])
        if strategy == "Trend":
            args["fast"] = st.number_input("Fast window", 2, 500, 20)
        if strategy != "Buy and hold":
            args["window"] = st.number_input("Lookback / slow window", 3, 1000, 80)
        if strategy == "Momentum":
            args["holding"] = st.number_input("Holding sessions", 1, 500, 20)
        if strategy == "Reversion":
            args["entry"] = st.number_input("Entry |z|", 0.1, 10.0, 1.5)
            args["exit"] = st.number_input("Exit |z|", 0.0, 10.0, 0.25)
        if strategy == "Volatility target":
            args["target"] = st.slider("Annual target (%)", 1, 100, 15) / 100
        if strategy not in ["Reversion", "Buy and hold"]:
            args["interval"] = st.number_input("Review every N sessions", 1, 252, 1)
    with st.expander("Capital & execution"):
        args["capital"] = st.number_input("Initial capital", 1.0, 1e12, 100000.0)
        args["cap"] = st.slider("Target limit (%)", 1, 100, 100) / 100
        args["rf"] = st.number_input("Annual risk-free (%)", -10.0, 50.0, 3.0) / 100
        for k, label, default in [
            ("fee", "Fees", 2.0),
            ("spread", "Full spread", 4.0),
            ("slip", "Slippage", 1.0),
        ]:
            args[k] = st.number_input(label + " (bp)", 0.0, 100.0, default)
    return page, source, basis, data, asset, bars, Settings(**args), snapshot


def main():
    with st.sidebar:
        page, source, basis, data, asset, bars, cfg, snapshot = inputs()
    if page == "Portfolio laboratory":
        portfolio_view(data, cfg, source, basis)
        return
    if page == "Market data":
        st.title("Market data")
        st.caption(
            f"{source} / {basis} prices. Absent weekdays include holidays. Check gaps and price jumps before running research."
        )
        st.dataframe(diagnostics(data), hide_index=True)
        lines(bars[["close"]])
        st.dataframe(bars)
        st.download_button("Export universe", data.to_csv(index=False), "market.csv")
        if st.session_state.public_demo:
            return
        if not snapshot and st.button("Cache prices locally"):
            st.success("Saved snapshot " + database().snapshot(data, source, basis)[:12])
        st.subheader("Macroeconomic context · FRED")
        code = st.selectbox("Series", ["DGS10", "FEDFUNDS", "CPIAUCSL"])
        st.caption(
            "US 10-year yield (%) / effective federal funds rate (%) / CPI index. Current vintage, excluded from signals. No missing values are filled."
        )
        upload = st.file_uploader(
            "Or import a FRED export (date and " + code + ")", type="csv", key="macro_" + code
        )
        if upload is not None:
            st.session_state.macro = (code, parse_macro(upload.getvalue(), code))
        elif st.button("Fetch FRED series"):
            st.session_state.macro = (code, fred(code))
        if st.session_state.get("macro", (None,))[0] == code:
            macro = st.session_state.macro[1].loc[bars.index.min() : bars.index.max()]
            if macro.empty:
                st.info("No observations in this window.")
            else:
                lines(macro)
                st.download_button("Export series", macro.to_csv(), code + ".csv")
        return
    if bars.open.isna().any() or (bars.close.pct_change(fill_method=None).abs() > 0.25).any():
        st.warning("Missing opens or daily moves above 25% detected. Inspect Market data.")
    res, bench = compare(bars, cfg)
    m = metrics(res, bench, cfg)
    ref = metrics(bench, bench, cfg)
    ledger = res.ledger
    equity = pd.DataFrame({"Strategy": ledger.equity, "Buy and hold": bench.ledger.equity})
    st.html(
        f'<div class="eyebrow">QUANTIS &nbsp; / &nbsp; {source} &nbsp; / &nbsp; {basis} prices</div>'
    )
    st.title(page)
    st.caption(
        f"{asset}   ·   {cfg.strategy}   /   {bars.index[0]:%d %b %Y} – {bars.index[-1]:%d %b %Y}   /   {len(bars):,} sessions   /   Next open"
    )
    closes = data.pivot(index="date", columns="symbol", values="close").loc[
        bars.index[0] : bars.index[-1]
    ]
    returns = closes.pct_change(fill_method=None).dropna()
    if page == "Research reports":
        reports_view(data, source, basis, asset, bars, cfg, snapshot)
    elif page == "Regime detection":
        regime_view(bars.close, ledger["return"], returns)
    elif page == "Robustness laboratory":
        robustness_view(study(bars, cfg, res))
    elif page == "Risk intelligence":
        risk_view(ledger, returns)
    elif page == "Research overview":
        for col, name in zip(
            st.columns(4), ["Total return", "Sharpe", "Max drawdown", "Volatility"], strict=True
        ):
            col.metric(name, display(name, m[name]))
        with st.container(border=True):
            st.subheader("Cumulative return")
            lines(equity / cfg.capital - 1, 350, True, fill=True)
        a, b = st.columns([1.7, 1])
        with a.container(border=True):
            st.subheader("Underwater curve")
            lines(ledger[["drawdown"]], 205, True, RED, True)
        with b.container(border=True):
            st.subheader("Execution summary")
            for name, value in [
                ("Closing equity", f"{ledger.equity.iloc[-1]:,.2f}"),
                ("Filled orders", m["Trades"]),
                ("Total costs", display("Costs", m["Costs"])),
                ("Rejected orders", len(res.orders) - len(res.trades)),
            ]:
                left, right = st.columns([2, 1])
                left.caption(name)
                right.write(str(value))
    elif page == "Strategy performance":
        st.subheader("Equity in quote currency")
        lines(equity)
        st.subheader("Drawdown")
        lines(equity / equity.cummax() - 1, 245, True, RED)
        excess = ledger["return"].iloc[1:] - ((1 + cfg.rf) ** (1 / 252) - 1)
        st.subheader("Rolling Sharpe · 63 sessions")
        roll = excess.rolling(63)
        lines((ROOT * roll.mean() / roll.std().where(roll.std() > 1e-14)).to_frame("Sharpe"), 230)
        st.subheader("Monthly returns")
        r = monthly(ledger["return"])
        grid = (
            r.groupby([r.index.year, r.index.month]).first().unstack().reindex(columns=range(1, 13))
        )
        plot(
            go.Figure(
                go.Heatmap(
                    z=grid.values,
                    x="Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(),
                    y=grid.index.astype(str),
                    texttemplate="%{z:.1%}",
                    colorscale=[RED, "#16243b", "#39cfad"],
                    zmid=0,
                    showscale=False,
                )
            ),
            max(220, len(grid) * 38),
        )
        st.dataframe(
            pd.DataFrame(
                {
                    label: {k: display(k, v) for k, v in d.items()}
                    for label, d in [("Strategy", m), ("Buy and hold", ref)]
                }
            )
        )
        st.caption(
            "HAC tests zero mean daily active return with five lags. N/A indicates insufficient history, no closed trades, or a zero denominator."
        )
        for label, table in [
            ("Order history", res.orders),
            ("Closed episodes", res.episodes),
            ("Daily ledger", ledger),
        ]:
            with st.expander(label):
                st.dataframe(table)
                st.download_button("Download " + label, table.to_csv(), label + ".csv")
    st.caption("Research only   ·   Fractional units   ·   No leverage   ·   Idle cash earns zero")


try:
    main()
except (ValueError, KeyError, TypeError) as exc:
    st.error(str(exc))
except SQLAlchemyError:
    st.error("Database operation failed. Check DATABASE_URL, server status and file permissions.")
