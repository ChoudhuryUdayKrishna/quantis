from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quantis.api import app
from quantis.backtesting.portfolio import PortfolioSettings, rebalance, run_portfolio
from quantis.portfolio.allocation import METHODS, allocate
from quantis.reporting.portfolio import bundle


def market() -> pd.DataFrame:
    # The first opening gap is deliberately large. Only the move after entry belongs to P&L.
    dates = pd.bdate_range("2024-03-01", periods=7)
    parts = []
    for symbol, prices, marks in [
        ("A", [4, 6, 5, 10, 20, 20, 20], [4, 6, 5, 20, 20, 20, 20]),
        ("B", [18, 20, 22, 10, 10, 10, 10], [18, 20, 22, 10, 10, 10, 10]),
    ]:
        parts.append(
            pd.DataFrame(
                dict(
                    date=dates,
                    symbol=symbol,
                    open=prices,
                    close=marks,
                    high=np.maximum(prices, marks),
                    low=np.minimum(prices, marks),
                    volume=100,
                )
            )
        )
    return pd.concat(parts, ignore_index=True)


def equal(**overrides) -> PortfolioSettings:
    return PortfolioSettings(
        **(
            {
                "capital": 1010,
                "training": 2,
                "method": "Equal weight",
                "interval": 1,
                "fee": 50,
                "spread": 80,
                "slip": 10,
            }
            | overrides
        )
    )


def test_entry_drift_sales_and_costs():
    s = run_portfolio(market(), equal())
    b = s.portfolio
    # Buy 50 of each at 10 + 1% costs. A doubles intraday.
    # Next morning the portfolio trades 500 gross to reach 747.5 on each side.
    np.testing.assert_allclose(b.positions.iloc[1], [50, 50])
    np.testing.assert_allclose(b.weights.iloc[1], [2 / 3, 1 / 3])
    np.testing.assert_allclose(b.positions.iloc[2], [37.375, 74.75])
    assert b.ledger.equity.tolist() == pytest.approx([1010, 1500, 1495, 1495, 1495])
    assert b.ledger.cost.tolist() == pytest.approx([0, 10, 5, 0, 0])
    assert b.trades.quantity.tolist() == pytest.approx([50, 50, -12.625, 24.75])
    assert b.ledger.iloc[1]["return"] == pytest.approx(1500 / 1010 - 1)
    assert s.summary().loc["Total return", "Portfolio"] == pytest.approx(1495 / 1010 - 1)
    assert s.summary().loc["Expected shortfall", "Portfolio"] == pytest.approx(5 / 1500)
    assert s.gross.iloc[-1] == pytest.approx(1515)
    pd.testing.assert_frame_equal(b.ledger, s.benchmark.ledger)
    assert (b.trades.session > b.trades.decision).all()
    assert b.trades.session.min() == market().date.iloc[3]


def test_no_unscheduled_rebalance():
    s = run_portfolio(market(), equal(interval=3))
    assert len(s.reviews) == 2
    assert s.portfolio.ledger.cost.tolist() == pytest.approx([0, 10, 0, 0, 5])
    assert s.portfolio.positions.iloc[3].tolist() == [50, 50]


def test_missing_open_rejects_entire_basket():
    bars = market()
    bars["open"] = bars.open.astype(float)
    bars.loc[4, "open"] = np.nan
    s = run_portfolio(bars, equal(interval=1))
    assert "missing open for A" in s.reviews.status.iloc[1]
    assert s.portfolio.orders.status.str.startswith("Rejected").sum() == 2
    assert s.portfolio.ledger.cost.tolist() == pytest.approx([0, 10, 0, 5, 0])
    np.testing.assert_allclose(s.portfolio.positions.iloc[2], [50, 50])
    with pytest.raises(ValueError, match="Missing asset bars"):
        run_portfolio(bars.drop(index=4), equal())


def test_post_cost_reserve_and_liquidation():
    prices = np.array([50.0, 30.0])
    cash, units, delta = rebalance(0, np.array([10.0, 0.0]), prices, np.array([0.0, 0.6]), 0.01)
    # Sell 500, then spend 60% of remaining NAV plus 1% commission.
    nav = 495 / 1.006
    assert delta.tolist() == pytest.approx([-500, 0.6 * nav])
    assert cash == pytest.approx(0.4 * nav)
    assert units.tolist() == pytest.approx([0, 0.6 * nav / 30])
    cash, units, _ = rebalance(cash, units, prices, np.zeros(2), 0.01)
    assert cash == pytest.approx(0.994 * nav)
    assert not units.any()
    for w in [[1.0, 0.1], [-0.1, 0.5], [np.nan, 0]]:
        with pytest.raises(ValueError):
            rebalance(100, units, prices, np.array(w), 0.01)


@pytest.fixture
def sample():
    return pd.read_csv("data/sample/synthetic.csv").groupby("symbol").head(145).copy()


@pytest.mark.parametrize("mode", ["Rolling", "Expanding", "Frozen"])
def test_training_boundaries_and_future_invariance(mode, sample):
    cfg = PortfolioSettings(mode=mode, interval=10, training=60)
    s = run_portfolio(sample, cfg)
    assert (s.reviews.train_end <= s.reviews.index).all()
    assert (s.reviews.index < s.reviews.session).all()
    assert len(s.evaluation) == 84
    assert s.reviews.observations.iloc[1] == (70 if mode == "Expanding" else 60)
    start, end = {"Rolling": (10, 70), "Expanding": (0, 70), "Frozen": (0, 60)}[mode]
    expected = allocate(s.returns.iloc[start:end], cfg.method)
    np.testing.assert_allclose(s.targets.iloc[1], expected)
    # Change all later prices, including the next open after a review.
    cutoff = s.reviews.index[3]
    sample.loc[sample.date > str(cutoff.date()), ["open", "high", "low", "close"]] *= 1.4
    alt = run_portfolio(sample, cfg)
    pd.testing.assert_frame_equal(s.targets.loc[:cutoff], alt.targets.loc[:cutoff])
    pd.testing.assert_frame_equal(
        s.portfolio.ledger.loc[:cutoff], alt.portfolio.ledger.loc[:cutoff]
    )
    if mode == "Frozen":
        pd.testing.assert_frame_equal(s.targets, alt.targets)


@pytest.mark.parametrize("method", METHODS)
def test_account_reconciliation_and_limit(sample, method):
    cfg = PortfolioSettings(
        training=90, interval=12, method=method, reserve=0.12, cap=0.5, target=0.03, rf=-0.5
    )
    s = run_portfolio(sample.sample(frac=1, random_state=80), cfg)
    b = s.portfolio
    assert s.targets.min().min() >= 0 and s.targets.max().max() <= cfg.cap + 1e-9
    assert (s.targets.sum(axis=1) <= 0.88 + 1e-10).all()
    assert (b.positions >= 0).all().all() and (b.ledger.cash >= 0).all()
    np.testing.assert_allclose(b.weights.sum(axis=1) + b.ledger.cash_weight, 1.0)
    np.testing.assert_allclose(b.trades.cost, b.trades.notional * cfg.rate)
    flows = (
        b.trades.assign(flow=lambda t: t.quantity * t.open + t.cost).groupby("session").flow.sum()
    )
    cash = cfg.capital - flows.reindex(b.ledger.index, fill_value=0.0).cumsum()
    np.testing.assert_allclose(cash, b.ledger.cash, atol=1e-7)
    actual = (
        b.trades.pivot(index="session", columns="symbol", values="quantity")
        .reindex(index=b.positions.index, columns=b.positions.columns)
        .fillna(0)
        .cumsum()
    )
    np.testing.assert_allclose(actual, b.positions, atol=1e-9)
    assert s.exposures()["Variance share"].sum() == pytest.approx(1)
    assert s.gross.iloc[-1] > b.ledger.equity.iloc[-1]


def test_invalid_or_too_short():
    for config in [equal(training=6), equal(cap=0.4), equal(method="Minimum variance")]:
        if config.method == "Minimum variance":
            with pytest.raises(ValueError, match="No feasible"):
                run_portfolio(market(), config.model_copy(update={"mode": "Frozen"}))
        else:
            with pytest.raises(ValueError):
                run_portfolio(market(), config)
    with pytest.raises(ValueError):
        run_portfolio(market().iloc[:7], equal())


def test_api_and_replay():
    data = market()
    data["date"] = data.date.dt.strftime("%Y-%m-%d")
    request = {"bars": data.to_dict("records"), "settings": equal().model_dump()}
    request["bars"][4]["open"] = None
    client = TestClient(app)
    response = client.post("/portfolio/backtest", json=request)
    assert response.status_code == 200
    result = response.json()
    assert result["metrics"]["Costs"] == pytest.approx(15)
    assert result["portfolio"]["orders"][2]["open"] is None
    assert result["metrics"]["Information ratio"] is None
    assert result["reviews"][0]["train_end"] < result["reviews"][0]["session"]
    assert (
        client.post("/portfolio/backtest", json=request | {"bars": request["bars"][1:]}).status_code
        == 422
    )
    study = run_portfolio(data, equal())
    with ZipFile(BytesIO(bundle(study, data, "test", "Synthetic"))) as z:
        cfg = PortfolioSettings.model_validate_json(z.read("settings.json"))
        replay = run_portfolio(pd.read_csv(z.open("bars.csv")), cfg)
        pd.testing.assert_frame_equal(study.portfolio.ledger, replay.portfolio.ledger)
        assert "benchmark/orders.csv" in z.namelist()


def test_store_portfolio_replay(tmp_path, sample):
    from quantis.database.store import Store
    from quantis.reporting.portfolio import replay

    db = Store(f"sqlite:///{tmp_path}/portfolio.db")
    cfg = PortfolioSettings(training=65, interval=12)
    eid = db.save_portfolio(sample, "Synthetic sample", "Synthetic", cfg)
    assert db.portfolio_catalog()[0]["id"] == eid
    verified = replay(db.portfolio_archive(eid))
    assert verified.settings == cfg
    assert verified.portfolio.ledger.equity.iloc[-1] == pytest.approx(
        run_portfolio(sample, cfg).portfolio.ledger.equity.iloc[-1]
    )
