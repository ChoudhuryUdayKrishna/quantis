import numpy as np
import pandas as pd
import pytest

from quantis.backtesting.engine import compare, run
from quantis.data.market import diagnostics, validate
from quantis.statistics.performance import metrics, monthly, tail
from quantis.strategies.signals import HYPOTHESES, Settings, signals


def bars(prices):
    return pd.DataFrame(
        {"open": prices, "close": prices}, index=pd.bdate_range("2024-01-01", periods=len(prices))
    )


def test_accounting():
    b = bars([10.0, 20.0, 30.0, 24.0])
    cfg = Settings(strategy="Buy and hold", fee=50, spread=80, slip=10, capital=1010)
    weights = pd.Series([1.0, 0.0, np.nan, np.nan], index=b.index)
    res = run(b, cfg, targets=weights)
    assert res.ledger.units.tolist() == pytest.approx([0, 50, 0, 0])
    assert res.ledger.cash.tolist() == pytest.approx([1010, 0, 1485, 1485])
    assert res.trades.cost.tolist() == pytest.approx([10, 15])
    assert res.episodes.pnl.tolist() == pytest.approx([475])
    assert (res.trades.session > res.trades.decision).all()
    assert (res.ledger.cash >= 0).all()


@pytest.mark.parametrize("strategy", HYPOTHESES)
def test_prefix(strategy):
    b = bars(np.exp(np.random.default_rng(4).normal(size=180) * 0.1))
    cfg = Settings(strategy=strategy, window=15, fast=5, interval=3)
    before = run(b, cfg)
    b.iloc[120:] *= 10
    after = run(b, cfg)
    pd.testing.assert_frame_equal(before.ledger.iloc[:120], after.ledger.iloc[:120])
    pd.testing.assert_series_equal(
        signals(b.close, cfg).iloc[:120], signals(b.close.iloc[:120], cfg)
    )


def test_missing_and_invalid():
    b = bars([1.0, 2.0, 3.0, 4.0])
    b.iloc[1, 0] = np.nan
    r = run(b, Settings(), targets=pd.Series([1.0, -1.0, 2.0, 0.0], index=b.index))
    assert r.orders.status.tolist() == ["unavailable open", "invalid target", "invalid target"]
    assert r.ledger.cash.eq(100000).all()
    with pytest.raises(ValueError):
        compare(b, Settings())


def test_performance():
    b = bars([100.0, 100.0, 110.0, 88.0])
    cfg = Settings(strategy="Buy and hold", fee=0, spread=0, slip=0, rf=0)
    a, ref = compare(b, cfg)
    m = metrics(a, ref, cfg)
    assert m["Total return"] == pytest.approx(-0.12)
    assert m["Max drawdown"] == pytest.approx(-0.2)
    assert m["Volatility"] == pytest.approx(np.std([0, 0.1, -0.2], ddof=1) * np.sqrt(252))
    assert m["Sharpe"] == pytest.approx(-0.1 / 3 * 252 / m["Volatility"])
    assert np.isnan(m["Information ratio"]) and np.isnan(m["Win rate"])
    assert monthly(a.ledger["return"]).iloc[0] == pytest.approx(-0.12)
    assert tail(pd.Series([-0.1, -0.05, 0, 0.1]), 0.625) == pytest.approx((0.05, 0.125 / 1.5))


def test_data():
    b = (
        bars([10.0, 20.0, 30.0])
        .rename_axis("date")
        .reset_index()
        .assign(symbol="abc", volume=10, high=40, low=1)
    )
    assert diagnostics(validate(b)).moves_over_25pct.iloc[0] == 2
    for bad in [
        pd.concat([b, b]),
        b.assign(close=np.nan),
        b.assign(volume=-1),
        b.assign(low=12),
        b.assign(date="2024-02-31"),
    ]:
        with pytest.raises(ValueError):
            validate(bad)


def test_macro_upload():
    from quantis.data.market import parse_macro

    data = b"observation_date,DGS10\n2025-01-01,.\n2025-01-02,4.2\n"
    result = parse_macro(data, "DGS10")
    assert np.isnan(result.iloc[0, 0]) and result.iloc[1, 0] == 4.2
    with pytest.raises(ValueError):
        parse_macro(data, "CPIAUCSL")


def test_strategy_rules_and_target_limits():
    b = bars([10.0, 10.0, 10.0, 8.0, 10.0, 12.0, 11.0, 10.0])
    revert = signals(b.close, Settings(strategy="Reversion", window=3, entry=1))
    assert revert.iloc[3] == 1 and revert.iloc[4] == 0
    trend = signals(b.close, Settings(strategy="Trend", window=3, fast=2))
    assert trend.iloc[3] == 0 and trend.iloc[5] == 1
    momentum = signals(b.close, Settings(strategy="Momentum", window=3, holding=2))
    assert momentum.iloc[5] == 1 and np.isnan(momentum.iloc[6]) and momentum.iloc[7] == 0
    target = signals(b.close, Settings(strategy="Volatility target", window=3, cap=0.5, target=0.1))
    assert target.iloc[3] == pytest.approx(0.1 / (np.std([0, 0, -0.2], ddof=1) * np.sqrt(252)))
    assert target.max() <= 0.5


def test_cash_limit_and_costs_at_rebalance():
    b = bars([20.0, 22.0, 33.0, 25.0])
    cfg = Settings(cap=0.4, fee=20, spread=0, slip=0)
    res = run(b, cfg, targets=pd.Series(0.4, index=b.index))
    assert np.allclose((res.ledger.units * b.open / res.ledger.equity).iloc[1:], 0.4)
    assert res.ledger.cash.min() >= 0
    assert np.allclose(res.trades.cost, res.trades.notional * 0.002)
