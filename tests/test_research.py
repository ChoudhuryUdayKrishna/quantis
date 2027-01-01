import numpy as np
import pandas as pd
import pytest

from quantis.backtesting.engine import run
from quantis.portfolio.allocation import METHODS, allocate, contributions, frontier
from quantis.regimes.labels import classify, transitions
from quantis.statistics.robustness import bootstrap, study
from quantis.strategies.signals import Settings


@pytest.mark.parametrize("method", METHODS)
def test_alloc(method):
    train = pd.DataFrame({"a": [0.02, 0, 0.02, 0], "b": [0.03, 0.03, -0.01, -0.01]})
    w = allocate(train, method, 0.85, 0.1, target=0.5)
    assert w.sum() == pytest.approx(0.9)
    assert 0 <= w.min() <= w.max() <= 0.85
    assert contributions(train, w).sum() == pytest.approx(1.0)
    if method == "Minimum variance":
        assert w.iloc[0] == pytest.approx(0.72, abs=1e-5)
    if method == "Risk parity":
        assert w.iloc[0] == pytest.approx(0.6, abs=1e-5)
    with pytest.raises(ValueError):
        allocate(train, method, 0.4)


def test_frontier():
    train = pd.DataFrame({"a": [0.02, 0, 0.02, 0], "b": [0.04, 0.04, -0.01, -0.01]})
    f = frontier(train, 0.8, 0)
    assert f["Expected return"].is_monotonic_increasing
    assert f.Volatility.is_monotonic_increasing


def test_capped_frontier_endpoints_and_infeasible_target():
    train = pd.DataFrame({"a": [0.02, 0, 0.02, 0], "b": [0.04, 0.04, -0.01, -0.01]})
    # The diagonal covariance puts the unconstrained minimum beyond the cap.
    for cap, cash in [(0.8, 0.0), (0.65, 0.15)]:
        low = np.array([cap, 1 - cash - cap])
        high = low[::-1]
        mu = train.mean().to_numpy() * 252
        levels = frontier(train, cap, cash)["Expected return"]
        np.testing.assert_allclose(levels, np.linspace(low @ mu, high @ mu, 18), atol=1e-8)
        with pytest.raises(ValueError, match="feasible"):
            allocate(train, "Minimum variance", cap, cash, required=high @ mu + 0.01)


def test_bootstrap_and_timing():
    assert np.allclose(bootstrap(pd.Series([0.01] * 20)), 1.01**20 - 1)
    p = np.exp(np.cumsum(np.random.default_rng(85).normal(0.001, 0.015, 400)))
    b = pd.DataFrame({"open": p, "close": p}, index=pd.bdate_range("2020-01-01", periods=len(p)))
    c = Settings()
    first = study(b, c, run(b, c))
    labels = classify(b.close)
    b.iloc[265:] *= 2
    assert first["folds"][0] == study(b, c, run(b, c))["folds"][0]
    assert 0 <= first["score"] <= 100
    pd.testing.assert_series_equal(labels[:265], classify(b.close)[:265])
    assert np.allclose(transitions(labels).sum(axis=1), 1.0)


def test_active_hac():
    from quantis.statistics.inference import active_test

    r = pd.Series([0.0, 2.0] * 20)
    # 40 centered squares, 39 adjacent products of -1, Bartlett weight 1/2.
    assert active_test(r, 1)["HAC z"] == pytest.approx(40.0)
    assert active_test(r, 0)["HAC z"] == pytest.approx(np.sqrt(40))
    assert np.isnan(active_test(r * 0)["HAC p-value"])


def test_hac_against_statsmodels():
    from statsmodels.regression.linear_model import OLS

    from quantis.statistics.inference import active_test

    r = pd.Series(np.random.default_rng(37).normal(0.001, 0.01, 252))
    oracle = OLS(r, np.ones(len(r))).fit(
        cov_type="HAC", cov_kwds={"maxlags": 5, "use_correction": False}, use_t=False
    )
    assert active_test(r)["HAC z"] == pytest.approx(oracle.tvalues.iloc[0])
    assert active_test(r)["HAC p-value"] == pytest.approx(oracle.pvalues.iloc[0])
