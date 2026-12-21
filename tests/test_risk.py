import numpy as np
import pandas as pd
import pytest

from quantis.risk.scenarios import risk, simulate, stress


def test_gaussian():
    r = pd.Series([-0.01, 0, 0.01])
    assert risk(r)["Normal VaR"] == pytest.approx(0.01644853627)
    base = simulate(r, 100, 2, 10, 0)
    assert base.Terminal.iloc[0] == pytest.approx(100 * (0.99 * 1.01) ** (2 / 3))
    assert base["Max drawdown"].iloc[0] == pytest.approx(base.Terminal.iloc[0] / 100 - 1)
    pd.testing.assert_frame_equal(simulate(r, 100), simulate(r, 100))


def test_stress():
    data = pd.DataFrame({"x": [0.1, -0.1], "y": [-0.1, 0.1]})
    s = stress(data, np.array([0.5, 0.5]), np.array([-0.3, -0.1]), 4, 100, 2, 1)
    assert s["Loss fraction"].to_list() == pytest.approx(
        [0.1, 0.2, 0.04, 0.2, 0.0, 0.0, 0.141421356 * 1.6448536]
    )
