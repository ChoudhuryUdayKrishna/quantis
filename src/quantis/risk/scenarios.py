"""Conditional scenarios and independent Gaussian log-return paths."""

import numpy as np
import pandas as pd
from scipy.stats import norm

from quantis.statistics.performance import tail


def risk(r: pd.Series, confidence: float = 0.95) -> dict[str, float]:
    var, es = tail(r, confidence)
    return {
        "Historical VaR": var,
        "Normal VaR": norm.ppf(confidence) * r.std() - r.mean(),
        "Expected shortfall": es,
    }


def stress(
    returns: pd.DataFrame,
    weights: np.ndarray,
    shocks: np.ndarray,
    duration: float,
    basis_points: float,
    scale: float,
    mix: float,
    decline: float = 0.1,
) -> pd.DataFrame:
    """Shocks are fractions of asset values. Risk scenarios report zero-mean Gaussian tail loss."""
    w = np.asarray(weights)
    if (
        len(returns) < 2
        or not np.isfinite(returns).all().all()
        or not 0 <= mix <= 1
        or scale < 0
        or not np.isfinite([duration, basis_points, scale, mix, decline]).all()
        or len(w) != returns.shape[1]
        or w.shape != np.shape(shocks)
        or not np.isfinite(shocks).all()
        or not np.isfinite(w).all()
        or w.min() < 0
        or w.sum() > 1 + 1e-8
    ):
        raise ValueError("Invalid scenario or insufficient aligned data.")
    cov = returns.cov().to_numpy()
    sig = np.sqrt(np.diag(cov))
    stressed = (1 - mix) * cov + mix * np.outer(sig, sig)

    def loss(matrix: np.ndarray) -> float:
        return norm.ppf(0.95) * np.sqrt(max(0.0, w @ matrix @ w))

    return pd.DataFrame(
        [
            ("Uniform decline", decline * w.sum(), "Instant loss"),
            ("Double decline", 2 * decline * w.sum(), "Instant loss"),
            ("Rate shift", duration * basis_points / 10000 * w.sum(), "Instant loss"),
            ("Asset shocks", -w @ shocks, "Instant loss"),
            ("Baseline", loss(cov), "1d normal VaR"),
            ("Higher volatility", scale * loss(cov), "1d normal VaR"),
            ("Higher correlation", loss(stressed), "1d normal VaR"),
        ],
        columns=["Scenario", "Loss fraction", "Measure"],
    )


def simulate(
    r: pd.Series,
    initial: float,
    horizon: int = 252,
    paths: int = 3000,
    scale: float = 1.0,
    seed: int = 73,
) -> pd.DataFrame:
    if (
        len(r) < 2
        or not np.isfinite(r).all()
        or r.min() <= -1
        or not np.isfinite([initial, scale]).all()
        or initial <= 0
        or scale < 0
        or not 1 <= horizon <= 1260
        or not 1 <= paths <= 20000
    ):
        raise ValueError(
            "Invalid simulation inputs. Supply two or more finite returns greater than −100%."
        )
    log = np.log1p(r)
    rng = np.random.default_rng(seed)
    batches = []
    for offset in range(0, paths, 500):
        draws = rng.normal(log.mean(), scale * log.std(), (min(500, paths - offset), horizon))
        wealth = np.exp(draws.cumsum(axis=1))
        if not np.isfinite(wealth).all() or wealth.min() <= 0:
            raise ValueError("Extreme inputs caused numerical overflow in simulation.")
        peak = np.maximum(1, np.maximum.accumulate(wealth, axis=1))
        batches.append(
            pd.DataFrame(
                {
                    "Terminal": wealth[:, -1] * initial,
                    "Loss": 1 - wealth[:, -1],
                    "Max drawdown": (wealth / peak - 1).min(axis=1),
                }
            )
        )
    return pd.concat(batches, ignore_index=True)
