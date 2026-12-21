"""Rebuild a fictional correlated universe. Business weekdays are synthetic sessions."""

from pathlib import Path

import numpy as np
import pandas as pd


def generate() -> pd.DataFrame:
    rng = np.random.default_rng(73)
    dates = pd.bdate_range("2021-01-01", "2025-12-31")
    n = len(dates)
    state = np.arange(n) // 95 % 4
    shared = rng.normal(size=n) * np.choose(state, [0.008, 0.014, 0.006, 0.011]) + np.choose(
        state, [0.0014, -0.0011, 0.0009, 0.0003]
    )
    frames = []
    for symbol, beta in zip(
        ["ALPHA", "BRAVO", "DELTA", "OMEGA"], [1, 0.65, 0.3, -0.12], strict=True
    ):
        close = 100 * np.exp(np.cumsum(beta * shared + rng.normal(0.0002, 0.005, n)))
        opening = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.003, n))
        frames.append(
            pd.DataFrame(
                dict(
                    date=dates,
                    symbol=symbol,
                    open=opening,
                    high=np.maximum(opening, close) * (1 + rng.uniform(0, 0.01, n)),
                    low=np.minimum(opening, close) * (1 - rng.uniform(0, 0.01, n)),
                    close=close,
                    volume=rng.integers(50000, 900000, n),
                )
            )
        )
    return pd.concat(frames)


if __name__ == "__main__":
    generate().to_csv(
        Path(__file__).parents[1] / "data/sample/synthetic.csv", index=False, float_format="%.6f"
    )
