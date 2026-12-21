"""Close-time decisions, expressed as portfolio fractions. NaN means no order."""

from typing import Literal, Self

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from quantis.backtesting.execution import Execution

HYPOTHESES = {
    "Trend": "Persistent price trends may reward holding the asset while its fast average exceeds its slow average.",
    "Momentum": "Positive trailing returns may persist over a fixed holding horizon.",
    "Reversion": "Unusually low prices relative to a trailing mean may recover toward it.",
    "Volatility target": "Reducing exposure during high realized volatility may stabilize portfolio risk.",
    "Buy and hold": "Continuous market exposure captures the asset return after initial entry.",
}


class Settings(Execution):
    strategy: Literal["Trend", "Momentum", "Reversion", "Volatility target", "Buy and hold"] = (
        "Trend"
    )
    fast: int = Field(20, ge=2, le=500)
    window: int = Field(80, ge=3, le=1000)
    interval: int = Field(1, ge=1, le=252)
    holding: int = Field(20, ge=1, le=500)
    entry: float = Field(1.5, gt=0, le=10)
    exit: float = Field(0.25, ge=0, le=10)
    target: float = Field(0.15, gt=0, le=2)

    @model_validator(mode="after")
    def valid(self) -> Self:
        if self.strategy == "Trend" and self.fast >= self.window:
            raise ValueError("Fast window must be shorter than slow.")
        if self.strategy == "Reversion" and self.entry <= self.exit:
            raise ValueError("Entry magnitude must exceed exit magnitude.")
        return self


def signals(close: pd.Series, cfg: Settings) -> pd.Series:
    """Only trailing statistics and current or earlier observations enter each output."""
    out = pd.Series(np.nan, index=close.index, dtype=float)
    w = cfg.window
    if cfg.strategy == "Buy and hold":
        out.iloc[0] = cfg.cap
        return out
    avg = close.rolling(w).mean()
    if cfg.strategy == "Trend":
        v = (close.rolling(cfg.fast).mean() > avg).astype(float).where(avg.notna())
    elif cfg.strategy == "Volatility target":
        vol = close.pct_change(fill_method=None).rolling(w).std() * np.sqrt(252)
        v = cfg.target / vol.where(vol > 0)
    elif cfg.strategy == "Momentum":
        returns = close.pct_change(w, fill_method=None).to_numpy()
        expiry = -1
        for i in range(w, len(close)):
            if i < expiry:
                continue
            if i % cfg.interval == 0 and returns[i] > 0:
                expiry = i + cfg.holding
                out.iloc[i] = cfg.cap
            elif i == expiry or i % cfg.interval == 0:
                out.iloc[i] = 0.0
        return out
    else:
        std = close.rolling(w).std()
        z = (close - avg) / std.where(std > 0)
        out.loc[z <= -cfg.entry] = cfg.cap
        out.loc[z >= -cfg.exit] = 0.0
        return out
    out.iloc[:: cfg.interval] = v.iloc[:: cfg.interval].clip(0, cfg.cap)
    return out
