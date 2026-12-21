"""Simple daily returns, signed drawdown and positive loss quantiles."""

import numpy as np
import pandas as pd

from quantis.backtesting.engine import Result
from quantis.backtesting.execution import Execution
from quantis.statistics.inference import active_test

ROOT = np.sqrt(252)
RATIOS = {
    "Sharpe",
    "HAC z",
    "HAC p-value",
    "Sortino",
    "Information ratio",
    "Calmar",
    "Profit factor",
    "Trades",
    "Holding sessions",
    "Costs",
}


def ratio(a: float, b: float) -> float:
    return float(a / b) if np.isfinite(b) and abs(b) > 1e-14 else np.nan


def tail(r: pd.Series, confidence: float = 0.95) -> tuple[float, float]:
    """Empirical loss quantile and exact upper-tail mass including fractional boundary."""
    if not 0 < confidence < 1 or not np.isfinite(r).all():
        raise ValueError("Invalid confidence or missing returns.")
    if len(r) < 2:
        return np.nan, np.nan
    losses = np.sort(-r.to_numpy())[::-1]
    mass = len(r) * (1 - confidence)
    weights = np.clip(mass - np.arange(len(r)), 0, 1)
    return float(np.quantile(losses, confidence, method="inverted_cdf")), float(
        weights @ losses / mass
    )


def monthly(r: pd.Series) -> pd.Series:
    if not np.isfinite(r).all():
        raise ValueError("Missing daily returns.")
    return (1 + r).resample("ME").prod(min_count=1) - 1


def metrics(result: Result, benchmark: Result, cfg: Execution) -> dict[str, float]:
    tab = result.ledger
    r = tab["return"].iloc[1:]
    if len(r) == 0 or not tab.index.equals(benchmark.ledger.index):
        raise ValueError("Need aligned sessions and at least one return.")
    total = tab.equity.iloc[-1] / cfg.capital - 1
    years = (tab.index[-1] - tab.index[0]).days / 365.2425
    with np.errstate(over="ignore"):
        cagr = np.expm1(np.log1p(total) / years)
    if not np.isfinite(cagr):
        cagr = np.nan
    excess = r - ((1 + cfg.rf) ** (1 / 252) - 1)
    active = r - benchmark.ledger["return"].iloc[1:]
    downside = np.sqrt(np.mean(np.minimum(excess, 0) ** 2)) * ROOT
    pnl = result.episodes.pnl.astype(float)
    var, es = tail(r)
    return {
        "Total return": total,
        "Annualized mean": r.mean() * 252,
        "CAGR": cagr,
        "Sharpe": ratio(excess.mean() * ROOT, r.std()),
        "Sortino": ratio(excess.mean() * 252, downside),
        "Calmar": ratio(cagr, -tab.drawdown.min()),
        "Information ratio": ratio(active.mean() * ROOT, active.std()),
        **active_test(active),
        "Max drawdown": tab.drawdown.min(),
        "Volatility": r.std() * ROOT,
        "Downside deviation": downside,
        "VaR 95%": var,
        "Expected shortfall": es,
        "Win rate": (pnl > 0).mean(),
        "Profit factor": ratio(pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()),
        "Holding sessions": result.episodes.sessions.mean(),
        "Trades": len(result.trades),
        "Turnover": tab.notional.sum() / tab.equity.mean(),
        "Costs": tab.cost.sum(),
        "Costs / capital": tab.cost.sum() / cfg.capital,
    }


def display(key: str, value: float) -> str:
    if pd.isna(value) or not np.isfinite(value):
        return "N/A"
    if key == "HAC p-value":
        return f"{value:.4g}"
    if key == "Trades":
        return str(int(value))
    return f"{value:,.2f}" if key in RATIOS else f"{value:.2%}"
