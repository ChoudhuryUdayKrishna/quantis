"""Synchronized long-only baskets. One cash account, decisions at close and fills next open."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field, field_validator
from scipy.optimize import brentq

from quantis.backtesting.engine import Result
from quantis.backtesting.execution import Execution
from quantis.data.market import validate
from quantis.portfolio.allocation import METHODS, allocate, contributions
from quantis.risk.scenarios import risk
from quantis.statistics.performance import metrics


class PortfolioSettings(Execution):
    method: str = "Minimum variance"
    training: int = Field(252, ge=2)
    interval: int = Field(21, ge=1)
    mode: Literal["Rolling", "Expanding", "Frozen"] = "Rolling"
    reserve: float = Field(0, ge=0, lt=1)
    target: float = Field(0.12, gt=0, le=2)

    @field_validator("method")
    @classmethod
    def known_method(cls, value: str) -> str:
        if value not in METHODS:
            raise ValueError("Unknown construction method")
        return value


@dataclass
class Basket(Result):
    positions: pd.DataFrame
    weights: pd.DataFrame


@dataclass
class PortfolioStudy:
    settings: PortfolioSettings
    portfolio: Basket
    benchmark: Basket
    gross: pd.Series
    targets: pd.DataFrame
    reviews: pd.DataFrame
    returns: pd.DataFrame

    @property
    def evaluation(self) -> pd.DataFrame:
        return self.returns.iloc[self.settings.training :]

    def summary(self) -> pd.DataFrame:
        """All statistics use only the funded out-of-sample account, including entry costs."""
        results = {}
        for label, book in [("Portfolio", self.portfolio), ("Equal weight", self.benchmark)]:
            stats = metrics(book, self.benchmark, self.settings)
            for key in ("Win rate", "Holding sessions", "Profit factor"):
                del stats[key]  # Multi-asset rebalances do not define flat-to-flat trades.
            stats["Normal VaR 95%"] = risk(book.ledger["return"].iloc[1:])["Normal VaR"]
            results[label] = stats
        return pd.DataFrame(results)

    def exposures(self) -> pd.DataFrame:
        w = self.portfolio.weights.iloc[-1]
        return pd.concat(
            [
                w.rename("Closing weight"),
                self.portfolio.positions.iloc[-1].rename("Units"),
                contributions(self.evaluation, w).rename("Variance share"),
            ],
            axis=1,
        )


def rebalance(
    cash: float, units: np.ndarray, prices: np.ndarray, target: np.ndarray, rate: float
) -> tuple[float, np.ndarray, np.ndarray]:
    """Solve E + c Σ|wᵢE − Aᵢ| = V in post-cost equity, then settle the net basket."""
    if (
        units.ndim != 1
        or not len(units)
        or units.shape != prices.shape
        or units.shape != target.shape
        or not np.isfinite([cash, rate]).all()
        or cash < 0
        or not 0 <= rate < 1
        or not np.isfinite([units, prices, target]).all()
        or (units < 0).any()
        or (prices <= 0).any()
        or (target < 0).any()
        or target.sum() > 1 + 1e-12
    ):
        raise ValueError("Invalid long-only rebalance inputs.")
    old = prices * units
    value = cash + old.sum()
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Opening equity must be positive and finite.")
    if np.abs(value * target - old).sum() <= 1e-12 * value:
        return cash, units.copy(), np.zeros_like(old)
    # Normalize to unit NAV to keep solver tolerance independent of account size.
    old_weights = old / value

    def residual(fraction: float) -> float:
        return fraction + rate * np.abs(target * fraction - old_weights).sum() - 1

    fraction = brentq(residual, 0.0, 1.0, xtol=1e-15) if rate else 1.0
    desired = target * (fraction * value)
    changes = desired - old
    changes[np.abs(changes) < 1e-14 * value] = 0.0
    balance = cash - changes.sum() - rate * np.abs(changes).sum()
    if balance < -1e-10 * value:
        raise ValueError("Rebalance exceeds available funds.")
    return max(0.0, balance), np.where(changes == 0, units, desired / prices), changes


def _schedule(returns: pd.DataFrame, cfg: PortfolioSettings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Row i of returns ends at close i+1. The next unseen row is the execution session."""
    if len(returns) < cfg.training + 2:
        raise ValueError(
            f"Need {cfg.training + 3} synchronized sessions including two evaluation returns."
        )
    if returns.shape[1] * cfg.cap < 1 - cfg.reserve - 1e-12:
        raise ValueError("Infeasible cap. Increase the cap, reserve or asset count.")
    targets = []
    reviews = []
    frozen = None
    for end in range(cfg.training, len(returns), cfg.interval):
        stop = cfg.training if cfg.mode == "Frozen" else end
        start = stop - cfg.training if cfg.mode == "Rolling" else 0
        sample = returns.iloc[start:stop]
        decision = returns.index[end - 1]
        review = dict(
            decision=decision,
            session=returns.index[end],
            train_start=sample.index[0],
            train_end=sample.index[-1],
            observations=len(sample),
        )
        try:
            if frozen is None:
                w = allocate(sample, cfg.method, cfg.cap, cfg.reserve, cfg.rf, cfg.target)
                if cfg.mode == "Frozen":
                    frozen = w
            else:
                w = frozen
        except ValueError as exc:
            if cfg.mode == "Frozen":
                raise ValueError(f"No feasible allocations. {exc}") from exc
            reviews.append(review | {"status": f"Skipped · {exc}"})
            continue
        if (
            not w.index.equals(returns.columns)
            or not np.isfinite(w).all()
            or w.min() < 0
            or w.max() > cfg.cap + 1e-9
            or w.sum() > 1 - cfg.reserve + 1e-9
        ):
            raise ValueError("Optimizer returned an invalid allocation.")
        if w.sum() > 1 - cfg.reserve:
            w = w * ((1 - cfg.reserve) / w.sum())
        targets.append(w.rename(decision))
        reviews.append(
            review
            | {
                "status": "Scheduled",
                "annual_mean": float(sample.mean() @ w * 252),
                "annual_volatility": float(np.sqrt(max(0, w @ sample.cov() @ w * 252))),
            }
        )
    if not targets:
        raise ValueError("No feasible allocations. " + reviews[0]["status"])
    schedule = pd.DataFrame(targets).rename_axis("decision")
    return schedule, pd.DataFrame(reviews).set_index("decision")


def _execute(
    opens: pd.DataFrame, closes: pd.DataFrame, targets: pd.DataFrame, cfg: PortfolioSettings
) -> Basket:
    """Start flat at the last training close. No order is carried over after a rejection."""
    dates = closes.index
    assets = closes.columns
    units = np.zeros(len(assets))
    cash = prev = peak = cfg.capital
    history = [(cash, cash, 0.0, 0.0, 0.0, 0.0)]
    holdings = [units.copy()]
    orders = []
    decisions = dict(zip(targets.index, targets.to_numpy(), strict=True))
    for i, (opening, close) in enumerate(zip(opens.to_numpy(), closes.to_numpy(), strict=True)):
        if i == 0:
            continue
        decision = dates[i - 1]
        notional = 0.0
        if decision in decisions:
            w = decisions[decision]
            missing = ~np.isfinite(opening) | (opening <= 0)
            rejected = missing.any()
            if rejected:
                status = "Rejected · missing open for " + ", ".join(assets[missing])
                changes = np.zeros_like(units)
            else:
                cash, units, changes = rebalance(cash, units, opening, w, cfg.rate)
                status = "filled"
                notional = float(np.abs(changes).sum())
            for j, symbol in enumerate(assets):
                if not rejected and changes[j] == 0:
                    continue
                amount = abs(changes[j])
                orders.append(
                    (
                        decision,
                        dates[i],
                        symbol,
                        w[j],
                        status,
                        opening[j],
                        changes[j] / opening[j] if not rejected else 0.0,
                        amount,
                        amount * cfg.rate,
                    )
                )
        equity = cash + units @ close
        if not np.isfinite(equity) or equity <= 0:
            raise ValueError("Nonpositive or nonfinite portfolio valuation.")
        peak = max(peak, equity)
        history.append(
            (cash, equity, equity / prev - 1, equity / peak - 1, notional * cfg.rate, notional)
        )
        holdings.append(units.copy())
        prev = equity
    ledger = pd.DataFrame(
        history, index=dates, columns=["cash", "equity", "return", "drawdown", "cost", "notional"]
    )
    positions = pd.DataFrame(holdings, index=dates, columns=assets)
    weights = (positions * closes).div(ledger.equity, axis=0)
    ledger["cash_weight"] = ledger.cash / ledger.equity
    ledger["concentration"] = weights.pow(2).sum(axis=1) + ledger.cash_weight.pow(2)
    log = pd.DataFrame(
        orders,
        columns=[
            "decision",
            "session",
            "symbol",
            "target",
            "status",
            "open",
            "quantity",
            "notional",
            "cost",
        ],
    )
    return Basket(
        ledger, log, pd.DataFrame(columns=["entry", "exit", "sessions", "pnl"]), positions, weights
    )


def run_portfolio(bars: pd.DataFrame, cfg: PortfolioSettings) -> PortfolioStudy:
    """Fit and evaluate one fixed universe of synchronized daily OHLCV bars."""
    data = validate(bars)
    count = data.symbol.nunique()
    if count < 2:
        raise ValueError("Select at least two assets.")
    if len(data) != count * data.date.nunique():
        raise ValueError(
            "Missing asset bars. Choose a common trading calendar and complete date range."
        )
    closes = data.pivot(index="date", columns="symbol", values="close")
    opens = data.pivot(index="date", columns="symbol", values="open")
    returns = closes.pct_change(fill_method=None).iloc[1:]
    targets, reviews = _schedule(returns, cfg)
    closes = closes.iloc[cfg.training :]
    opens = opens.iloc[cfg.training :]
    portfolio = _execute(opens, closes, targets, cfg)
    baseline = pd.DataFrame((1 - cfg.reserve) / count, index=reviews.index, columns=closes.columns)
    benchmark = _execute(opens, closes, baseline, cfg)
    gross_cfg = cfg.model_copy(update={"fee": 0.0, "spread": 0.0, "slip": 0.0})
    gross = _execute(opens, closes, targets, gross_cfg).ledger.equity.rename("Before costs")
    statuses = portfolio.orders.groupby("decision").status.first().to_dict()
    for decision in targets.index:
        reviews.loc[decision, "status"] = statuses.get(decision, "Unchanged")
    return PortfolioStudy(cfg, portfolio, benchmark, gross, targets, reviews, returns)
