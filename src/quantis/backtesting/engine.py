"""One instrument, fractional units and cash. Decisions at close, fills next observed open."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantis.strategies.signals import Settings, signals


@dataclass
class Result:
    ledger: pd.DataFrame
    orders: pd.DataFrame
    episodes: pd.DataFrame

    @property
    def trades(self) -> pd.DataFrame:
        return self.orders.loc[self.orders.status == "filled"]


def run(
    bars: pd.DataFrame, cfg: Settings, *, start: int = 0, targets: pd.Series | None = None
) -> Result:
    """Run on validated bars. start permits prior observations for signal warm-up."""
    if (
        not bars.index.is_monotonic_increasing
        or bars.index.has_duplicates
        or not 0 <= start < len(bars)
    ):
        raise ValueError("Need unique, ordered sessions and a valid evaluation start.")
    if (bars.close <= 0).any() or not np.isfinite(bars.close).all():
        raise ValueError("Every valuation requires a valid close.")
    decisions = signals(bars.close, cfg) if targets is None else targets
    if not decisions.index.equals(bars.index):
        raise ValueError("Signal dates must match sessions.")
    cash = prev = peak = cfg.capital
    units = 0.0
    rate = cfg.rate
    history, orders, episodes = [], [], []
    opened = None
    dates = bars.index
    weights = decisions.to_numpy()
    for i, (opening, close) in enumerate(
        zip(bars.open.to_numpy(), bars.close.to_numpy(), strict=True)
    ):
        if i < start:
            continue
        target = weights[i - 1] if i else np.nan
        cost = qty = notional = 0.0
        if not pd.isna(target):
            status = "filled"
            if not 0 <= target <= cfg.cap:
                status = "invalid target"
            elif not np.isfinite(opening) or opening <= 0:
                status = "unavailable open"
            else:
                # Solve target = (old position + x) / (equity - rate * abs(x)).
                position = units * opening
                gap = target * (cash + position) - position
                if abs(gap) > 1e-12 * (cash + position):
                    amount = gap / (1 + np.sign(gap) * target * rate)
                    amount = min(cash / (1 + rate), max(-position, amount))
                    qty = amount / opening
                    notional = abs(amount)
                    cost = notional * rate
                    if units == 0 and qty > 0:
                        opened = (i, cash)
                    cash = max(0.0, cash - amount - cost)
                    units = 0.0 if target == 0 else max(0.0, units + qty)
                    if units == 0 and opened is not None:
                        j, base = opened
                        episodes.append((dates[j], dates[i], i - j, cash - base))
                        opened = None
                else:
                    status = "unchanged"
            if status != "unchanged":
                orders.append(
                    (dates[i - 1], dates[i], target, status, opening, qty, notional, cost)
                )
        equity = cash + units * close
        peak = max(peak, equity)
        history.append((cash, units, equity, equity / prev - 1, equity / peak - 1, cost, notional))
        prev = equity
    ledger = pd.DataFrame(
        history,
        index=dates[start:],
        columns=["cash", "units", "equity", "return", "drawdown", "cost", "notional"],
    )
    return Result(
        ledger,
        pd.DataFrame(
            orders,
            columns=[
                "decision",
                "session",
                "target",
                "status",
                "open",
                "quantity",
                "notional",
                "cost",
            ],
        ),
        pd.DataFrame(episodes, columns=["entry", "exit", "sessions", "pnl"]),
    )


def compare(bars: pd.DataFrame, cfg: Settings) -> tuple[Result, Result]:
    if len(bars) < 2 or not np.isfinite(bars.open.iloc[1]):
        raise ValueError(
            "Buy-and-hold entry requires the second session open. Change the date range."
        )
    return run(bars, cfg), run(
        bars, cfg.model_copy(update={"strategy": "Buy and hold", "cap": 1.0})
    )
