"""Research diagnostics. No selection on validation outcomes."""

import numpy as np
import pandas as pd

from quantis.backtesting.engine import Result, run
from quantis.strategies.signals import Settings, signals


def bootstrap(r: pd.Series, block: int = 10, reps: int = 1000, seed: int = 73) -> np.ndarray:
    """Circular moving-block bootstrap of fixed-strategy total return."""
    if len(r) < block or block < 1 or r.min() <= -1 or not np.isfinite(r).all():
        raise ValueError("Need a complete return history at least one block long.")
    rng = np.random.default_rng(seed)
    log = np.log1p(r.to_numpy())
    if reps < 1:
        raise ValueError("At least one replicate required.")
    totals = []
    blocks = int(np.ceil(len(r) / block))
    for i in range(0, reps, 100):
        count = min(100, reps - i)
        starts = rng.integers(len(r), size=(count, blocks, 1))
        indices = ((starts + np.arange(block)) % len(r)).reshape(count, -1)[:, : len(r)]
        totals.append(np.expm1(log[indices].sum(axis=1)))
    return np.concatenate(totals)


def candidates(cfg: Settings) -> tuple[str, list[Settings]]:
    key = {"Buy and hold": "cap", "Volatility target": "target", "Reversion": "entry"}.get(
        cfg.strategy, "window"
    )
    center = getattr(cfg, key)
    grid = [center]
    for mult in [0.75, 1.25]:
        v = center * mult
        if key == "window":
            v = max(3, cfg.fast + 1 if cfg.strategy == "Trend" else 3, min(1000, round(v)))
        elif key == "cap":
            v = min(1.0, v)
        elif key == "target":
            v = min(2.0, v)
        elif not cfg.exit < v <= 10:
            continue
        if v not in grid:
            grid.append(v)
    return key, [Settings(**(cfg.model_dump() | {key: v})) for v in grid]


def total(res: Result, cfg: Settings) -> float:
    return float(res.ledger.equity.iloc[-1] / cfg.capital - 1)


def study(bars: pd.DataFrame, cfg: Settings, res: Result) -> dict:
    key, grid = candidates(cfg)
    warm = 1 if cfg.strategy == "Buy and hold" else max(c.window for c in grid)
    train = max(126, warm + 63, len(bars) // 2)
    if len(bars) < train + 63:
        return {"unavailable": f"Need at least {train + 63} sessions for training and evaluation."}
    sensitivity = {getattr(c, key): total(run(bars, c), c) for c in grid}
    costs = {
        extra: total(
            run(
                bars,
                cfg.model_copy(update={"fee": cfg.fee + extra / 2, "slip": cfg.slip + extra / 2}),
            ),
            cfg,
        )
        for extra in [0, 5, 10, 25]
    }
    folds = []
    for start in range(train, len(bars), 63):
        stop = min(start + 63, len(bars))
        if stop - start < 21:
            break
        prefix = bars.iloc[:start]
        best = max(grid, key=lambda c: total(run(prefix, c), c))
        # Fresh capital each fold. Initialize from the latest active decision at training close.

        history = bars.iloc[:stop]
        weights = signals(history.close, best)
        weights.iloc[start - 1] = weights.iloc[:start].ffill().iloc[-1]
        trial = run(history, best, start=start, targets=weights)
        folds.append(
            dict(
                start=str(history.index[start].date()),
                end=str(history.index[-1].date()),
                selected=getattr(best, key),
                net=total(trial, best),
            )
        )
    r = res.ledger["return"].iloc[1:]
    years = (1 + r).groupby(r.index.year).prod() - 1
    boot = bootstrap(r)
    oos = float(np.prod([1 + f["net"] for f in folds]) - 1)
    components = {
        "Forward return": 0.5 + oos / 0.4,
        "Cost retention": 1 - max(0, costs[0] - costs[25]) / 0.20,
        "Parameter stability": 1 - np.ptp(list(sensitivity.values())) / 0.40,
        "Drawdown": 1 + res.ledger.drawdown.min() / 0.4,
        "Positive years": float((years > 0).mean()),
    }
    components = {k: float(np.clip(v, 0, 1) * 100) for k, v in components.items()}
    score = float(np.mean(list(components.values()))) if len(grid) > 1 and len(res.trades) else None
    return dict(
        parameter=key,
        grid=sensitivity,
        costs=costs,
        folds=folds,
        years=years.to_dict(),
        oos=oos,
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        components=components,
        score=score,
    )
