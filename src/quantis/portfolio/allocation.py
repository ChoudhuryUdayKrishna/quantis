"""Constrained long-only estimates on training observations only."""

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

METHODS = ["Equal weight", "Minimum variance", "Maximum Sharpe", "Risk parity", "Volatility target"]


def allocate(
    train: pd.DataFrame,
    method: str,
    cap: float = 1.0,
    cash: float = 0.0,
    rf: float = 0.03,
    target: float = 0.12,
    required: float | None = None,
) -> pd.Series:
    n = train.shape[1]
    budget = 1 - cash
    if method not in METHODS or n == 0 or len(train) < 2 or not np.isfinite(train).all().all():
        raise ValueError("Need a known allocation method and complete training returns.")
    if not 0 < cap <= 1 or not 0 < budget <= 1 or n * cap < budget - 1e-10 or target <= 0:
        raise ValueError("Infeasible budget or cap. Increase cash or the per-asset limit.")
    cov = train.cov().to_numpy() * 252
    mu = train.mean().to_numpy() * 252
    w = np.full(n, budget / n)

    def variance(x: np.ndarray) -> float:
        return float(x @ cov @ x)

    def obj(x: np.ndarray) -> float:
        v = variance(x)
        if method == "Maximum Sharpe":
            return (rf - x @ mu) / np.sqrt(max(v, 1e-18))
        if method == "Risk parity":
            return float(np.sum((x * (cov @ x) / max(v, 1e-18) - 1 / n) ** 2))
        return v * 100

    if method != "Equal weight":
        if np.min(np.linalg.eigvalsh(cov)) < 1e-12:
            raise ValueError("Singular covariance. Use more history or remove redundant assets.")
        constraints = [
            {"type": "eq", "fun": lambda x: x.sum() - budget, "jac": lambda x: np.ones_like(x)}
        ]
        if required is not None:
            constraints.append(
                {"type": "ineq", "fun": lambda x: x @ mu - required, "jac": lambda x: mu}
            )
            # A capped frontier endpoint can have a single feasible allocation.
            # Start on the feasible side and differentiate the quadratic exactly.
            if w @ mu < required:
                seed = linprog(-mu, A_eq=np.ones((1, n)), b_eq=[budget], bounds=(0, cap))
                if not seed.success or -seed.fun < required - 1e-10:
                    raise ValueError("Required return exceeds the feasible set.")
                w = seed.x
        if method == "Maximum Sharpe":
            best = linprog(-mu, A_eq=np.ones((1, n)), b_eq=[budget], bounds=(0, cap))
            if not best.success or -best.fun <= rf:
                raise ValueError(
                    "No feasible positive expected excess return. Maximum Sharpe unavailable."
                )
            w = best.x
        solution = minimize(
            obj,
            w,
            method="SLSQP",
            jac=(lambda x: 200 * (cov @ x))
            if method == "Minimum variance" and required is not None
            else None,
            bounds=[(0, cap)] * n,
            constraints=constraints,
            options={"ftol": 1e-11, "maxiter": 600},
        )
        w = solution.x
        if (
            not solution.success
            or abs(w.sum() - budget) > 1e-7
            or w.min() < -1e-8
            or w.max() > cap + 1e-8
            or (required is not None and w @ mu < required - 1e-7)
        ):
            raise ValueError("Allocation solver could not certify a feasible solution.")
        if method == "Volatility target":
            w = w * min(1.0, target / np.sqrt(variance(w)))
    return pd.Series(w, index=train.columns, name="Weight")


def frontier(train: pd.DataFrame, cap: float, cash: float) -> pd.DataFrame:
    low = allocate(train, "Minimum variance", cap, cash)
    mu = train.mean() * 252
    high = linprog(-mu.to_numpy(), A_eq=np.ones((1, len(mu))), b_eq=[1 - cash], bounds=(0, cap))
    if not high.success or -high.fun - low @ mu < 1e-8:
        return pd.DataFrame()
    points = []
    for level in np.linspace(low @ mu, -high.fun, 18):
        w = allocate(train, "Minimum variance", cap, cash, required=level)
        points.append((np.sqrt(w @ (train.cov() * 252) @ w), w @ mu))
    return pd.DataFrame(points, columns=["Volatility", "Expected return"])


def contributions(train: pd.DataFrame, w: pd.Series) -> pd.Series:
    cov = train.cov()
    var = w @ cov @ w
    if var <= 1e-18:
        return w * np.nan
    return w * (cov @ w) / var
