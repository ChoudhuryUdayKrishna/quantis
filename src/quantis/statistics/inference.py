"""Two-sided test of mean active return, independent of the selection score."""

import numpy as np
import pandas as pd
from scipy.stats import norm


def active_test(active: pd.Series, lags: int = 5) -> dict[str, float]:
    """Intercept-only Newey-West sandwich, Bartlett weights, no finite-sample correction."""
    n = len(active)
    if lags < 0 or not np.isfinite(active).all():
        raise ValueError("Invalid lag or incomplete active returns.")
    if n < max(30, lags + 2) or active.std() < 1e-14:
        return {"HAC z": np.nan, "HAC p-value": np.nan}
    u = (active - active.mean()).to_numpy()
    meat = u @ u
    for k in range(1, lags + 1):
        meat += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k])
    if meat <= 0:
        return {"HAC z": np.nan, "HAC p-value": np.nan}
    z = float(active.mean() * n / np.sqrt(meat))
    return {"HAC z": z, "HAC p-value": float(2 * norm.sf(abs(z)))}
