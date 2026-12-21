import numpy as np
import pandas as pd


def classify(close: pd.Series) -> pd.Series:
    """End-of-session descriptive labels with fixed thresholds, no retrospective training."""
    vol = close.pct_change(fill_method=None).rolling(21).std() * np.sqrt(252)
    mom = close.pct_change(63, fill_method=None)
    dd = close / close.cummax() - 1
    labels = np.select(
        [(vol > 0.25) | (dd < -0.15), mom > 0.05, mom < -0.05],
        ["Stress", "Uptrend", "Downtrend"],
        default="Range",
    )
    return pd.Series(labels, index=close.index, name="State").where(mom.notna() & vol.notna())


def transitions(labels: pd.Series) -> pd.DataFrame:
    return pd.crosstab(
        labels.shift(), labels, normalize="index", rownames=["From"], colnames=["To"]
    )
