"""Daily session data. Never infer a missing bar or an executable open."""

import re
from datetime import date, timedelta
from io import BytesIO

import numpy as np
import pandas as pd
import requests

COLUMNS = ["date", "symbol", "open", "high", "low", "close", "volume"]
SYMBOL = r"[A-Z0-9.^=_&-]{1,32}"


def validate(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.rename(columns=lambda x: str(x).strip().lower())
    if df.empty or df.columns.duplicated().any() or not set(COLUMNS) <= set(df):
        raise ValueError("Expected nonempty daily CSV with distinct columns: " + ", ".join(COLUMNS))
    df = df[COLUMNS].copy()
    df["date"] = pd.to_datetime(df.date, format="%Y-%m-%d", errors="coerce")
    df["symbol"] = df.symbol.astype("string").str.strip().str.upper()
    if (
        df.date.isna().any()
        or (df.date.dt.weekday >= 5).any()
        or (df.date != df.date.dt.normalize()).any()
    ):
        raise ValueError("Use weekday session dates in YYYY-MM-DD format.")
    if (
        not df.symbol.str.fullmatch(SYMBOL, na=False).all()
        or df.duplicated(["symbol", "date"]).any()
    ):
        raise ValueError("Invalid symbol or duplicate symbol/date.")
    for col in COLUMNS[2:]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
    values = df[COLUMNS[2:]]
    if not np.isfinite(values.drop(columns="open")).all().all() or np.isinf(df.open).any():
        raise ValueError(
            "Missing or non-finite high, low, close or volume. Only an absent open is allowed."
        )
    if (
        (df.volume < 0)
        | (df.low <= 0)
        | (df.low > df[["open", "close"]].min(axis=1))
        | (df.high < df[["open", "close"]].max(axis=1))
    ).any():
        raise ValueError("Inconsistent OHLC range, nonpositive prices or negative volume.")
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


def diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for symbol, g in df.groupby("symbol"):
        first, last = g.date.min(), g.date.max()
        rows.append(
            dict(
                asset=symbol,
                start=first.date(),
                end=last.date(),
                bars=len(g),
                absent_weekdays=len(pd.bdate_range(first, last)) - len(g),
                missing_opens=g.open.isna().sum(),
                moves_over_25pct=(g.close.pct_change(fill_method=None).abs() > 0.25).sum(),
            )
        )
    return pd.DataFrame(rows)


def yahoo(symbols: str, start: date, end: date, adjusted: bool) -> pd.DataFrame:
    import yfinance as yf

    tickers = list(dict.fromkeys(t.strip().upper() for t in symbols.split(",")))
    if len(tickers) > 15 or any(not re.fullmatch(SYMBOL, t) for t in tickers) or end <= start:
        raise ValueError("Choose up to 15 valid tickers and an increasing date range.")
    frames = []
    for symbol in tickers:
        try:
            df = yf.Ticker(symbol).history(
                start=start.isoformat(),
                end=(end + timedelta(days=1)).isoformat(),
                auto_adjust=adjusted,
                actions=False,
                keepna=True,
                timeout=15,
            )
            if df.empty:
                raise ValueError("No daily bars")
            df.index = df.index.tz_localize(None)
            frames.append(df.rename_axis("date").reset_index().assign(symbol=symbol))
        except Exception as exc:
            raise ValueError(
                f"Yahoo unavailable for {symbol}. Check ticker and dates or upload CSV. {exc}"
            ) from exc
    return validate(pd.concat(frames, ignore_index=True))


def fred(series: str) -> pd.DataFrame:
    if series not in {"DGS10", "FEDFUNDS", "CPIAUCSL"}:
        raise ValueError("Unsupported FRED series")
    try:
        resp = requests.get(
            "https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": series}, timeout=15
        )
        resp.raise_for_status()
        return parse_macro(resp.content, series)
    except Exception as exc:
        raise ValueError(
            f"FRED unavailable. Try later or visit fred.stlouisfed.org/series/{series}. {exc}"
        ) from exc


def parse_macro(content: bytes, series: str) -> pd.DataFrame:
    """Accept a two-column FRED export, retaining explicit missing observations."""
    frame = pd.read_csv(BytesIO(content), na_values=["."])
    if len(frame.columns) != 2 or frame.columns[1] != series:
        raise ValueError("Expected a date column followed by " + series)
    frame.columns = ["date", series]
    frame["date"] = pd.to_datetime(frame.date, format="%Y-%m-%d")
    frame[series] = pd.to_numeric(frame[series])
    if (
        frame.date.duplicated().any()
        or frame.date.isna().any()
        or not frame[series].notna().any()
        or np.isinf(frame[series]).any()
    ):
        raise ValueError("Invalid observations or duplicate dates.")
    return frame.sort_values("date").set_index("date")
