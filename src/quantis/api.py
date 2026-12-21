"""Optional local HTTP adapter. No remote data downloads or arbitrary file paths."""

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from quantis.backtesting.engine import compare
from quantis.backtesting.portfolio import Basket, PortfolioSettings, run_portfolio
from quantis.data.market import validate
from quantis.database.store import clean
from quantis.statistics.performance import metrics
from quantis.strategies.signals import Settings

app = FastAPI(title="QUANTIS Research", version="0.1.0")


class Bar(BaseModel):
    date: str
    symbol: str
    open: float | None
    close: float
    high: float
    low: float
    volume: float


class Request(BaseModel):
    bars: list[Bar] = Field(min_length=2, max_length=30000)
    settings: Settings = Settings()


@app.post("/backtest")
def evaluate(request: Request) -> dict:
    try:
        bars = validate(pd.DataFrame([row.model_dump() for row in request.bars])).set_index("date")
        if bars.symbol.nunique() != 1:
            raise ValueError("Supply one instrument.")
        result, benchmark = compare(bars, request.settings)
        return {
            "metrics": clean(metrics(result, benchmark, request.settings)),
            "benchmark": clean(metrics(benchmark, benchmark, request.settings)),
            "equity": dict(zip(bars.index.strftime("%Y-%m-%d"), result.ledger.equity, strict=True)),
        }
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


class PortfolioRequest(BaseModel):
    bars: list[Bar] = Field(min_length=2, max_length=30000)
    settings: PortfolioSettings = PortfolioSettings()


def records(frame: pd.DataFrame) -> list[dict]:
    """Preserve column precision, convert missing values and session labels for JSON."""
    table = frame.copy()
    for col in table.select_dtypes(include=["datetime"]):
        table[col] = table[col].dt.strftime("%Y-%m-%d")
    return table.astype(object).where(table.notna(), None).to_dict("records")


@app.post("/portfolio/backtest")
def portfolio_backtest(request: PortfolioRequest) -> dict:
    try:
        study = run_portfolio(
            pd.DataFrame([row.model_dump() for row in request.bars]), request.settings
        )
        summary = study.summary()

        def account(book: Basket) -> dict:
            return {
                "ledger": records(book.ledger.reset_index()),
                "positions": records(book.positions.reset_index()),
                "weights": records(book.weights.reset_index()),
                "orders": records(book.orders),
            }

        return {
            "settings": study.settings.model_dump(),
            "metrics": clean(summary.Portfolio.to_dict()),
            "benchmark_metrics": clean(summary["Equal weight"].to_dict()),
            "portfolio": account(study.portfolio),
            "benchmark": account(study.benchmark),
            "gross": records(study.gross.to_frame().reset_index()),
            "targets": records(study.targets.reset_index()),
            "reviews": records(study.reviews.reset_index()),
            "exposures": records(study.exposures().reset_index()),
        }
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
