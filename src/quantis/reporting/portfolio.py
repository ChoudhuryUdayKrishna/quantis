"""Portable portfolio experiment with complete inputs and both account histories."""

import json
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from quantis.backtesting.portfolio import PortfolioSettings, PortfolioStudy, run_portfolio


def bundle(study: PortfolioStudy, bars: pd.DataFrame, provider: str, basis: str) -> bytes:
    stream = BytesIO()
    with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("settings.json", study.settings.model_dump_json(indent=2))
        archive.writestr("source.json", json.dumps(dict(provider=provider, basis=basis)))
        archive.writestr("bars.csv", bars.to_csv(index=False))
        for name, frame in [
            ("summary", study.summary()),
            ("reviews", study.reviews),
            ("targets", study.targets),
            ("exposures", study.exposures()),
            ("gross", study.gross),
        ]:
            archive.writestr(name + ".csv", frame.to_csv())
        for key, account in [("portfolio", study.portfolio), ("benchmark", study.benchmark)]:
            for field in ["ledger", "weights", "positions", "orders"]:
                archive.writestr(
                    f"{key}/{field}.csv", getattr(account, field).to_csv(index=field != "orders")
                )
    return stream.getvalue()


def replay(body: bytes) -> PortfolioStudy:
    """Recompute the portable experiment and compare ledger paths, positions and metrics."""
    with ZipFile(BytesIO(body)) as archive:
        settings = PortfolioSettings.model_validate_json(archive.read("settings.json"))
        data = pd.read_csv(
            archive.open("bars.csv"),
            dtype={"symbol": str},
            float_precision="round_trip",
            keep_default_na=False,
            na_values={"open": [""]},
        )
        study = run_portfolio(data, settings)
        checks = {"summary": study.summary()}
        for name, book in [("portfolio", study.portfolio), ("benchmark", study.benchmark)]:
            checks[f"{name}/ledger"] = book.ledger
            checks[f"{name}/positions"] = book.positions
        for name, actual in checks.items():
            expected = pd.read_csv(
                archive.open(name + ".csv"), index_col=0, float_precision="round_trip"
            )
            comparable = actual.copy()
            # CSV headers use a plain object index even for pandas string-typed tickers.
            comparable.columns = comparable.columns.astype(object)
            if isinstance(actual.index, pd.DatetimeIndex):
                comparable.index = actual.index.strftime("%Y-%m-%d")
            try:
                pd.testing.assert_frame_equal(
                    expected,
                    comparable,
                    check_names=False,
                    check_dtype=False,
                    check_exact=False,
                    rtol=1e-8,
                    atol=1e-8,
                )
            except AssertionError as exc:
                raise ValueError(
                    f"Replay differs in {name}. Check engine and dependency versions."
                ) from exc
        return study
