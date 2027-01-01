"""Generate reproducible Pages experiments with QUANTIS and synthetic prices only."""

import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

from quantis.backtesting.engine import compare
from quantis.backtesting.portfolio import PortfolioSettings, run_portfolio
from quantis.data.market import validate
from quantis.portfolio.allocation import METHODS
from quantis.reporting.portfolio import bundle
from quantis.statistics.performance import metrics
from quantis.strategies.signals import HYPOTHESES, Settings

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "pages"
DATA = OUT / "runs"


def save(key, account, benchmark, config, weights):
    ledger = account.ledger
    reference = benchmark.ledger
    if not ledger.index.equals(reference.index) or not np.isfinite(ledger.equity).all():
        raise ValueError("Invalid result")
    if not np.allclose(weights.sum(axis=1), 1):
        raise ValueError("Weights and cash do not balance")

    def stats(book):
        return {
            k: float(v) if np.isfinite(v) else None
            for k, v in metrics(book, benchmark, config).items()
        }

    def values(s):
        return s.round(7).tolist()

    data = dict(
        dates=ledger.index.strftime("%Y-%m-%d").tolist(),
        equity=values(ledger.equity),
        drawdown=values(ledger.drawdown),
        base=values(reference.equity),
        baseDrawdown=values(reference.drawdown),
        stats=stats(account),
        benchmark=stats(benchmark),
        weights={k: values(weights[k]) for k in weights},
        settings=config.model_dump(),
    )
    (DATA / f"{key}.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for name in ("index.html", "site.css", "lab.js"):
        shutil.copyfile(ROOT / "demo" / name, OUT / name)
    (OUT / "plotly.js").write_text(get_plotlyjs(), encoding="utf-8")
    bars = validate(pd.read_csv(ROOT / "data/sample/synthetic.csv"))
    assets = sorted(bars.symbol.unique())
    intervals = [21, 63, 126]
    costs = [0, 5, 15]
    menu = dict(
        methods=METHODS,
        strategies=list(HYPOTHESES),
        assets=assets,
        intervals=intervals,
        costs=costs,
    )
    (OUT / "menu.json").write_text(json.dumps(menu))
    for bp in costs:
        cost = dict(
            fee=0 if bp == 0 else bp - 3, spread=0 if bp == 0 else 4, slip=0 if bp == 0 else 1
        )
        for i, method in enumerate(METHODS):
            for interval in intervals:
                key = f"p-{i}-{interval}-{bp}"
                cfg = PortfolioSettings(method=method, interval=interval, **cost)
                study = run_portfolio(bars, cfg)
                weights = study.portfolio.weights.assign(Cash=study.portfolio.ledger.cash_weight)
                save(key, study.portfolio, study.benchmark, cfg, weights)
                (DATA / f"{key}.zip").write_bytes(
                    bundle(study, bars, "Synthetic sample", "Synthetic")
                )
        for i, strategy in enumerate(HYPOTHESES):
            for asset in assets:
                key = f"s-{i}-{asset}-{bp}"
                frame = bars[bars.symbol == asset].set_index("date")
                settings = Settings(strategy=strategy, **cost)
                book, ref = compare(frame, settings)
                cash = book.ledger.cash / book.ledger.equity
                save(key, book, ref, settings, pd.DataFrame({asset: 1 - cash, "Cash": cash}))
                with ZipFile(DATA / f"{key}.zip", "w", compression=ZIP_DEFLATED) as z:
                    z.writestr("settings.json", settings.model_dump_json(indent=2))
                    for name, df in [
                        ("bars", frame),
                        ("ledger", book.ledger),
                        ("orders", book.orders),
                        ("benchmark", ref.ledger),
                    ]:
                        z.writestr(name + ".csv", df.to_csv())
        print(f"Finished {bp} bp", flush=True)
    expected = len(costs) * (len(METHODS) * len(intervals) + len(assets) * len(HYPOTHESES))
    for suffix in ("json", "zip"):
        if len(list(DATA.glob("*." + suffix))) != expected:
            raise RuntimeError("Unexpected scenario count. Build in a fresh checkout.")
    print(f"Verified {expected} simulations")


if __name__ == "__main__":
    main()
