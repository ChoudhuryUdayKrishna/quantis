"""Persist and export a reproducible synthetic experiment from the repository root."""

from pathlib import Path

import pandas as pd

from quantis.database.store import Store
from quantis.strategies.signals import Settings


def main() -> None:
    store = Store()
    sid = store.snapshot(pd.read_csv("data/sample/synthetic.csv"), "Synthetic sample", "Synthetic")
    eid = store.save(sid, "ALPHA", Settings(), "2021-01-01", "2025-12-31")
    meta, results, files = store.load(eid)
    out = Path("reports") / eid
    out.mkdir(parents=True, exist_ok=True)
    print(meta, results)
    for ext, body in files.items():
        (out / f"quantis.{ext}").write_bytes(body)
    print(out)


if __name__ == "__main__":
    main()
