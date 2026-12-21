"""Immutable data snapshots and atomic experiment writes using SQLAlchemy Core."""

import json
import logging
import os
from datetime import UTC, datetime
from hashlib import sha256
from uuid import uuid4

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import (
    JSON,
    CheckConstraint,
    Column,
    Date,
    Float,
    ForeignKey,
    LargeBinary,
    MetaData,
    String,
    Table,
    create_engine,
    event,
    select,
)
from sqlalchemy.pool import StaticPool

from quantis.backtesting.engine import compare
from quantis.backtesting.portfolio import PortfolioSettings, run_portfolio
from quantis.data.market import validate
from quantis.statistics.performance import metrics
from quantis.statistics.robustness import study
from quantis.strategies.signals import HYPOTHESES, Settings

schema = MetaData()


def pk(name: str = "id") -> Column:
    return Column(name, String, primary_key=True)


def ref(name: str, table: str, primary: bool = False) -> Column:
    return Column(name, String, ForeignKey(table + ".id"), nullable=False, primary_key=primary)


def number(name: str) -> Column:
    return Column(name, Float, nullable=False)


assets = Table("assets", schema, pk())
sources = Table(
    "data_sources",
    schema,
    pk(),
    Column("provider", String, nullable=False),
    Column("basis", String, nullable=False),
    Column("retrieved", String, nullable=False),
    Column("first", Date),
    Column("last", Date),
)
prices = Table(
    "market_data",
    schema,
    ref("source", "data_sources", True),
    ref("symbol", "assets", True),
    Column("date", Date, primary_key=True),
    Column("open", Float),
    number("high"),
    number("low"),
    number("close"),
    number("volume"),
    CheckConstraint("low>0 AND high>=close AND close>=low AND volume>=0"),
)
strategies = Table("strategies", schema, pk(), Column("hypothesis", String))
configs = Table(
    "strategy_configurations",
    schema,
    pk(),
    ref("strategy", "strategies"),
    Column("parameters", JSON, nullable=False),
)
experiments = Table(
    "experiments",
    schema,
    pk(),
    ref("source", "data_sources"),
    ref("asset", "assets"),
    ref("config", "strategy_configurations"),
    Column("created", String, nullable=False),
    Column("first", Date),
    Column("last", Date),
    Column("version", String),
)
orders = Table(
    "orders",
    schema,
    pk(),
    ref("experiment", "experiments"),
    Column("decision", Date),
    Column("session", Date),
    number("target"),
    Column("status", String),
    CheckConstraint("session>decision"),
)
trades = Table(
    "trades",
    schema,
    ref("order_id", "orders", True),
    number("price"),
    number("quantity"),
    number("notional"),
    number("cost"),
    CheckConstraint("cost>=0"),
)
positions = Table(
    "positions",
    schema,
    ref("experiment", "experiments", True),
    Column("session", Date, primary_key=True),
    number("units"),
    CheckConstraint("units>=0"),
)
valuations = Table(
    "valuations",
    schema,
    ref("experiment", "experiments", True),
    Column("session", Date, primary_key=True),
    number("cash"),
    number("equity"),
    number("benchmark"),
    CheckConstraint("cash>=0 AND equity>0"),
)
risk_results = Table(
    "risk_results",
    schema,
    ref("experiment", "experiments", True),
    Column("results", JSON, nullable=False),
)
reports = Table(
    "reports",
    schema,
    ref("experiment", "experiments", True),
    pk("format"),
    Column("body", LargeBinary, nullable=False),
)


portfolio_runs = Table(
    "portfolio_experiments",
    schema,
    pk(),
    ref("source", "data_sources"),
    Column("created", String, nullable=False),
    Column("parameters", JSON, nullable=False),
    Column("archive", LargeBinary, nullable=False),
)


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def clean(data: dict) -> dict:
    """Convert scalar nonfinite metrics to JSON null, including numpy numeric scalars."""
    return {k: float(v) if np.isfinite(v) else None for k, v in data.items()}


class Store:
    def __init__(self, url: str | None = None):
        if url is None:
            load_dotenv()
            url = os.getenv("DATABASE_URL", "sqlite:///quantis.db")
        if url == "sqlite:///:memory:":
            # Streamlit reruns may switch threads. Retain exactly one connection per session.
            self.db = create_engine(
                url, poolclass=StaticPool, connect_args={"check_same_thread": False}
            )
        else:
            self.db = create_engine(url, pool_pre_ping=True)
        if self.db.dialect.name == "sqlite":
            event.listen(self.db, "connect", lambda db, _: db.execute("PRAGMA foreign_keys=ON"))
        schema.create_all(self.db)
        with self.db.begin() as conn:
            existing = set(conn.scalars(select(strategies.c.id)))
            for name, hypothesis in HYPOTHESES.items():
                if name not in existing:
                    conn.execute(strategies.insert(), dict(id=name, hypothesis=hypothesis))

    def snapshot(
        self, raw: pd.DataFrame, provider: str, basis: str, retrieved: str | None = None
    ) -> str:
        data = validate(raw)
        ident = sha256(
            json.dumps([provider, basis, retrieved]).encode() + data.to_csv(index=False).encode()
        ).hexdigest()
        with self.db.begin() as conn:
            if conn.scalar(select(sources.c.id).where(sources.c.id == ident)):
                return ident
            conn.execute(
                sources.insert(),
                dict(
                    id=ident,
                    provider=provider,
                    basis=basis,
                    retrieved=retrieved or now(),
                    first=data.date.min().date(),
                    last=data.date.max().date(),
                ),
            )
            existing = set(conn.scalars(select(assets.c.id)))
            for symbol in data.symbol.unique():
                if symbol not in existing:
                    conn.execute(assets.insert(), dict(id=symbol))
            rows = (
                data.assign(source=ident, date=data.date.dt.date)
                .replace({np.nan: None})
                .to_dict("records")
            )
            conn.execute(prices.insert(), rows)
        return ident

    def catalog(self, table: Table = sources) -> list[dict]:
        with self.db.connect() as conn:
            return [dict(row) for row in conn.execute(select(table)).mappings()]

    def read(self, source: str, symbol: str | None = None) -> pd.DataFrame:
        query = select(prices).where(prices.c.source == source)
        if symbol:
            query = query.where(prices.c.symbol == symbol)
        return validate(pd.read_sql(query, self.db))

    def save(self, source: str, asset: str, cfg: Settings, first: str, last: str) -> str:
        """Recompute from persisted input before committing the full run and both reports."""
        from quantis.reporting.export import render

        bars = self.read(source, asset).set_index("date").loc[first:last]
        res, bench = compare(bars, cfg)
        results = {
            "strategy": clean(metrics(res, bench, cfg)),
            "benchmark": clean(metrics(bench, bench, cfg)),
            "robustness": study(bars, cfg, res),
        }
        results = json.loads(json.dumps(results, allow_nan=False))
        eid = uuid4().hex
        meta = dict(
            id=eid,
            source=source,
            config=eid,
            created=now(),
            asset=asset,
            first=bars.index[0].date(),
            last=bars.index[-1].date(),
            version="0.1.0",
        )
        with self.db.connect() as conn:
            origin = conn.execute(select(sources).where(sources.c.id == source)).mappings().one()
        exports = render(meta, origin, cfg, res, bench, results)
        with self.db.begin() as conn:
            conn.execute(
                configs.insert(), dict(id=eid, strategy=cfg.strategy, parameters=cfg.model_dump())
            )
            conn.execute(experiments.insert(), meta)
            for row in res.orders.itertuples():
                oid = uuid4().hex
                conn.execute(
                    orders.insert(),
                    dict(
                        id=oid,
                        experiment=eid,
                        decision=row.decision.date(),
                        session=row.session.date(),
                        target=row.target,
                        status=row.status,
                    ),
                )
                if row.status == "filled":
                    conn.execute(
                        trades.insert(),
                        dict(
                            order_id=oid,
                            price=row.open,
                            quantity=row.quantity,
                            cost=row.cost,
                            notional=row.notional,
                        ),
                    )
            conn.execute(
                positions.insert(),
                [
                    dict(experiment=eid, session=d.date(), units=float(v))
                    for d, v in res.ledger.units.items()
                ],
            )
            conn.execute(
                valuations.insert(),
                [
                    dict(experiment=eid, session=d.date(), cash=c, equity=v, benchmark=b)
                    for d, c, v, b in zip(
                        bars.index,
                        res.ledger.cash,
                        res.ledger.equity,
                        bench.ledger.equity,
                        strict=True,
                    )
                ],
            )
            conn.execute(risk_results.insert(), dict(experiment=eid, results=results))
            conn.execute(
                reports.insert(),
                [dict(experiment=eid, format=k, body=v) for k, v in exports.items()],
            )
        logging.getLogger(__name__).info("Saved experiment %s on snapshot %s", eid, source)
        return eid

    def load(self, eid: str) -> tuple[dict, dict, dict]:
        with self.db.connect() as conn:
            meta = (
                conn.execute(select(experiments).where(experiments.c.id == eid))
                .mappings()
                .one_or_none()
            )
            if meta is None:
                raise ValueError("Unknown experiment")
            params = conn.scalar(select(configs.c.parameters).where(configs.c.id == meta["config"]))
            result = conn.scalar(
                select(risk_results.c.results).where(risk_results.c.experiment == eid)
            )
            files = {
                row.format: row.body
                for row in conn.execute(select(reports).where(reports.c.experiment == eid))
            }
            return dict(meta) | {"parameters": params}, result, files

    def replay(self, eid: str) -> str:
        item, _, _ = self.load(eid)
        return self.save(
            item["source"],
            item["asset"],
            Settings(**item["parameters"]),
            str(item["first"]),
            str(item["last"]),
        )

    def save_portfolio(
        self, bars: pd.DataFrame, provider: str, basis: str, cfg: PortfolioSettings
    ) -> str:
        """Snapshot the exact selected panel, then archive a replayable execution record."""
        from quantis.reporting.portfolio import bundle

        source = self.snapshot(bars, provider, basis)
        stored = self.read(source)
        body = bundle(run_portfolio(stored, cfg), stored, provider, basis)
        eid = uuid4().hex
        with self.db.begin() as conn:
            conn.execute(
                portfolio_runs.insert(),
                dict(
                    id=eid, created=now(), source=source, parameters=cfg.model_dump(), archive=body
                ),
            )
        return eid

    def portfolio_catalog(self) -> list[dict]:
        table = portfolio_runs.c
        query = select(table.id, table.created, table.source, table.parameters).order_by(
            table.created.desc()
        )
        with self.db.connect() as conn:
            return [dict(row) for row in conn.execute(query).mappings()]

    def portfolio_archive(self, eid: str) -> bytes:
        with self.db.connect() as conn:
            body = conn.scalar(select(portfolio_runs.c.archive).where(portfolio_runs.c.id == eid))
        if body is None:
            raise ValueError("Unknown portfolio experiment")
        return body
