# QUANTIS
### Quantitative Intelligence & Strategy Research Platform

*Institutional-Style Strategy Research, Backtesting & Risk Intelligence*

Can a systematic rule survive trading costs, a change in parameters and evaluation on later data? QUANTIS follows a hypothesis from validated daily bars to a replayable research report. It separates the decision time from the fill, records rejected orders, and measures the result against a passive investment in the same asset.

**Local research software · Python 3.12 · No broker integration.** The included study uses fictional assets. After installation the sample, analytics and reports work offline.

![Running Streamlit dashboard with the synthetic ALPHA experiment](docs/dashboard.png)

[Read the sample PDF](docs/example/quantis.pdf) · [Downloadable HTML](docs/example/quantis.html) · [Formulas and model assumptions](docs/methodology.md)

## Run locally

On macOS or Linux run `sh scripts/run.sh` for a dashboard-only install. The launcher uses your active virtual environment or creates one in `~/.venvs/quantis`. For a development installation use Python 3.12 and run the following commands from the repository root. Keep the virtual environment outside folders that cloud storage can offload.

```sh
python3.12 -m venv "$HOME/.venvs/quantis"
source "$HOME/.venvs/quantis/bin/activate"
python -m pip install -e '.[dev]'
python -m streamlit run app/dashboard.py --server.address 127.0.0.1
```

Open [localhost:8501](http://127.0.0.1:8501). On Windows create the environment with `py -3.12 -m venv "$HOME\.venvs\quantis"` and activate with `& "$HOME\.venvs\quantis\Scripts\Activate.ps1"`. The base install `python -m pip install -e .` omits development dependencies.

## Reproduce the study

1. Select **Synthetic sample**, **ALPHA**, **Trend** and the full January 2021 through December 2025 window. Inspect 1,304 fictional weekday bars under **Market data**. The file is versionable and can be regenerated with `python scripts/sample.py`.
2. Use a 20-session fast mean and an 80-session slow mean, evaluated daily. Set capital to 100,000, maximum target to 100%, annual hurdle to 3%, fee to 2 bp, full spread to 4 bp and slippage to 1 bp. This costs 5 bp each way.
3. Inspect the first decision and next-session order, cash, costs and closing equity in **Strategy performance**. Export the ledger and closed episodes. Evaluate downside exposure under **Risk intelligence** and compare next-session returns by prior state in **Regime detection**.
4. Open **Robustness laboratory**. Inspect the 60/80/100-session grid, expanding training folds and circular bootstrap. The experimental survival score uses equal weights for five disclosed components.
5. Use **Research reports** to save the experiment and download the PDF, HTML, configuration and prices. **Replay stored inputs** recomputes from the database and compares the result with the archived metrics. The configuration ID refers to the local snapshot. Keep the database for one-click replay.
6. Open **Portfolio laboratory** to run the multi-asset experiment below. Its positions, benchmark and risk calculations are separate from the single-asset archive.

The same case runs headlessly with `python scripts/case_study.py`. It writes a new database experiment and both exports under `reports/<experiment-id>/`.

### Observed synthetic results

| Measure | Trend | Buy and hold |
|---|---:|---:|
| Net return | 44.62% | 145.74% |
| CAGR | 7.66% | 19.71% |
| Sharpe | 0.37 | 0.88 |
| Annualized volatility | 14.19% | 18.34% |
| Worst drawdown | −26.02% | −25.34% |
| Daily historical ES at 95% | 2.24% | 2.43% |
| Fills | 22 | 1 |
| Costs | 1,329.04 | 49.98 |

The trend rule reduced annualized volatility by 4.15 percentage points but suffered a slightly deeper drawdown. It lagged the passive asset by 101.12 percentage points. Adding 25 bp per side cut its return to 36.88%. A 60-session slow mean returned 95.26%, revealing substantial parameter sensitivity.

Across 11 forward folds, the separately reselected rule compounded to 4.26% from July 2023. The fixed-rule bootstrap range was −30.96% to 212.02%. The custom survival score was 47.4/100. Different evaluation windows and fold resets prevent a direct comparison of forward and full-period returns. This example demonstrates a failure to beat the benchmark on one artificial sample. It offers no evidence of a tradable edge.

## Multi-asset portfolio backtesting

![Portfolio laboratory with four synthetic assets](docs/portfolio.png)

The [portfolio engine](src/quantis/backtesting/portfolio.py) uses one cash account for the whole basket. It computes allocations using historical returns available at each decision close, then settles the rebalance at the following open. Prices change portfolio weights between rebalances. Both sales and purchases incur fees, half-spread and slippage.

1. Select at least two symbols with complete, synchronized sessions and a shared quote currency. Set the portfolio window, per-asset limit and cash reserve. Choose equal weight, minimum variance, maximum Sharpe, risk parity or volatility targeting.
2. Choose **Rolling** to refit on the most recent training window, **Expanding** to include all observations through each decision or **Frozen** to fit once and rebalance to those original weights. The schedule counts observed sessions. Set the interval longer than the evaluation period for a single entry.
3. **Performance** compares net returns to equal weight with the same cost assumptions, base reserve and schedule. Overlay the zero-cost portfolio to isolate the effect of trading costs. **Allocation** shows changing holdings and the training estimates behind each decision.
4. **Portfolio risk** computes historical and Gaussian loss estimates, expected shortfall, rolling volatility and simulated outcomes from the out-of-sample account. Stress scenarios use final holdings. The separate **Risk intelligence** page retains the original single-instrument analysis.
5. **Execution** includes a complete order history, target weights, ending holdings and direct costs. Save an experiment for replay under **Research reports** or download the ZIP for independent reproduction. A missing open rejects the whole basket. A failed optimization carries existing holdings until the next scheduled review and records the reason.

### Four-asset example

The default synthetic run trained on 252 returns through 21 December 2021 and evaluated 1,051 sessions through 31 December 2025. It used rolling minimum variance, a 21-session interval, 100,000 initial capital, no reserve and 5 bp per side. No training returns enter the performance statistics.

| Out-of-sample measure | Minimum variance | Equal weight |
|---|---:|---:|
| Net return | 17.93% | 50.10% |
| Annualized volatility | 5.56% | 8.49% |
| Worst drawdown | −9.54% | −10.01% |
| Daily expected shortfall at 95% | 0.74% | 1.13% |
| Filled orders | 170 | 204 |

Minimum variance reduced volatility and lagged equal weight on total return. Direct costs were 166.71. The closing wealth difference versus zero-cost execution was 174.72, including compounding. These outcomes describe one synthetic sample.

Run from Python or replay the [exported example](docs/example/portfolio.zip) offline.

```python
from pathlib import Path
import pandas as pd
from quantis.backtesting.portfolio import PortfolioSettings, run_portfolio
from quantis.reporting.portfolio import replay

bars = pd.read_csv("data/sample/synthetic.csv")
cfg = PortfolioSettings(method="Minimum variance", training=252, interval=21)
study = run_portfolio(bars, cfg)
print(study.summary())
print(study.reviews.tail())
print(study.portfolio.orders.tail())
verified = replay(Path("docs/example/portfolio.zip").read_bytes())
```

## Architecture

```mermaid
flowchart LR
    A[CSV / Yahoo / synthetic] --> V[Validated daily OHLCV]
    V --> D[(SQLAlchemy snapshots)]
    V --> S[Close signals]
    S --> B[Next-open engine]
    B --> L[Orders, fills, cash and equity]
    L --> R[Performance, risk and robustness]
    V --> P[Portfolio optimizer]
    P --> M[Multi-asset next-open ledger]
    M --> R
    M --> E
    E --> Z[Portfolio ZIP and replay]
    R --> E[Experiment archive]
    D --> E
    E --> H[PDF and HTML]
    R --> U[Streamlit]
    P --> U
    H --> U
    F[FRED / macro CSV] --> U
    I[FastAPI] --> V
```

- **Python, NumPy and pandas** keep returns, session alignment and ledger operations inspectable. Pydantic enforces strategy settings. Each rule shares the same close-to-target interface in `src/quantis/strategies`.
- **SciPy** handles distributions, linear feasibility and constrained optimization. Direct objectives expose budget and contribution constraints. A statsmodels comparison independently checks the custom autocorrelation-adjusted mean test. Fixed regime thresholds keep classifications interpretable without fitting a clustering model.
- **Streamlit and Plotly** provide linked research views. Matplotlib, ReportLab and self-contained HTML provide portable output. Optional FastAPI calls the same engine without requiring a second service for the UI.
- **SQLAlchemy Core** stores assets, sources, price snapshots, strategies, configurations, experiments, orders, trades, positions, valuations, risk results and reports. The market-data key is (snapshot, symbol, date). An experiment and both output files commit together. SQLite is the default. Initial tables are created on first archive use.

## Data sources

Use a CSV with one row per asset and session. Declare a consistent adjusted or unadjusted basis for all four prices. An example row from a fictional instrument follows.

```csv
date,symbol,open,high,low,close,volume
2025-01-02,EXAMPLE,100,104,99,102,183000
2025-01-03,EXAMPLE,103,105,101,104,155000
```

Try **Yahoo Finance** with SPY, AAPL, ^GSPC or RELIANCE.NS individually, subject to provider availability and usage terms. The [yfinance history adapter](https://ranaroussi.github.io/yfinance/reference/yfinance.price_history.html) requests observed daily bars. Use a common currency and comparable exchange hours for portfolios. Downloads are cached as dated snapshots and can be reopened under **Saved snapshot**. A provider error leaves data selection explicit. CSV and synthetic inputs remain available.

The macro panel accepts [DGS10](https://fred.stlouisfed.org/series/DGS10), [FEDFUNDS](https://fred.stlouisfed.org/series/FEDFUNDS) or [CPIAUCSL](https://fred.stlouisfed.org/series/CPIAUCSL). If the public CSV endpoint refuses access, upload the selected series as a two-column export with ISO dates and the series code as the second header. Missing observations remain missing. Revised macro history is excluded from signal generation.

## Research safeguards

Signal t uses observations through close t. The engine sizes fractional units at the next observed open after allowing for fee, half-spread and slippage. It values the position at that session’s close. A missing open rejects that order. A missing close fails validation. The benchmark starts at the second session’s open.

Daily simple returns are equity ratios minus one. Volatility is sample deviation × √252. Sharpe is mean daily return above the converted hurdle divided by sample deviation × √252. Drawdown is equity divided by its prior or current high minus one. Historical expected shortfall averages the worst 5% of loss mass. Undefined measures remain unavailable. The [methodology](docs/methodology.md) covers every model, unit, edge convention, training boundary, simulation and score formula.

## Testing and optional API

```sh
python -m pytest -q
ruff check
ruff format --check
python -m uvicorn quantis.api:app --host 127.0.0.1 --port 8000
```

Open [API documentation](http://127.0.0.1:8000/docs) for the POST /backtest schema. Supply a JSON object with `bars` containing one asset’s OHLCV records and optional `settings`. The endpoint returns the dated account value and performance metrics. For multiple instruments, use POST /portfolio/backtest with all long-form bars in `bars` and `PortfolioSettings` fields in `settings`. It returns the strategy and benchmark ledgers, holdings, orders, optimizer reviews, weights, gross path and performance measures. Neither endpoint persists or downloads prices.

The offline test suite covers price validation, prefix invariance, order accounting, risk quantiles, allocation constraints, walk-forward boundaries, report replay, the API and Streamlit navigation. The GitHub Actions workflow runs checks and builds the container. The optional screenshot script uses Node, Playwright and an installed Chrome browser against a running dashboard.

## Streamlit Community Cloud

Deploy the `main` branch with `app/cloud.py` as the entry point and Python 3.12. The root requirements file installs this repository and its declared dependencies. No API keys or database secrets are needed. The demo uses only the synthetic sample, disables external data and uploads, and keeps each visitor’s experiments in a separate in-memory database. Download results before closing or refreshing the session. Use `app/dashboard.py` for the local version with persistent storage and market data imports.

## Local deployment

- Set `DATABASE_URL` in an optional .env file using [.env.example](.env.example). For an existing PostgreSQL database, install `python -m pip install -e '.[postgres]'` and configure a postgresql+psycopg URL. Back up the archive before schema changes. PostgreSQL remains an unverified deployment option.
- With Docker Compose installed, run `docker compose up --build`. The container binds the host’s loopback interface and writes SQLite to a named volume. Set `QUANTIS_CONTAINER_DB` for an external database reachable from the container. Stop with `docker compose down`.
- Keep this single-user application on a trusted machine. The UI and optional API have no user authentication or tenant isolation. Configure access controls, TLS, resource limits, backups and versioned database migrations before shared deployment. Avoid committing restricted market data, secrets or local archives.

## Limits and roadmap

The engines support long-only fractional positions and cash. Portfolio execution assumes synchronized opening auctions, common trading days and a single currency. No shorting, leverage, borrow, market impact, partial fills, dividend cash ledger or delisting model is implemented. Missing trading days may reflect holidays or vendor gaps. Vendor revisions and surviving instruments may bias results. Gaussian paths omit volatility clustering. Bootstrap and HAC results remain sensitive to dependence assumptions and model selection.

Next priorities are exchange-specific calendars, timestamped corporate actions, multi-currency accounting, versioned migrations and PostgreSQL integration tests. A separate React/TypeScript client would be useful if collaborative workspaces require a dedicated API boundary.

## Technical interview guide

Trace an order through [the engine](src/quantis/backtesting/engine.py) and its [cash and timing tests](tests/test_core.py) to examine quantitative development. Review [scenario assumptions](src/quantis/risk/scenarios.py) and [weight constraints](src/quantis/portfolio/allocation.py) for portfolio risk. Follow a [saved experiment](src/quantis/database/store.py) through [forward testing](src/quantis/statistics/robustness.py) to discuss data lineage, selection bias and reproducibility.
