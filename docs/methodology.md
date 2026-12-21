# Research conventions

All inputs are daily session bars. Returns, targets and weights are decimal fractions internally. A basis point is 0.0001. Capital, P&L, prices and costs use one common quote currency. No FX conversion is performed.

## Data and timing

- Each row is a unique symbol and exchange-local weekday date. Intraday timestamps, weekends, invalid ranges, nonpositive prices, negative volumes, duplicate keys and missing required fields stop validation. An absent open is retained. Non-observed weekdays include legitimate holidays. Session counts are observed bars, without an exchange calendar. A missing entire row lengthens the next return interval. Inspect gaps before interpreting any annualized result.
- Yahoo requests daily OHLCV, retaining missing rows and converting the vendor index to local dates. Adjusted mode requests all four adjusted prices. These are synthetic units using vendor adjustment factors, with distributions implicitly reflected and no separate dividend credit. The alternative requests vendor OHLC without additional automatic adjustment. Vendor history may already incorporate splits. For CSV, users declare the basis of all four prices. Raw price-only research across corporate actions is unreliable. There is no independent corporate-action ledger.
- Current downloads can include corrections, back adjustments or a partial current session. Use a completed end date. There is no historical vintage or delisted-universe guarantee. FRED is context only. The sample consists of four explicitly fictional correlated paths generated with seed 73, cycling drifts and volatility every 95 weekdays.
- Single-asset backtests use the selected instrument’s observed dates. Portfolio execution requires identical session dates across every selected asset. A missing bar stops the study. No price is filled. Exploratory single-asset correlation panels use the union of dates, percentage changes **without filling**, and complete rows only. Each retained asset needs both adjacent prices. Restrict the universe to comparable markets, trading hours and currency. Complete-case filtering can itself bias the sample.

## Signals and execution

Let C be the close. Rolling statistics include the current close and require a full trailing window. Scheduled reviews start at index zero, then every k sessions. Undefined signals preserve the position. The last session’s decision has no execution event.

| Rule | Close decision and economic hypothesis |
|---|---|
| Trend | Hold the permitted fraction when fast SMA > slow SMA and zero otherwise. Persistent trends could offset delayed entry. |
| Momentum | On review, positive C(t)/C(t−w)−1 starts an h-session commitment. At expiry renew if eligible, otherwise exit. Positive returns may persist. |
| Reversion | z = (C − rolling mean)/sample standard deviation. Buy at z ≤ −entry and exit at z ≥ −exit. Intermediate values preserve exposure. A temporary dislocation may revert. |
| Volatility target | Target min(cap, annual target / (√252 × trailing sample deviation of simple returns)). Skip zero volatility. Volatility persistence might allow exposure scaling. |
| Buy and hold | One initial decision followed by passive ownership. The comparison always uses full exposure to the same asset and the same trading costs. |

The engine receives a desired fraction w after close t. At the next observed open P, let A = previous units × P, V = cash + A, c = (fee + spread/2 + slippage)/10000. For signed trade value x solve A + x = w(V − c|x|), giving x = (wV − A)/(1 + sign(wV − A)wc). Bound x between −A and cash/(1+c). Units increase by x/P, cash falls by x + c|x|. Costs are charged separately from the reference open. Close equity equals cash plus units × close. Tiny residuals below 1e−12 of equity are ignored. Target limits apply at order time, so market moves may cause drift.

Missing or nonpositive execution prices reject the instruction without queuing. Invalid targets outside [0,cap] are rejected. Subsequent eligible decisions can submit new instructions. The initial benchmark requires a valid second open. There are no deposits, withdrawals, interest on cash, shorts, borrowing, leverage, taxes, liquidity constraints, partial fills, complex orders or final liquidation charges. Sizing at the realized opening price assumes an idealized target-weight instruction. This is a timing model for research.

## Performance

The initial close is an equity anchor. Exclude its artificial zero return from daily statistics. Use r(t) = V(t)/V(t−1)−1 for remaining observations, f = (1+annual hurdle)^(1/252)−1 and e = r−f. The default annual hurdle is 3%. Sample standard deviation and covariance have denominator n−1. Ratios with near-zero denominators, missing episodes or insufficient history are unavailable. JSON uses null, tables use N/A. Small samples yield unstable estimates even when defined.

| Statistic | Definition |
|---|---|
| Total, monthly | End/initial − 1, or product of (1+r) within each month minus one, including partial months. |
| Annualized mean, CAGR | 252 × mean(r), and (end/initial)^(365.2425/calendar days) − 1. Very short periods amplify CAGR. |
| Volatility, downside | √252 × sd(r), and √(252 × mean(min(e,0)²)) including nonnegative observations in the denominator. |
| Sharpe, Sortino | √252 × mean(e)/sd(r), and 252 × mean(e)/downside. Rolling Sharpe uses 63 returns. |
| Drawdown, Calmar | V/running peak − 1, including starting capital. Calmar = CAGR / absolute worst drawdown. |
| Information ratio | √252 × mean(a)/sd(a) for daily active return a = strategy − benchmark. |
| HAC test | Two-sided null E[a] = 0, at least 30 returns. With u = a − mean(a), S = Σu² + 2Σ(k=1..5)(1−k/6)Σu(t)u(t−k). z = n mean(a)/√S. p = 2Φ(−abs(z)). Asymptotic Bartlett estimate, fixed bandwidth, no correction for strategy selection or multiple testing. |
| Turnover, costs | Sum of absolute trade values divided by average closing equity, both buys and sells, over the entire sample. Total explicit costs shown in currency and divided by initial capital. This excludes the opportunity cost of foregone compounding. |
| Trade outcomes | Count filled orders. For each completed flat-to-flat episode, P&L = ending cash − starting cash. Win rate = positive episodes / completed episodes. Profit factor = gross profits / absolute gross losses. Holding period = average difference in session indices. Open episodes excluded. |

The [Sharpe ratio discussion by William Sharpe](https://web.stanford.edu/~wfsharpe/art/sr/SR.htm) explains differential returns and time aggregation. Serial dependence can make square-root scaling misleading.

## Risk and scenarios

Daily loss L = −r. Historical VaR is the inverse empirical CDF at 95%. ES averages the worst 5% by probability mass, weighting a boundary observation fractionally. For 25 observations this uses the worst outcome and a quarter of the next, divided by 1.25. A tail smaller than one observation reduces to the sample maximum. Parametric VaR = Φ⁻¹(.95) sd(r) − mean(r). A gain-only sample can give negative loss quantiles. See [BIS market risk terminology](https://www.bis.org/committees/bcbs/basel-framework/standard/mar/10/inforce/2022-01-01/published/2019-12-15).

The stress table uses a separate static equal-weight basket. Deterministic loss is −w·shock for a parallel drop, double drop or per-asset shocks. The rate approximation uses modified duration × yield shift in decimals × invested fraction, ignoring convexity and basis risk. It requires a user-supplied sensitivity assumption. Other rows are one-day zero-mean normal loss quantiles, Φ⁻¹(.95)√(wᵀΣw). For a volatility multiplier m use m²Σ. Correlation stress replaces Σ with (1−λ)Σ + λσσᵀ where σ is the vector of marginal deviations. Scenario rows are independent and should not be added.

Monte Carlo draws independent daily normal log returns with historical mean of log(1+r) and its sample deviation multiplied by the selected scale. Path value = last observed equity × exp(cumulative draws). Loss = 1 − terminal/initial. Path drawdown includes starting wealth. The table gives marginal 5th, 50th and 95th percentiles with common random numbers, 3,000 paths and seed 73. Scaling log volatility while fixing log drift also changes expected simple returns. No volatility clustering, jumps, pathwise strategy reruns or forecasts are implied.

## Multi-asset execution and estimation

### Decision schedule and evaluation

For closes indexed 0 through T, the first decision is at close L after L complete returns. Initial capital is the equity anchor at that close. Purchases first occur at open L+1. The first evaluated return therefore includes initial costs and intraday P&L and excludes the overnight return before entry. Later decisions occur every k observed sessions while a subsequent open exists. Every decision records the start and end return dates of its training data. At least two out-of-sample returns are required.

For decision d, rolling estimation uses returns d−L+1 through d. Expanding estimation uses returns 1 through d. Frozen estimation uses only 1 through L for all targets. The first two are walk-forward tests that update as observations become available. Frozen provides a fixed-estimate holdout. All modes carry capital and positions continuously. The target at close d cannot depend on the next opening price. Changes in the chosen universe, training horizon or optimizer after inspecting results can still overfit the sample.

The app selects the overlapping date range by default. All selected symbols must have every session in the panel and trade synchronously in a common quote currency. The engine does not infer a holiday, delisting, currency conversion or stale mark. A missing opening price on any asset invalidates the full basket, including otherwise tradeable assets. There is no retry until another scheduled review. An unavailable optimizer solution skips the decision and records the exception. A study without any feasible targets returns an error. The benchmark still receives scheduled equal-weight targets on optimizer skips.

### Shared cash and costs

At the open, position values are Aᵢ = unitsᵢ × openᵢ and pre-trade equity V = cash + ΣAᵢ. The latest target w is expressed as fractions of **post-cost** equity E. With proportional one-way rate c, the scalar budget equation is

```text
E + c Σ|wᵢ E − Aᵢ| = V
xᵢ = wᵢ E − Aᵢ
new unitsᵢ = old unitsᵢ + xᵢ / openᵢ
new cash = old cash − Σxᵢ − c Σ|xᵢ|
```

Brent’s method solves in E/V on [0,1]. The residual is strictly increasing because c Σwᵢ < 1. Net settlement allows sale proceeds to fund buys in the same opening auction. The model assumes fills in fractional units at a known opening reference price plus costs. The engine ignores aggregate gaps below 1e−12 of equity and individual changes below 1e−14, and tolerates only rounding-scale negative cash residuals. It marks each position at its own close and maintains unchanged units until another successful trade. The reserve and asset limits are targets at rebalance and may drift.

Equal weight uses the same universe, capital, base reserve, decision schedule, execution rules and costs. Volatility targeting can hold more cash. The gross comparison replays identical targets at zero cost with its own position sizes. Direct trading costs measure the sum of per-leg charges. Gross minus net ending equity includes subsequent returns on those charges. Turnover counts both purchases and sales. Fills count asset orders. Flat-to-flat trade statistics are omitted because overlapping positions do not define a unique portfolio trade.

### Portfolio risk

All performance statistics use daily net portfolio equity changes after the training anchor. Historical loss quantiles, expected shortfall, Gaussian VaR, drawdowns and rolling volatility follow the definitions above. The risk tab runs the same Monte Carlo model on net account returns. Stress tests freeze the actual final weights, leave cash unchanged and estimate covariance using aligned out-of-sample asset returns. A closing variance share is a snapshot under that covariance, not an attribution of historical P&L. Each optimization also exposes its own training covariance and target variance shares. No evaluation covariance is passed to the optimizer.

Portfolio experiments are stored separately from single-asset reports. The ZIP includes exact selected bars, source and price basis, parameters, decision windows, unfilled instructions, positions, closing weights, both ledgers and a zero-cost path. Replay checks summary statistics, daily ledgers and units against archived CSVs with relative and absolute tolerances of 1e−8. What-if scenario sliders are outside the saved backtest.

### Optimizer

Estimate μ = 252 × sample means and Σ = 252 × sample covariance within each training window. Constraints are 0 ≤ w ≤ cap, sum(w) = 1 − reserve. Cash earns zero. Concentration is Σw² including cash. Variance shares are wᵢ(Σw)ᵢ/(wᵀΣw) and can be negative.

Equal weighting splits the budget. Minimum variance minimizes wᵀΣw. Maximum Sharpe maximizes (wᵀμ − annual hurdle)/√(wᵀΣw) when a positive numerator is feasible. Risk parity minimizes squared deviations of variance shares from 1/N. Volatility targeting scales the minimum variance basket by min(1, target/estimated volatility) and holds the rest in cash. The efficient frontier minimizes variance at increasing expected return floors. SLSQP is numerical and constrained risk parity may only approximate equal contributions. Singular covariance, infeasible limits or failed solves are surfaced. Small input changes can reverse rankings or concentrate weights.

## Regimes

After a 63-session warm-up classify stress first if 21-return annualized volatility exceeds 25% or drawdown is below −15%. Otherwise 63-session momentum above 5% gives uptrend, below −5% gives downtrend, else range. Each transition row divides adjacent state counts by departures. Next-session strategy returns are grouped by prior label. The correlation panel averages distinct pairs over 42 common returns. These are descriptive rules with unvalidated thresholds.

## Robustness

Vary the lookback, entry magnitude, volatility target or buy-and-hold cap by ±25%, rounding windows and removing invalid or repeated values. Costs add 0, 5, 10 or 25 bp per side split equally between fee and slippage. Subperiods are calendar years including partial years.

Training starts with max(126, longest warm-up + 63, floor(n/2)) sessions. Select the highest net training total return, preferring the baseline on ties. Evaluate the next 63 sessions, expand and repeat. A final fold shorter than 21 sessions is omitted. Folds start with fresh capital, using the latest desired exposure at the training close and subsequent chronological signals. Compound fold returns. Resets remove overnight continuity across folds and exclude forced exit costs. This estimates a re-selection procedure, distinct from the full-period fixed rule.

The circular moving-block bootstrap samples 10 consecutive returns at random with replacement, wrapping at the end. Concatenate and truncate to the original length, compound, and take 2.5% and 97.5% percentiles across 1,000 replicates with seed 73. This describes resampled fixed-strategy outcomes, assumes local dependence is representative and breaks longer dependence. It does not correct for strategy search.

**Strategy Survival Score** is a custom diagnostic. Clip each component to [0,1], take the arithmetic mean and multiply by 100. The cutoffs are heuristic and unvalidated.

- Forward performance = 0.5 + compounded fold return / 0.40.
- Cost retention = 1 − max(0, baseline return − return with 25 additional bp) / 0.20.
- Stability = 1 − range of full-period candidate returns / 0.40.
- Drawdown = 1 + worst signed drawdown / 0.40.
- Consistency = fraction of positive calendar years.

No score is assigned without trades, parameter variation or sufficient history. Scores depend on sample length and the search grid.
