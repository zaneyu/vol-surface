# vol-surface: design

Date: 2026-12-18. Status: draft for approval. Revision 4, after spec-critic passes 1-3.

## Intent

Résumé and interview evidence for options-heavy trading firms (Virtu, Optiver,
SIG, IMC). Zheyuan's public work covers statistics (market-gnn) and
microstructure engineering (orderbook) but nothing on derivatives. This
project answers one real question on real data, in the same evidence-first,
qualifier-preserving style as market-gnn:

> Does Deribit's BTC option market price 30-day variance above the variance
> that is subsequently realized, and does a delta-hedged short ATM straddle
> keep that premium after fees, spread and hedging costs?

The surface work is the necessary machinery for that question, and it is
reported on its own: how well raw SVI, SSVI and baselines fit, and how often
raw fits violate static no-arbitrage. A "no" on the premium is an acceptable,
publishable answer. The fitted surface is also the pricing input for project B
(an options market-making simulator on the orderbook engine), which gets its
own design afterwards.

## Goals

1. **Data.** A reproducible, checksummed download of every Deribit BTC and ETH
   option trade in the free history API, plus the following series:
   - BTC/ETH-PERPETUAL and BTC_USDC/ETH_USDC 1-minute candles;
   - quarterly futures candles;
   - the hourly DVOL index;
   - daily delivery prices.
2. **Surface.** Hourly snapshots of three things:
   - per-expiry raw SVI;
   - a global SSVI (arbitrage-free by construction under the
     Gatheral-Jacquier conditions);
   - two baselines: a smoothing spline in total variance, which is allowed to
     contain arbitrage and is reported as such, and SABR with β = 1.
   Report out-of-sample fit error, coverage (the share of hours and expiries
   that pass the data filters), and the raw-SVI static-arbitrage violation
   rate. SSVI violations are zero by construction, so they are not presented
   as a finding.
3. **Primary endpoint (one number).** The BTC 30-day variance risk premium,
   computed from a daily start at 08:00 UTC:
   - IV² is the 30-day model-free implied variance from the fitted surface,
     defined below;
   - RV is the sum of squared 5-minute log returns of BTC_USDC spot over the
     same exact 30 days;
   - both are annualized on a 365-day basis;
   - the endpoint is VRP = IV² − RV, in variance units, not vol units.
   Primary inference is a stationary block-bootstrap CI (expected block 30
   days). The median and a HAC t-statistic are secondary and labelled
   size-distorted at this n. See "Decision rule" for H0, H1, the sample and
   the pass/fail rule.
4. **Secondary endpoint (one pre-registered rule).** A short ATM BTC
   straddle on the first listed expiry with 21 ≤ T ≤ 35 days (the day is skipped if there is none), opened daily at
   08:00 UTC at the strike nearest the forward, held to expiry, and
   delta-hedged with the perp on one rule chosen on the design period.
   - P&L is in USD (see "Position ledger") and net of costs at the
     pre-registered 1× spread multiplier.
   - **Fill rule, pre-registered.** The straddle is sold at the SSVI model
     price minus 1× the signed spread proxy for its moneyness and tenor
     bucket.
   - **Entry check.** The entry price is compared with the nearest observed
     trade `price` within ±1 hour, and the gap is reported.
   - **Labelling.** The write-up calls this a model-price backtest, not an
     executable-fill backtest.
   - It is normalized by the premium collected at entry.
   - It is compared with the variance premium for the straddle's own tenor
     T, not the 30-day one.
   - The statistic is the mean normalized P&L with a block-bootstrap CI. The
     daily positions overlap about 21- to 35-fold, and the write-up says so.
   - P&L is attributed to gamma, theta, vega and an independently defined
     residual.
5. **Descriptive only (no significance claims).** These are reported without
   significance tests:
   - ETH versions of goals 3 and 4;
   - the hedge-rule grid (fixed 1h, 4h and 24h intervals, plus a delta band);
   - costs at 0× and 2× the spread;
   - a regime split by DVOL tercile, with the cut points fixed on the design
     period;
   - a HAR-RV forecast compared with implied variance under QLIKE loss.
6. **Holdout.** The study uses a sealed retrospective holdout and an
   additional forward check. Details are below.
7. **Write-up.** `RESULTS.md` in the repo, a `/vol-surface` note on the
   personal site, a project card in `lib/content.ts`, and one résumé bullet.

## Non-goals

- No live trading and no claim of a deployable strategy.
- No variance-swap replication from discrete strikes. Its truncation error
  would look like a premium, and it adds a grid dimension with no design.
- No ML volatility forecasting beyond the HAR-RV benchmark.
- No equity or index options: there is no free history for them.
- No local-vol or stochastic-vol calibration beyond the SABR comparison.

## Anti-goals (failure even if it runs)

- Tuning anything on the holdout, or calling the holdout "pre-registered"
  without the qualifier "retrospective".
- Quoting the trade-versus-mark cost proxy as an executable spread.
- Any figure on the site or résumé that loses its qualifier: "BTC", "about two
  years", "about 22 independent 30-day windows", "retrospective holdout",
  "1× estimated spread".
- A surface whose wings are mostly extrapolation, presented without its
  coverage numbers.

## Holdout and power (honest framing)

- **Data range.** Free trade history begins about 2024-11-22 for BTC (it is
  present by 2024-12-01 for ETH). That gives about 25 months, of which about
  22 usable independent 30-day windows: about 11 in design and 11 in holdout. Overlapping
  daily starts add precision but not independence.
- **Splits are on the window start date.** Each window's outcome (RV,
  expiry settlement) may run past its start; that read is allowed and is
  tested at both edges.
- **Design: starts 2024-12-01 to 2025-10-26.** The longest outcome is 35
  days, the maximum straddle T, so outcomes end by 2025-11-30. Every choice is made here, using rolling-origin
  evaluation (expanding window, monthly origins), not a single split. That
  covers:
  - surface filters and weights;
  - the hedge rule;
  - the cost estimate;
  - the DVOL terciles;
  - the MDE.
- **Gap: starts from 2025-10-27 to 2025-11-30 are unused.** This keeps design outcomes
  and holdout starts from overlapping.
- **Holdout: starts 2025-12-01 to 2026-11-13 (guarded, retrospective).** That
  is 35 days before the 2026-12-18 download, so every outcome, including
  straddle settlement, is complete. The author lived through this period, so it is
  not blind. It is guarded, not sealed:
  - holdout parquet files go in a separate partition with their own manifest;
  - the loader raises on any window start on or after 2025-12-01, and on any
    outcome read after 2025-11-30, unless a `HOLDOUT_UNLOCK` file exists;
  - `scripts/unlock_holdout.py` writes that file containing the git hash of
    the committed `PREREGISTRATION.md`;
  - CI fails if `HOLDOUT_UNLOCK` is committed before, or in the same commit
    as, `PREREGISTRATION.md`, so an out-of-order unlock shows in git history;
  - a test checks that every design-period code path runs with the holdout
    locked.
  The holdout is analysed once, and all copy says "retrospective holdout".
- **Forward: everything with a start after 2026-11-13.** This includes the
  trade data from 2026-11-14 onward and, from 2026-12-19, a remote-box
  recorder:
  - it snapshots `get_book_summary_by_currency` for BTC and ETH options every
    5 minutes (bid/ask price in coin, mark IV, mark price, underlying price,
    interest rate, open interest);
  - it also records the perp and quarterly-future top of book from `ticker`.
  The forward data serve two uses:
  - validating the cost proxies and the surface-fit error against real
    quotes;
  - a descriptive forward look at the primary endpoint.
  Months of forward data are too few for a VRP significance claim, and the
  write-up says so.
- If the design-period MDE is larger than any plausible premium, `RESULTS.md`
  says the premium question is underpowered on two years. The project then
  stands on the surface-construction and hedging-mechanics results.

## Decision rule (pre-registered)

- **Hypotheses.** H0: mean VRP ≤ 0. H1: mean VRP > 0, a one-sided test.
- **Sample.** The claim rests on the holdout only. The design period is
  reported as in-sample.
- **"Premium exists".** The one-sided 95% bootstrap CI lower bound on the
  holdout is above 0.
- **Effect size δ, pre-registered.** δ is 10% of the design-period mean
  implied variance; for 50% vol that is about a 2.5 vol-point gap. The
  design-period mean VRP is reported but is not the target.
- **"No evidence".** The lower bound is at or below 0 and the holdout MDE,
  computed on the design-period variance, is at or below δ.
- **"Underpowered".** The lower bound is at or below 0 and the MDE is above
  δ. The write-up then says two years cannot settle the
  premium question, and the project stands on the surface-construction and
  hedging-mechanics results.
- **Secondary endpoint.** The same rule, applied to the straddle's mean
  normalized net P&L, with δ = 10% of premium.
- **Inference check, required before the holdout is unlocked.**
  - Simulate AR-autocorrelated series with a known mean, about 330
    overlapping daily observations matched to the design period's
    autocorrelation.
  - Report the empirical coverage of the one-sided bootstrap bound.
  - If coverage is below 90%, the primary inference switches, as committed in
    `PREREGISTRATION.md`, to a one-sided t-test on about 11 non-overlapping
    30-day windows.

## Pricing conventions (fixed, not builder's choice)

- Deribit options are inverse, and their premium is quoted in the coin. Price
  them with Black-76 on the forward F_t, with no discounting (r = 0 in coin
  terms):
  - the model coin premium is `C_USD(F_t, K, T, σ) / F_t`;
  - the USD premium is `coin_price × F_t`.
  Spot `index_price` is not used for the coin-to-USD conversion of model
  prices; it is recorded only.
- **Consistency with Deribit's `iv` field.** Deribit computes the trade's
  `iv` with its own underlying and rate, so matching it tests the forward,
  not the pricer. The pricer is tested against hand values and put-call
  parity. The `iv` comparison is reported as the implied forward
  discrepancy, with a tolerance of 0.5% of F.
- **Forward per expiry:**
  1. If a dated future (daily, weekly, monthly or quarterly) expires with the option, use its price at the same
     minute.
     Expired futures' 1-minute candles are available; this was verified for
     BTC-27DEC24.
  2. Otherwise, take the median put-call-parity forward over pairs at the
     same strike with both legs traded within 60 s of each other and with
     the same taker side, which cancels the direction bias. At least 3 pairs
     are required.
  3. Otherwise, interpolate the annualized basis linearly in T between the
     perp (T = 0), the quarterlies and any parity-resolved expiries. Beyond
     the last quarterly, hold the last annualized basis flat.
  Every snapshot records which of the three sources was used. A sensitivity
  table reports the IV shift per 1% forward error.
- **Time.** Measured in calendar time with a 365-day year, 24/7.
- **Greeks.** Sticky-strike, from the current hourly surface's IV at the
  option's strike.
## Position ledger

- **Collateral.** The account holds collateral in coin. Every component is
  marked hourly in USD at the spot index S:
  - the coin balance, including the premium received;
  - the option position at its model coin price;
  - the unrealized P&L of the inverse perp, which is coin-denominated:
    contracts × (1/P_entry − 1/P_now) USD-sized units.
- **Hedge delta.** The delta to hedge is d(USD ledger value)/dS from that
  ledger, which includes the coin premium's own spot exposure. It is not the
  Black-76 delta alone. Its closed form is derived in `hedge/ledger.md`, and
  it is checked by finite difference in a test.
- **Settlement.** At expiry the option settles in coin at Deribit's delivery
  price.
- **Planted test.** The planted-GBM test (see "P&L attribution") runs twice:
  once on a USD-linear Black-76 position, and once on the coin-margined
  position hedged with the inverse perp.

## Surface construction

- **Input.** Trades from the trailing window, excluding block trades and
  combos. These are flagged by `block_trade_id` and `combo_id`, which appear
  on a trade only when set. A test checks that the filter drops a synthetic
  flagged trade. Each print is
  tagged by taker direction.
- **Filters**, defined in log-moneyness k = ln(K/F):
  - keep |k| ≤ 3σ_ATM√T;
  - keep at least 5 distinct strikes per expiry, with at least one on each
    side of the forward;
  - keep expiries with T ≥ 2 days.
  The trailing-window length, a cap on the vega-and-recency weights, and a
  direction-aware weighting are picked on the design period from a
  candidate set frozen in `PREREGISTRATION.md`.
  - **Direction-aware weighting.** Where a strike traded on both sides, buy
    and sell prints are weighted to equal total weight.
  - **One-sided strikes.** Where a strike traded on one side only, its prints
    are shifted by the signed spread proxy for their bucket toward mid. That
    adjustment is counted in coverage.
- **Mark price comparison.** The trade record has `mark_price` but no mark
  IV. Inverting `mark_price` with our forward gives a dense reference. It is
  not independent of the forward estimate, and the write-up says so. The
  surface fit is compared against it for every model.
- **Out-of-sample scoring.** Fit on window t, then score the trades in window
  t+1 by IV RMSE in log-moneyness against the new forward. The forward is
  updated, but the surface is not.
- **SSVI arbitrage constraints.** The Gatheral-Jacquier sufficient
  conditions are explicit optimizer constraints, not left to bounds:
  - θ_t is non-decreasing in t;
  - θφ(θ)(1 + |ρ|) < 4;
  - θφ(θ)²(1 + |ρ|) ≤ 4;
  - the calendar condition on φ.
  Every fitted surface is also checked numerically on the grid. Durrleman's
  g(k) ≥ 0 tests butterfly arbitrage, and monotone total variance across
  expiries tests calendar arbitrage. A test shows that an unconstrained fit
  trips the checker.
- **SABR baseline.** β = 1, objective is vega-weighted IV squared error.
- **Spline baseline.** A smoothing spline in total variance against k, per
  expiry. It is not arbitrage-checked by construction, and its violations
  are reported.

## 30-day SSVI-implied variance (VIX construction)

- **Strikes.** Apply the VIX integral to fitted SSVI prices over a
  log-moneyness grid of ±4σ_ATM√T with 201 points. Strikes beyond the
  observed ones are SSVI extrapolation, so the quantity is model-based, not
  model-free.
- **Interpolation.** Interpolate linearly in total variance between the two
  expiries that bracket 30 days, following the VIX convention.
- **Truncation.** Report the share of the variance that comes from beyond the
  last observed strike, and a sensitivity at ±3σ and ±5σ.
- **Missing days.** If no pair of expiries brackets 30 days with both passing
  the filters, the day is missing and is counted in coverage.
- **DVOL check (a diagnostic, not a gate).** Compare √(IV²) with DVOL,
  Deribit's own 30-day implied vol, which is built from its mid prices.
  - Report the signed gap and its time series.
  - The expected sign, pre-registered: trade-based IV sits slightly above a
    mid-based index, so the gap is ≥ 0.
  - If the design-period median absolute gap exceeds 3 vol points, the
    builder stops and investigates the forward and filters before running
    any endpoint. The design-period fix is documented, and the holdout stays
    locked.

## Costs

- **Fees.** Deribit's published schedule: the option fee is a per-contract
  fee on the underlying, capped at 12.5% of the premium, and there is a
  delivery fee at expiry. Hedges pay the perp taker fee. The schedule in
  force and the date it was checked are recorded in `configs/fees.yaml`. A
  dated history is kept if the schedule changed inside the sample.
- **Spread proxy.** The signed difference between trade and mark,
  `(trade − mark) × taker side`, per trade and excluding blocks and combos, is
  aggregated by moneyness and tenor bucket. It mixes half-spread, mark bias
  and adverse selection, so it is a biased proxy, not a spread. Results are
  shown at 0×, 1× (pre-registered primary) and 2× the proxy. The forward
  recorder's real bid/ask quotes are compared with the proxy and the gap is
  reported.
- **Hedge slippage.** Only candles exist for the study period. Each hedge pays the perp taker fee plus a pre-registered half-spread of 1 tick, with a sensitivity at 5 ticks. The forward recorder's perp top of book checks that tick assumption.

## P&L attribution

Per hedge step:
- gamma = ½Γ(ΔF)²;
- theta = Θ·Δt;
- vega = V·Δσ_K, where σ_K is the sticky-strike IV change between hourly
  surfaces;
- residual = the third-order Taylor remainder plus the discrete-hedge error,
  computed from its own formula rather than as total minus the other terms.

The reconciliation test (total = sum of the terms) is meaningful because the
residual is computed directly. The key validation is a planted path. On
simulated GBM with constant σ_imp ≠ σ_real and fine hedging, cumulative P&L
must converge to ∫½ΓS²(σ_real² − σ_imp²)dt, and the gamma term must recover
it.

## Data download

- **Pagination.** Page with `get_last_trades_by_currency_and_time` in
  ascending time, advancing `start_timestamp` to the last trade's timestamp.
  Deduplicate by `trade_id`. Check completeness per instrument: there must be
  no gaps in `trade_seq`, and any gaps are logged and counted.
- **Instrument metadata.** Expiry, strike and type are parsed from instrument
  names, because expired instruments are not listed by `get_instruments`.
- **Where it runs.** The download runs on remote-box: rate-limited,
  resumable, and writing day-partitioned parquet with a SHA-256
  `data_manifest.json`. The design and holdout periods have separate
  manifests.

## Approaches considered

- **A: real-data vol-surface and VRP study (chosen first).** This is the only
  option that produces a real finding. It covers what options interviews
  probe: skew, no-arbitrage, gamma P&L, and the variance risk premium.
- **B: options market-making simulator on the orderbook engine (chosen
  second).** It shows engineering and greek risk management, but its order
  flow is simulated, so it proves the code works rather than any edge. It
  quotes off A's fitted surface, which is why A goes first.
- **Equity index options from free snapshots (dropped).** With no history,
  only cross-section snapshots are possible: no hedging study and no VRP.

## Build conventions

- **Tooling.** Python 3.13 (scipy, pandas and pyarrow all have 3.13 wheels),
  src layout, and the same conventions as market-gnn: `pyproject.toml` with
  optional extras, pytest with warnings set to error, ruff, and GitHub
  Actions CI.
- **Modules:**
  - `data`: download, cache, holdout lock;
  - `black76`: inverse pricing, greeks, IV inversion;
  - `forward`;
  - `svi` and `ssvi`: fit and arbitrage checks;
  - `sabr`, `spline`;
  - `mfiv`: model-free implied variance;
  - `realized`: RV, HAR-RV;
  - `hedge`: backtest engine and attribution;
  - `costs`;
  - `stats`: HAC, stationary bootstrap, MDE, bootstrap-coverage
    simulation. The descriptive grid is shown with raw, unadjusted
    intervals, and the write-up labels them that way.
- **Required tests:**
  - inverse Black-76 against put-call parity and hand values;
  - IV round trip, and agreement with the trade `iv` field;
  - planted SSVI recovery;
  - arbitrage checks flag deliberately bad surfaces;
  - the planted-GBM attribution test;
  - fee-model hand examples;
  - holdout-lock enforcement;
  - pagination dedupe and gap detection on a synthetic page sequence;
  - holdout boundary edges: a 2025-10-26 design start runs, for both its
    30-day RV and a 35-day straddle settlement; a start on 2025-12-01
    raises while locked; and an outcome read after 2025-11-30 raises while
    locked;
  - the coin-ledger hedge delta against a finite difference;
  - model-free implied variance on a flat surface equals σ².

## Left to the builder

- The SVI and SSVI optimizer and its parameter bounds.
- The exact candidate sets in `PREREGISTRATION.md`. These must be frozen
  before any holdout unlock, and the SSVI constraints above stay fixed.
- Figure styling.
- The internal layout of each module.
