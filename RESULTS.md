# Results

## Verdict

**Underpowered.** On the retrospective BTC holdout (window starts
2025-12-01 to 2026-11-13), the one-sided 95% lower bound on the mean 30-day
variance risk premium is at or below 0, and the minimum detectable effect is
above the pre-registered effect size δ. Two years of Deribit history cannot
settle whether BTC options carry a variance risk premium. The project
therefore stands on its surface-construction and hedging-mechanics results,
not on the straddle's Greek attribution, which fails on the holdout (below).

The secondary endpoint, the delta-hedged short ATM straddle, gives the same
answer: **underpowered**.

| | VRP (variance units) | Straddle `pnl_norm` |
|---|---|---|
| non-overlapping windows used (m) | 10 | 12 |
| window mean | −0.002 | −0.250 |
| one-sided 95% t lower bound (primary) | −0.083 | −0.589 |
| size-corrected lower bound (secondary) | −0.125 | −0.704 |
| bootstrap lower bound (secondary, failed coverage) | −0.072 | −0.192 |
| matched MDE | 0.077 | 0.219 |
| δ | 0.024 | 0.10 |
| decision | underpowered | underpowered |

Qualifiers that apply to every number here:
- BTC, about two years of data, about 22 independent 30-day windows;
- the holdout is **retrospective**: the author lived through it, so it is
  guarded, not blind;
- straddle P&L is a model-price backtest at 1× an estimated spread.

The point estimates are no better than the design period's. The daily-mean
VRP was −0.024 on the holdout against +0.015 on design.

The holdout straddle figure depends on which starts are counted. The
pre-registered endpoint takes every 30th calendar start from 2025-12-01, so
that the straddles do not overlap: 12 straddles, mean −0.250 of premium.
All 185 holdout straddles (frozen 24 h rule, overlapping 21- to 35-fold)
average −0.087, with a median of +0.084. The 12 are a subset of the 185, so
this is a difference of sampling, not of P&L. With a standard deviation of
0.65, the mean of 12 has a standard error of about 0.19, which is more than
the 0.16 between the two figures. The design period (in-sample) shows a gain
on both counts (+0.137 on its windows, +0.070 over all starts).

**Post hoc:** nine of the 185 straddles, two of them among the 12, were sold
far too cheaply because of a flaw in the surface past its last fitted expiry.
Without them the means are −0.032 (10 windows) and +0.001 (176 straddles), and
the decision is still "underpowered". See "Flaw found after the holdout: flat
theta" below.

The data are consistent with no premium, and with a premium up to about 0.08
in variance units (about 7 vol points at 50% vol): the one-sided 95% upper
bound on the mean, window mean + t(0.95, 9) · sd/√m over the 10 holdout
windows (`results/holdout/BTC/summary.json`), is +0.080. They do not separate
the two.

## How the result was reached

Everything was frozen in `PREREGISTRATION.md` (commit `a02f1ac`) before
the holdout was unlocked (`HOLDOUT_UNLOCK`, commit `f0904fd`). An
automated (LLM) adversarial review checked the pre-registration twice before
unlock. The choices it froze:
- the surface configuration: 1-hour trade window, weight cap 5,
  direction-aware;
- the hedge rule: rehedge every 24 h;
- the inference method: non-overlapping t, because the bootstrap's coverage
  was 0.859 < 0.90;
- δ and the method-matched MDE;
- the DVOL tercile cuts.

The pre-registration had already said that "no evidence" could not be
reached, because both MDEs exceed δ. The possible outcomes were "premium",
"underpowered" or "undetermined".

### Re-run disclosure (pre-registered policy)

The BTC holdout ran twice; ETH ran once.

**Run 1** (09:16–09:48 UTC, `results/holdout/run1/BTC/`, log
`results/holdout/run1_holdout.log`) gave:
- VRP: underpowered (m = 9, window mean +0.032, lower bound −0.028);
- straddle: underpowered (m = 12, window mean −0.251, lower bound −0.590).

**Why it was re-run.** After run 1, 27 consecutive VRP starts
(2026-01-12 to 2026-02-09) were missing realized variance. The cause was in
the data, not the code. The 2026-02-10 candle files for BTC_USDC,
BTC-PERPETUAL and BTC-13FEB26 had zero rows: they were written during the
first download pass, which had been disrupted. The repair pass skipped files
that already existed. `finalize` checks option-trade sequence gaps only, so
it did not catch the empty candles. An audit of all 16,643 candle files
found no other empty file except dated futures with no trades. The three
files were re-fetched (1,440 rows each).

**Run 2** (10:11–10:43 UTC, `results/holdout/BTC/`, log
`results/holdout/run2_btc_holdout.log`) used the same code and the same
frozen inputs on the repaired data. It is the result reported above.

**This departs from the pre-registration.** `PREREGISTRATION.md` (unlock
order and re-runs) says the first complete `run_holdout.py` run per currency
is the result. Reporting run 2 breaks that sentence. The reason is a data
defect: three empty candle files, with no change to code or to the frozen
design inputs. Run 1 is kept in `results/holdout/run1/` and described above.
The repair made the VRP less favourable to a premium (window mean +0.032 in
run 1, −0.002 in run 2; lower bound −0.028 to −0.083), and no decision on
either endpoint changed.

**What the run records.** The same pre-registration sentence says
`summary.json` records the git head. It does not: the run happened on a
rsynced copy with no `.git`, so `git_head` is `"unknown"`. What is recorded
is `code_sha256_run_design` = `f937df2f…` and the `run_holdout.py` sha256
`8147056f…`. Both equal the values recomputed from the files at commit
`cfd8cfa` (`src/volsurface/**/*.py`, `scripts/run_design.py`,
`configs/candidates.yaml`; and `scripts/run_holdout.py`). The zero-price fix
below edits `src/`, so HEAD now gives a different `code_sha256`.

**Repair checks.** After the repair, `download finalize` was re-run and
`manifests/data_manifest_holdout.json` was refreshed. The three entries
(`BTC_USDC`, `BTC-PERPETUAL`, `BTC-13FEB26` on 2026-02-10) now carry
non-empty file hashes; before, they carried the hash of an empty file. The
new script `scripts/check_candles.py` checks that every `{CUR}_USDC` and
`{CUR}-PERPETUAL` candle file has 1,440 rows (parquet metadata only) across
the design, gap, holdout and forward splits, for BTC and ETH. It found 3,036
files, none with a different row count.

### Bug found after the holdout: zero futures prices

Deribit fills a newly listed future's candles with 0 until its first trade.
The forward curve took that 0 as a price. It is fixed in
`forward._last_close`, with tests, and `scripts/audit_zero_forwards.py`
measures the damage. The audit is post hoc. It rebuilds only the affected
hours and does not re-run any endpoint; the numbers above are the original
run's.

- **Design period:** no hour affected, BTC or ETH.
- **BTC holdout and forward period:** 16 of 9,185 hours used a zero price (15
  on 2026-04-11 and 12, one on 2026-12-05). Another 23 hours on 2026-04-12
  used a spread proxy built from a bad curve. The largest change in 30-day
  implied vol in any of them is 0.02 vol points.
- **Primary VRP:** none of its window starts is affected. The descriptive
  daily mean includes one affected start (2026-04-12), whose implied vol moves
  by 0.00001 vol points.
- **Primary straddle:** one of its 12 windows (start 2026-03-31) had one
  rebalance in an affected hour. The option delta there moves by 1.4e-7.
- **All 185 BTC straddles:** 15 had one affected rebalance. The largest delta
  change is 4e-5.
- **ETH (descriptive):** 64 hours, plus 63 through the proxy. Largest changes:
  0.04 vol points, and 7e-5 in delta. The three straddles that started in an
  affected hour paid the same entry spread before and after the fix.

The damage is small because a print whose forward is 0 has no implied vol, so
the filters dropped it: the cost was up to two lost expiries in an hour, not a
wrong surface. The hourly hedge rules and the attribution also read these
hours and were not recomputed. Tables: `results/audit_zero_forwards/`.

### Flaw found after the holdout: flat theta past the last fitted expiry

`SSVIParams.theta_at` holds total variance θ flat past the hour's last fitted
expiry, so implied vol falls as 1/√T there. A straddle on such an expiry is
sold too cheaply. The check below is post hoc: it was made after the holdout
was read and was not pre-registered. It re-runs nothing. The pre-registered
results above stand as published and the code is unchanged.

**Which entries.** Of the 185 BTC holdout straddles, 9 were sold at an entry
vol below 75% of DVOL (22% to 62%). The cutoff is post hoc, but the next
lowest entry is at 88%, so any cutoff between 62% and 88% picks the same nine.
All nine are `no_bracket` days in `vrp.csv` (no pair of fitted expiries around
30 days). The CSVs do not record the last fitted expiry, so the cause is
inferred from that and from the code. Three of the nine have a trade in the
same option within an hour of entry, and the model sold at about half the
traded price or less each time.

| start | days to expiry | entry vol / DVOL | `pnl_norm` |
|---|---|---|---|
| 2026-02-21 | 34 | 56% | −0.599 |
| 2026-03-01 (endpoint window) | 26 | 47% | −0.682 |
| 2026-05-03 | 26 | 62% | −0.237 |
| 2026-05-30 (endpoint window) | 27 | 41% | −2.006 |
| 2026-05-31 | 26 | 62% | −0.987 |
| 2026-07-26 | 33 | 37% | −2.896 |
| 2026-08-02 | 26 | 39% | −2.684 |
| 2026-08-30 | 26 | 22% | −3.590 |
| 2026-10-25 | 33 | 32% | −2.588 |

**Effect on the BTC straddle.**

| `pnl_norm`, 24 h rule | as published | without the nine |
|---|---|---|
| mean over all starts | −0.087 (185) | +0.001 (176) |
| mean of the non-overlapping windows | −0.250 (12) | −0.032 (10) |
| one-sided 95% t lower bound | −0.589 | −0.220 |
| matched MDE | 0.219 | 0.243 |
| decision | underpowered | underpowered |

So most of the published straddle loss comes from nine mispriced entries, and
it should not be read as evidence that selling BTC straddles lost money. The
right-hand column is not a corrected result: it drops the nine starts instead
of repricing them.

**What else it touches.**
- **Primary VRP: not affected.** `var30` needs a fitted expiry on each side of
  30 days, so it never reads θ past the last one. The nine days have no VRP
  value.
- **Hedge rules.** Without the nine, the six means range from −0.073 (hourly)
  to +0.001 (24 h). The other five rules still lose on average.
- **Attribution.** Volga goes from −0.88 to −0.80 and the residual from +0.25
  to +0.22, so the split still does not explain the P&L.
- **Same-tenor VRP.** The mean goes from −0.029 to −0.021.
- **Entry gap.** The mean goes from −2.6% to −0.2% of leg premium.
- **Design period.** No BTC entry of 174 is below 75% of DVOL (the lowest is
  81%).
- **ETH (descriptive) is hit harder.** 36 of 176 holdout entries are below 75%
  of DVOL, including 4 of the 12 windows, and all 36 are `no_bracket` days.
  Without them the mean goes from −0.443 to −0.043, the window mean from
  −1.008 to −0.045 (8 windows) and the lower bound from −1.954 to −0.176; still
  underpowered. ETH has no clear gap at the cutoff (the next entry is at 78%),
  so its count depends on the 75%. On design, 5 of 174 ETH entries are below
  it, including 1 window.

**Not measured.** The same flaw can misprice the hourly marks and hedge deltas
of any straddle in an hour whose fit stops short of its expiry. The committed
CSVs do not show those hours.

`python scripts/check_flat_theta.py` prints the entries, means and bounds from
the committed CSVs, and `tests/test_check_flat_theta.py` pins the numbers in
this section. The sibling project options-mm found the same behaviour on its
design data and stopped using the surface past the fitted range (its design
spec, "Design-period amendments", item A).

## Surface construction (design period, in-sample)

| model | median OOS IV RMSE | median mark-IV RMSE | butterfly violations | calendar violations |
|---|---|---|---|---|
| SVI (per slice) | 1.24 vp | 0.68 vp | 0.47% | 1.08% |
| SSVI (whole surface) | 1.71 vp | 1.59 vp | 0 | 0 |
| SABR β=1 | 1.26 vp | 0.82 vp | ~0 | 0.20% |
| smoothing spline | 3.54 vp | 3.04 vp | 1.13% | 2.49% |

Out-of-sample means the next hour's prints, at 08:00 UTC on 330 design days.
The spline extrapolates beyond the observed strikes, which biases its wings.
The calendar rate is calendar-violating grid points over all grid points of
adjacent expiry pairs.
SSVI is the only model that is arbitrage-free by construction, and that
constraint costs it about 0.5 vol points of fit against per-slice SVI and
SABR. Its η(1+|ρ|) ≤ 2 constraint can bind on steep short-dated skews (not
counted here). The
pipeline uses SSVI because the variance swap integral and the straddle
marks need an arbitrage-free surface. SVI or SABR would be better for
marking single strikes.

Trade-window selection: with a 1-hour window, prints are freshest but
thinnest. Across 12 configurations and 1,320 design hours, it gave the
lowest next-hour error. Weight cap 5 and 20 tie exactly (identical median
error), and direction-aware versus not differs by 0.004 vol points, so only
the window length was effectively selected. The rolling monthly origins agreed from 2025-03
onward (`results/design/selection_origins.csv`).

The SSVI-implied 30-day variance tracks Deribit's DVOL index. The median
gap is +1.27 vol points on design and +1.62 on the holdout; 6% of holdout
days exceed 3 points. The surface built from trade prints sits slightly
above DVOL, which is built from Deribit's mid prices.

![VRP](figures/vrp_timeseries.png)

## VRP and straddle, descriptive

- **DVOL terciles** (design cuts 40.8 / 51.7; raw bounds, no multiplicity
  adjustment). VRP mean was −0.071 in low-vol regimes (164 days), +0.009 in
  mid (104) and +0.067 in high (47). The high tercile's raw bootstrap lower
  bound is +0.036. A higher premium when implied vol is high fits the
  literature, but it is one of many raw intervals here and is not a claim.
- **Hedge rules** (holdout, all six; descriptive): mean `pnl_norm` ranges
  from −0.153 (hourly) to −0.087 (24 h, the frozen rule), over all 185
  straddles, not the 12 of the endpoint (see the verdict). Every rule loses
  on average on the holdout. Hourly hedging costs USD 686 in fees per
  straddle against 190 at 24 h.
- **Costs:** 0×, 1× and 2× the spread proxy and 5-tick hedge slippage move
  mean `pnl_norm` by less than 0.005 (0× is −0.085, 1× −0.087) (see the proxy limitation below).
- **Attribution: on the holdout it does not explain the P&L.** Holdout means
  over all 185 straddles (24 h rule), as a fraction of premium:
  - theta +0.53, vega +0.49 and hedge +0.46;
  - against volga −0.88, gamma −0.51 and delta −0.48;
  - vanna +0.08, and an unexplained residual of +0.25;
  - the net result, after fees and small terms, is −0.087.

  Volga alone is ten times the net result and the residual is nearly three
  times it. In the worst straddle (start 2026-08-30, −3.59) volga is −8.0 and
  the residual +4.2. The terms add up to the P&L by construction, so that
  agreement says nothing about whether the split means anything. A
  second-order expansion with a residual this large should not be read as
  saying why the straddle lost. The design period behaves much better (volga
  −0.14, residual +0.02).
  - The residual is the same under every hedge rule (mean 0.2481 under all
    six; the delta, gamma, theta, vega, vanna and volga means are identical
    across rules too), because `attribution.step` computes it per hour and per
    option and the hedge never enters it. It probably comes from third-order
    terms in the hourly forward and vol moves, the final step to intrinsic
    value at expiry, and hour-to-hour jumps in the 1-hour-window SSVI marks,
    which would inflate volga as well. None of this was tested. The
    per-straddle CSV holds only sums over the life of each straddle, so the
    residual with the last hour excluded cannot be computed from the committed
    outputs and was not.
- **HAR-RV vs implied variance** as a 30-day forecast, QLIKE on 315 common
  days: the means are close (0.172 HAR vs 0.176 implied). By median the
  implied variance is better (0.060 vs 0.091).
- **Forward period** (starts after 2026-11-13; descriptive; 5 complete VRP
  windows): mean VRP −0.66. It covers the late-November 2026 sell-off, when
  30-day realized vol reached about 94.

![Attribution](figures/attribution.png)

## ETH (descriptive only)

ETH holdout VRP and straddle are both "underpowered" by the same rule:
- VRP: m = 6, window mean −0.031, lower bound −0.268;
- straddle: m = 12, window mean −1.008, lower bound −1.954. Four of the 12
  windows were sold far too cheaply (post hoc, see "Flaw found after the
  holdout: flat theta").

ETH's chain is thinner than BTC's. On 145 of 348 holdout starts the fitted
surface has no pair of expiries bracketing 30 days, against 51 of 330 on
design. The ETH VRP rests on 180 days.

## Limitations

- **Trade prints, not quotes.** The surface is fitted to executed trades,
  weighted by recency, with one-sided strikes shifted by a spread proxy.
  It is not a quoted mid, and it sits 1–2 vol points above DVOL.
- **The spread proxy is far smaller than the quoted spread.** The proxy
  is an effective half-spread: the trade price against Deribit's mark. The
  book recorder started on 2026-12-19, and on its first ~86 snapshots the
  proxy is a median **6%** of the quoted half-spread, which is about 1.4%
  of the option's mark. Crossing the real quoted spread on both legs would
  cost about 0.014 more `pnl_norm` per straddle. That does not change any
  decision, because the straddle's lower bound is −0.59, but "1× estimated
  spread" understates execution cost for a quote-taker.
- **Flat θ past the last fitted expiry (found after the holdout).** Implied
  vol falls as 1/√T there, so 9 of 185 BTC straddles and 36 of 176 ETH
  straddles were sold below 75% of DVOL. This biases the straddle results
  towards a loss. The VRP endpoint is not affected. The code is not fixed and
  the published numbers are the original run's (see "Flaw found after the
  holdout: flat theta").
- **Retrospective holdout.** It was guarded by the loader and CI and
  pre-registered, but it is not blind.
- **Two years.** About 22 independent 30-day windows in total. The
  one-sided 95% upper bound on the mean VRP is about +0.080 in variance units
  (holdout windows: mean + t(0.95, 9) · sd/√m), so premiums much above that are
  excluded and smaller ones are not.
- **The size of the t-test under skew.** The design data are left-skewed.
  The nominal 5% bound has a false-premium rate of about 10%
  (`PREREGISTRATION.md`). The size-corrected bound is reported and is lower
  still.
- **Stale spot.** `perp_at` has no staleness cap: it takes the last closed
  perp candle however old. On design and on run-2 holdout no hour had NaN
  realized variance (0 `rv_nan`).
- **One proxy bucket has the wrong sign.** In the forward-period book
  comparison the spread-proxy bucket `m1_t4` (moneyness 0.5–1.0, 90–400
  days) has a negative median proxy (−0.0001 coin, −6.5% of the sell edge).
- **Mark IV depends on the forward.** Mark-IV RMSE inverts Deribit's
  `mark_price` on this project's forward, not on Deribit's own underlying.
  Short tenors carry some forward-mismatch error.
- **Straddle windows overlap slightly.** The 2026-06-29 (T = 32) and
  2026-09-27 (T = 33) windows run 2–3 days into the next sampled start.
- **Straddle coverage.** On about half of all days no expiry falls 21–35
  days out, because of Deribit's listing calendar. The straddle endpoint
  uses the remaining days.
- **Data repair.** One day of BTC candles was missing in run 1 and repaired
  for run 2 (see above). `finalize` does not check candle completeness;
  `scripts/check_candles.py` does.

## Diagnostics

Computed from the committed CSVs (`results/design/`, `results/holdout/BTC/`)
unless stated.

- **Variance from beyond the observed strikes.** Share of `var30` that comes
  from outside the observed strike range: median 7.3% on design and 9.3% on
  the holdout; 90th percentile 20.8% and 23.2%.
- **Truncation.** The headline `var30` integrates to ±4σ. Moving the cut
  from ±3σ to ±5σ raises it by 0.35 vol points on average on design (median
  0.34, max 0.94) and 0.59 on the holdout (median 0.53, max 1.7). That is
  well below the 1–2 vol point gap to DVOL.
- **Forward source for the bracketing expiries** (share of VRP days).
  Nearer expiry T1: future 55% / interp 42% / parity 4% on design; future
  84% / interp 15% on the holdout. Farther expiry T2: future 96% on design,
  98% on the holdout.
- **Filter pass rates.** At 08:00 on the 330 design days, every day was usable
  and 77% of the listed expiries were kept (median 7 of 9). Over all hourly
  snapshots, 99.9% of design hours and 97.3% of holdout hours were usable,
  with 73% (design) and 62% (holdout) of expiries kept.
- **Entry gap.** 154 of 185 holdout straddles have a same-leg trade within
  ±1 h of entry. The model fill sits a median −0.4% of leg premium below that
  trade (mean −2.6%, p10/p90 −3.6%/+3.1%).
- **Same-tenor VRP for the straddle.** Mean −0.029 on the straddle's own
  start days, against −0.002 over the VRP windows.
- **Funding the hedge ignores.** About −6.5 USD per straddle, or −0.002
  `pnl_norm` (24 h rule). `funding_missing_hours` is 21–34 per straddle, about
  4% of hours, which suggests a day-boundary drop that understates funding by
  about 4%. Descriptive only.
- **Forward sensitivity** (design, 402 expiry-by-moneyness cells; σ as a
  fraction, so 0.04 is 4 vol points). Per 1% forward error the market IV
  moves by +0.025 to +0.045 for OTM puts and −0.023 to −0.046 for OTM calls
  (puts up, calls down), and the SSVI IV at the strike by about ±0.005–0.015
  within 1σ of the money. Mark IV and the wings are the most exposed.
- **Trade `iv` against our forward** (`scripts/iv_check.py`, design days only,
  every third day, 30 minutes of prints before 08:00, 30,771 prints, forwards
  moved with the perp to each print's time). Median |discrepancy| 0.03%, p99
  0.37%; 0.5% of prints exceed the 0.5% tolerance (1.6% for expiries under 7
  days, 0.1% for 90+ days, none in between). The forward agrees with Deribit's
  own `iv` field to within the tolerance for all but a short-dated tail.
  Output: `results/design/iv_check_summary.csv`.
- **Perp top-of-book.** The book recorder logs the perp's top of book. No
  script analyses it yet.
