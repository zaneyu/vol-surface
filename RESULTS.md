# Results

## Verdict

**Underpowered.** On the retrospective BTC holdout (window starts
2025-12-01 to 2026-11-13), the one-sided 95% lower bound on the mean 30-day
variance risk premium is at or below 0, and the minimum detectable effect is
above the pre-registered effect size δ. Two years of Deribit history cannot
settle whether BTC options carry a variance risk premium. The project
therefore stands on its surface-construction and hedging-mechanics results.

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
VRP was −0.024 on the holdout against +0.015 on design. The holdout
straddle lost a quarter of its premium per window on average, against a
design (in-sample) gain. The data are consistent with no premium, and with
a premium smaller than about 0.08 in variance units (about 8 vol points at
50% vol). They do not separate the two.

## How the result was reached

Everything was frozen in `PREREGISTRATION.md` (commit `a02f1ac`) before
the holdout was unlocked (`HOLDOUT_UNLOCK`, commit `f0904fd`). An
independent critic reviewed the pre-registration twice before unlock. The
choices it froze:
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
frozen inputs on the repaired data. It is the result reported above. Both
runs give the same decisions on both endpoints.

## Surface construction (design period, in-sample)

| model | median OOS IV RMSE | median mark-IV RMSE | butterfly violations | calendar violations |
|---|---|---|---|---|
| SVI (per slice) | 1.24 vp | 0.68 vp | 0.47% | 1.08% |
| SSVI (whole surface) | 1.71 vp | 1.59 vp | 0 | 0 |
| SABR β=1 | 1.26 vp | 0.82 vp | ~0 | 0.20% |
| smoothing spline | 3.54 vp | 3.04 vp | 1.13% | 2.49% |

Out-of-sample means the next hour's prints, at 08:00 UTC on 330 design days.
SSVI is the only model that is arbitrage-free by construction, and that
constraint costs it about 0.5 vol points of fit against per-slice SVI and
SABR. Its η(1+|ρ|) ≤ 2 constraint binds on steep short-dated skews. The
pipeline uses SSVI because the variance swap integral and the straddle
marks need an arbitrage-free surface. SVI or SABR would be better for
marking single strikes.

Trade-window selection: with a 1-hour window, prints are freshest but
thinnest. Across 12 configurations and 1,320 design hours, it gave the
lowest next-hour error. The rolling monthly origins agreed from 2025-03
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
  from −0.153 (hourly) to −0.085 (24 h, the frozen rule). Every rule loses
  on average on the holdout. Hourly hedging costs USD 686 in fees per
  straddle against 190 at 24 h.
- **Costs:** 0×, 1× and 2× the spread proxy and 5-tick hedge slippage move
  mean `pnl_norm` by less than 0.005 (see the proxy limitation below).
- **Attribution** (holdout means, as a fraction of premium):
  - theta +0.53, vega +0.49 and hedge +0.47;
  - against volga −0.88, gamma −0.51 and delta −0.47;
  - the residual is +0.25. It is large because 24-hour hedging lets big
    daily moves through, and third-order terms are not small then.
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
- straddle: m = 12, window mean −1.008, lower bound −1.954.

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
- **Retrospective holdout.** It was guarded by the loader and CI and
  pre-registered, but it is not blind.
- **Two years.** About 22 independent 30-day windows in total, so the
  study can rule out only premiums larger than about 0.08 in variance units.
- **The size of the t-test under skew.** The design data are left-skewed.
  The nominal 5% bound has a false-premium rate of about 10%
  (`PREREGISTRATION.md`). The size-corrected bound is reported and is lower
  still.
- **Mark IV depends on the forward.** Mark-IV RMSE inverts Deribit's
  `mark_price` on this project's forward, not on Deribit's own underlying.
  Short tenors carry some forward-mismatch error.
- **Straddle coverage.** On about half of all days no expiry falls 21–35
  days out, because of Deribit's listing calendar. The straddle endpoint
  uses the remaining days.
- **Data repair.** One day of BTC candles was missing in run 1 and repaired
  for run 2 (see above). `finalize` does not check candle completeness.
