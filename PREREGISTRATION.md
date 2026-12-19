# Pre-registration — Deribit BTC variance risk premium

Committed before the holdout is unlocked. Everything below was chosen on the
design period only (window starts 2024-12-01 to 2025-10-26, outcomes to
2025-11-30), with the holdout locked by the loader. The design outputs it
cites are committed under `results/design/` (BTC) and `results/design/eth/`
(ETH, descriptive only).

The holdout (window starts 2025-12-01 to 2026-11-13) is **retrospective**: the
author lived through it, so it is guarded, not blind. It is analysed once, by
`scripts/run_holdout.py`, which reads only the frozen choices recorded here.

## Data

- Deribit public history, downloaded 2026-12-18/19 (logs:
  `results/design/logs/download*.log`, `finalize.log`). `finalize` found **0 missing `trade_seq`** in every split (design 8.13M,
  gap 0.87M, holdout 5.20M, forward 0.61M option trades;
  `results/data_gaps.csv`, `manifests/`).
- 128 task failures in the first download pass (11 holdout days in
  2026-02, caused by an environment change on the download host and one
  transient API error; `results/design/logs/download_failures_run1.jsonl`)
  were re-downloaded cleanly before finalize.

## Frozen choices (BTC)

### Surface construction — `SnapshotCfg`

- Candidate set (frozen in `configs/candidates.yaml` before selection):
  `window_h ∈ {1, 3, 6}`, `weight_cap ∈ {5, 20}`,
  `direction_aware ∈ {true, false}` — 12 configurations.
- Selection: SSVI out-of-sample IV RMSE on the next hour's prints, at 02,
  08, 14 and 20 UTC of every design day (1,320 hours), rolling monthly
  expanding origins; final choice = lowest median OOS RMSE over the whole
  design period, among configurations scored on ≥ 95% as many hours as the
  best (none excluded).
- **Chosen: `window_h = 1`, `weight_cap = 5`, `direction_aware = true`**
  (median OOS IV RMSE 1.74 vol points; `selection_summary.csv`). It ties
  exactly with `weight_cap = 20` (the cap never binds in a 1-hour
  window); ties go to the first configuration in candidate order. The
  rolling origins picked a 1-hour window from 2025-03 on, `direction_aware
  = false` at 3 of those 8 origins (`selection_origins.csv`).

### Hedge rule

- Candidates: fixed intervals {1, 4, 24} h and delta bands
  {0.05, 0.1, 0.2} × the straddle's 2-coin gross notional.
- Selection: best median net `pnl_norm` at 1× spread proxy and a 1-tick
  hedge half-spread, on design starts where every rule completed (n = 174).
- **Chosen: rehedge every 24 h** (median `pnl_norm` 0.133;
  `hedge_rules.csv`). It is chosen by median, as the plan specifies; it is
  also the highest-variance rule (sd 0.283), and the 0.2 band has the
  higher mean (0.080 vs 0.070). Differences between rules are untested, so
  this is not a claim that 24 h is the best hedging frequency. Hourly
  hedging was worst (mean −0.025): total fees average USD 900 per straddle
  under hourly hedging vs 264 at 24 h, almost all of the difference being
  perp taker fees.

### Straddle coverage

- The pre-registered rule takes the first listed expiry with
  21 ≤ T ≤ 35 days. On 156 of 330 design days none exists: Deribit lists
  weeklies only out to ~20 days and the next monthly is often > 35 days
  away (checked against the traded expiries). The rule is kept; the
  holdout reports its own coverage.

### DVOL gate and terciles

- Median |√IV² − DVOL| on design starts = **1.27 vol points** (threshold
  3): passed. The median signed gap is +1.26, the pre-registered sign.
- DVOL tercile cuts (08:00 UTC design DVOL): **40.82** and **51.74**
  (`dvol_terciles.csv`).

### Effect sizes and power

| Endpoint | δ | MDE (HAC/normal, 348 daily) | MDE matched to the primary method |
|---|---|---|---|
| VRP (variance units) | 0.0243 (= 10% of design mean IV² 0.2427) | 0.0512 | **0.0772** (m = 11) |
| Straddle `pnl_norm` | 0.10 | 0.1013 | **0.2185** (m = 12) |

- Matched MDE (`results/design/power_matched.csv`, `scripts/prereg_power.py`):
  `(t₀.₉₅,ₘ₋₁ + t₀.₈₀,ₘ₋₁)·s/√m`, s = design standard deviation of the
  endpoint, m = the expected number of non-missing windows out of the 12
  calendar windows (every 30th holdout start from 2025-12-01).
  - VRP: 12 × design finite share 318/330, floored → 11 (its missing days
    are irregular).
  - Straddle: its missing days follow Deribit's listing calendar, not
    chance. Each of the 12 holdout calendar starts has a last-Friday
    monthly expiry 21–35 days out, so m = 12. The calendar rule is checked
    on design: all 159 design days it marks have a straddle. Finite-share
    scaling would give m = 6 and MDE 0.3395; that rule was coded after the
    design outputs existed and is reported only.
- **`decide()` uses the matched MDE.** Both are above δ, so a lower bound
  at or below 0 reads "underpowered", not "no evidence", for both
  endpoints. **The holdout can therefore only return "premium",
  "underpowered" or "undetermined" (fewer than 3 finite windows) on either
  endpoint; "no evidence" is unreachable.** This does not depend on
  deviation 2: the spec's literal HAC/normal MDE is also above δ (VRP
  0.0512 > 0.0243; straddle 0.1013 > 0.10). One year of holdout cannot
  rule out a premium of δ. This is stated before the holdout is read.

### Inference method

- Coverage check (required by the spec before unlocking): AR(1) daily
  process, rolling 30-day means, n = 318, 1,000 simulations, φ calibrated
  so the simulated mean sample lag-1 autocorrelation matches the design
  VRP's (0.965 → φ = 0.097).
- One-sided 95% stationary-bootstrap bound (mean block 30) coverage:
  **0.859 < 0.90**.
- **Primary inference therefore switches**, as the spec commits, to the
  one-sided 95% Student-t lower bound on non-overlapping 30-day windows
  (`stats.nonoverlap_t_lower`, every 30th calendar start from 2025-12-01,
  missing days dropped after subsampling). The bootstrap bound and HAC t
  are reported as secondary and labelled. The straddle endpoint follows
  the primary's switch; its own coverage was not simulated separately.
- Windows are approximately non-overlapping: a straddle with T up to 35
  days can overlap the next window's start by a few days.
- **Size and power under the design skew.** Both endpoints are
  left-skewed, which makes the t lower bound clear 0 too often.
  Resampling the centred design values iid (`power_matched.csv`):

  | | VRP (m = 11) | Straddle (m = 12) |
  |---|---|---|
  | false-premium rate of the nominal 5% bound | 10.2% | 9.5% |
  | size-corrected critical value (nominal) | 2.667 (1.812) | 2.403 (1.796) |
  | power of the nominal bound at δ (resampled) | 0.26 | 0.36 |
  | power of the nominal bound at the design mean (resampled) | 0.19 | 0.26 |

  The resampled power includes the nominal bound's excess size (about
  10%), so it is optimistic; the exact noncentral-t power at δ is 0.20
  (VRP) and 0.31 (straddle).

  The method is committed and is kept. The size-corrected bound is
  reported as a labelled secondary column (`lower_size_corrected`) and is
  not used by `decide()`. **If `decide()` returns "premium" but the
  size-corrected bound is ≤ 0, RESULTS.md says so in the headline.** At
  this power a "premium" result likely overstates the effect.
- Window independence: lag-30 autocorrelation of the design daily series
  is 0.031 (VRP) and −0.092 (straddle).

### In-sample design results (not the claim)

From `inference.csv` and `design_offsets.csv`:

- VRP: daily mean 0.0148; mean of the 11 non-overlapping windows 0.0107,
  t lower bound −0.0287. Across all 30 starting offsets the bound ranges
  −0.063 to −0.019.
- Straddle (24 h, 1×): daily mean 0.070; mean of the 11 windows 0.137, t
  lower bound +0.021. Of the 20 starting offsets with at least 3 windows,
  only offset 0 gives a bound > 0 (median −0.142, minimum −0.762), and the
  hedge rule was chosen on these same starts. This is not evidence for a
  premium and is not the claim.
- Costs in context: the 1× spread proxy averages USD 13 per straddle
  (0×/2× move `pnl_norm` by about ±0.0013); the funding the hedge ignores
  averages −0.0076 `pnl_norm`. A straddle lower bound below about 0.01
  would not survive funding plus a realistic quoted spread; the forward
  recorder comparison checks the proxy against real quotes.

## Decision rule (verbatim from the design spec)

> - **Hypotheses.** H0: mean VRP ≤ 0. H1: mean VRP > 0, a one-sided test.
> - **Sample.** The claim rests on the holdout only. The design period is
>   reported as in-sample.
> - **"Premium exists".** The one-sided 95% bootstrap CI lower bound on the
>   holdout is above 0.
> - **Effect size δ, pre-registered.** δ is 10% of the design-period mean
>   implied variance; for 50% vol that is about a 2.5 vol-point gap. The
>   design-period mean VRP is reported but is not the target.
> - **"No evidence".** The lower bound is at or below 0 and the holdout MDE,
>   computed on the design-period variance, is at or below δ.
> - **"Underpowered".** The lower bound is at or below 0 and the MDE is above
>   δ. The write-up then says two years cannot settle the
>   premium question, and the project stands on the surface-construction and
>   hedging-mechanics results.
> - **Secondary endpoint.** The same rule, applied to the straddle's mean
>   normalized net P&L, with δ = 10% of premium.
> - **Inference check, required before the holdout is unlocked.**
>   - Simulate AR-autocorrelated series with a known mean, about 330
>     overlapping daily observations matched to the design period's
>     autocorrelation.
>   - Report the empirical coverage of the one-sided bootstrap bound.
>   - If coverage is below 90%, the primary inference switches, as committed in
>     `PREREGISTRATION.md`, to a one-sided t-test on about 11 non-overlapping
>     30-day windows.
>

Applied with δ and the matched MDE above, the non-overlapping t lower
bound as primary, and the holdout only as the sample. If `decide()` cannot
be evaluated (a non-finite bound or MDE), the endpoint is reported as
"undetermined" with its reason.

### Headline hierarchy

The BTC primary (VRP) decision is the headline. The secondary (straddle)
decision is reported beside it and never replaces it: a straddle "premium"
with a primary "underpowered" is written as exactly that. No multiplicity
adjustment is made across the two endpoints; their joint false-premium
rate is up to about twice the per-endpoint size reported above. The ETH
`decision` fields, the hedge/cost grid, the DVOL terciles and the forward
period are descriptive: no row there is called a "premium" or
"significant", and their bootstrap bounds come from a method that failed
the coverage check (0.859).

### Unlock order and re-runs

The holdout is unlocked only after this file and the ETH design outputs
are committed. The first complete `run_holdout.py` run per currency is the
result; its `summary.json` records the git head and the sha256 of every
frozen design file. Any re-run after unlock is listed in RESULTS.md with
its reason, any code diff, and both results.

## Holdout outputs to be produced

`scripts/run_holdout.py --currency BTC` (then `--currency ETH`, descriptive)
writes `results/holdout/` and `summary.json`:

1. Primary: the non-overlapping windows used (m), their mean and sd, the
   t lower bound, δ, matched MDE, `decide()`. The decision's point estimate
   is the mean of the m windows; the daily mean over all holdout starts is
   descriptive. Secondary, labelled: the size-corrected lower bound, the
   bootstrap bound and HAC t.
2. Secondary: straddle mean `pnl_norm` (24 h rule, 1×), its lower bound,
   `decide()`; the variance premium matched to the straddle's own tenor.
3. Entry-gap report (model fill vs nearest trade within ±1 h).
4. Descriptive grid, raw intervals, no multiplicity adjustment: all six
   hedge rules, 0× and 2× costs, 5-tick slippage, DVOL-tercile split with
   the frozen cuts, HAR-RV vs implied variance under QLIKE, P&L
   attribution sums, funding cost the hedge ignores. (The surface model
   comparison is design-period only: `models_summary.csv`.)
5. ETH versions of 1–4, descriptive only.
6. Forward period (starts after 2026-11-13): complete windows only, plus
   the book recorder's quote-versus-proxy comparison, descriptive with n.

## Deviations from the spec and plan, stated before unlocking

1. **φ in the coverage simulation is calibrated, not the raw lag-1.** The
   spec says "matched to the design period's autocorrelation". Rolling
   30-day means of an AR(1) daily process already carry most of that
   autocorrelation, so plugging the raw lag-1 (0.965) in as φ double-counts
   it. φ is chosen so the simulated series' mean *sample* lag-1 matches the
   design's. The raw-φ coverage (0.80) is also reported; both are below
   0.90, so the switch to the t-test does not depend on this choice.
2. **Method-matched MDE.** The spec's MDE is "computed on the
   design-period variance" without naming the method. It is computed for
   the method that is actually primary (the non-overlapping t-test), as
   above. The HAC/normal MDE is reported alongside. The matched MDE and
   the size/power simulation (`scripts/prereg_power.py`) were added after
   the design outputs existed, from design outputs only. For BTC no
   reachable decision depends on them: both MDEs exceed δ on both
   endpoints. For ETH (descriptive only) the straddle's HAC MDE 0.0846 is
   below δ = 0.10, so the literal spec MDE could read "no evidence" where
   the matched MDE reads "underpowered"; both are reported.
3. **95% exclusion rule** in configuration and hedge-rule selection
   (configurations or rules scored on < 95% of the best one's hours or
   starts are excluded), added so a configuration cannot win by failing on
   hard hours. None was excluded.
4. **Design runs.** BTC design outputs come from one full run
   (2026-12-19 05:59–07:45 UTC, `results/design/logs/run_design_btc.log`)
   of code whose hash (`code_sha256` f937df2f…, over `src/`,
   `scripts/run_design.py` and `configs/candidates.yaml`;
   `results/design/logs/cache_manifest_btc.json`) equals that of the
   committed code. It is the only design run on real data (remote job
   list); all other runs were test-suite smoke runs on synthetic data.
5. **Straddle coverage.** 156 of 330 design starts have no 21–35-day
   expiry (see above). This is a property of Deribit's listing calendar,
   not a data gap; the rule is unchanged, and the secondary endpoint rests
   on the starts that have one.

## ETH (descriptive only)

ETH runs through the same pipeline with its own design-period choices
(`results/design/eth/`, run 2026-12-19 07:49–09:10 UTC, same code hash
f937df2f…; `results/design/logs/run_design_eth.log`). Its `decide()`
fields are reported but are not a claim, and are not part of the
headline.

- `SnapshotCfg`: `window_h = 1`, `weight_cap = 5`, `direction_aware =
  true` (median OOS IV RMSE 2.32 vol points).
- Hedge rule: band 0.05 (every rule loses on design: medians −0.109 to
  −0.143).
- DVOL gate: median |gap| 2.15 vol points, passed. Tercile cuts 67.77 and
  71.07.
- δ: VRP 0.0519 (10% of design mean IV² 0.519); straddle 0.10.
- Coverage of the bootstrap bound 0.868 (raw-φ 0.82) → non-overlapping t,
  as for BTC. Matched MDE: VRP 0.155 (m = 10, finite share 279/330);
  straddle 0.282 (m = 12). Size of the nominal bound under ETH's design
  skew: 6.8% (VRP), 9.3% (straddle); size-corrected critical values 2.09
  and 2.17.
- In-sample: VRP daily mean −0.062, window mean −0.081, lower bound −0.200
  (all 30 offsets negative); straddle window mean −0.214, lower bound
  −0.405 (all 20 usable offsets negative). ETH implied variance was below
  realized on the design period.
- ETH VRP's lag-30 autocorrelation is 0.18 (BTC 0.03), so its 30-day
  windows are less independent than BTC's; the t bound is less reliable
  for ETH.

