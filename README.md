# vol-surface

Deribit BTC/ETH option volatility surfaces fitted to two years of trade
prints, and a pre-registered test of the variance risk premium.

**Question.** The variance risk premium here is 30-day implied variance minus the variance then realized. Positive
means that options priced in more variance than happened, so a seller of variance was paid for bearing the risk.

**Finding.** On the BTC holdout (window starts 2025-12-01 to 2026-11-13) the premium is **about zero**: -0.002 in
variance units, the mean of 10 non-overlapping windows. The one-sided 95% bounds are -0.083 below and +0.080 above.
So the data show no premium in either direction, and they do not show that it is zero: a premium of up to about 0.08
(about 7 vol points at 50% vol), or a loss of similar size, is still possible. Averaged over all 315 daily starts it was
-0.024 (design period: +0.015).

![BTC implied and realized variance, and their difference, by daily start](figures/vrp_timeseries.png)

The pre-registered label is **underpowered**: the minimum detectable effect (0.077) is larger than the pre-registered δ
(0.024). A delta-hedged short ATM straddle gets the same label. It lost 0.250 of its premium on average over the 12
non-overlapping starts the test uses, and 0.087 over all 185 straddles (most of it from a pricing flaw, below). Two
years of Deribit history (about 22 independent 30-day windows) cannot settle the question. The holdout is
retrospective: guarded, not blind. See
[RESULTS.md](RESULTS.md) for the full results and limitations, and [PREREGISTRATION.md](PREREGISTRATION.md) for what
was frozen before the holdout was unlocked.

**Known flaw, found after the holdout.** The surface holds total variance flat past the last fitted expiry, so implied
vol is too low there. Nine of the 185 BTC straddles, two of them among the 12, were sold below 75% of DVOL because of it.
Without those nine the mean goes from -0.250 to -0.032 on the non-overlapping starts and from -0.087 to +0.001 over all
starts. The label stays underpowered, and the variance premium above is not affected. This check is post hoc: the
pre-registered results are unchanged and the code is not fixed. ETH is hit harder (36 of 176). See "Flaw found after the
holdout: flat theta" in [RESULTS.md](RESULTS.md); `python scripts/check_flat_theta.py` reproduces the numbers.

What the project contains:
- **Surface construction.**
  - SVI, SSVI, SABR and spline fits to Deribit trade prints. Only SSVI is
    fitted hourly; the four-model comparison ran at 08:00 on 330 design
    days, out of sample on the next hour's prints, with butterfly/calendar
    arbitrage checks.
  - A trade-window and weighting configuration selected on rolling monthly
    origins.
  - Forwards from futures, put-call parity or the perp basis.
- **30-day implied variance**, built like the VIX from the SSVI surface. It
  is checked against Deribit's DVOL: median gap +1.3 vol points.
- **Delta-hedged short straddles** priced in coin on Deribit's inverse
  contracts, with six hedge rules and cost sensitivity. A Greek-by-Greek
  P&L split is computed too, but on the holdout it does not explain the P&L:
  large terms cancel and the unexplained residual is larger than the result
  (see RESULTS.md).
- **Holdout discipline.**
  - The loader refuses holdout reads until `HOLDOUT_UNLOCK` exists, and CI
    checks that the unlock was committed after the pre-registration.
  - The inference method was chosen by a coverage simulation, and the MDE
    is matched to that method.
  - Every re-run is disclosed.

## Running

Python 3.13 locally (3.12 works with `PYTHONPATH=src`). Data comes from
Deribit's public API and is stored under `$VOLSURFACE_DATA`.

```bash
pip install -e ".[dev,viz]"
python -m volsurface.download run --start 2024-11-20 --end 2026-12-18   # option trades, candles, DVOL, funding, delivery
python -m volsurface.download finalize                    # manifests + trade_seq gap report
python scripts/check_candles.py                           # every USDC/perp candle file has 1440 rows; exits nonzero otherwise
python scripts/run_design.py --currency BTC --processes 4 # design period: selection, power, inference
python scripts/prereg_power.py --currency BTC             # method-matched MDE, size under skew
python scripts/unlock_holdout.py                          # skip on a re-run: the unlock is already committed (HOLDOUT_UNLOCK)
python scripts/run_holdout.py --currency BTC --processes 4
python scripts/make_figures.py --currency BTC
# ETH (descriptive only)
python scripts/run_design.py --currency ETH --processes 4
python scripts/prereg_power.py --currency ETH
python scripts/run_holdout.py --currency ETH --processes 4
python scripts/make_figures.py --currency ETH
pytest && ruff check src tests scripts
```

Runtime on 4 cores: the design run takes about 1 h 45 min per currency and the
holdout run about 35 min. `--clear-cache` deletes the hourly cache and the
outputs downstream of it, but keeps the select, models and fwdsens CSVs.

The design cache is keyed on the code hash (`code_sha256` over `src/`,
`scripts/run_design.py` and `configs/candidates.yaml`), not on the git HEAD.
The `main()` docstring in `run_design.py` mentions matching the git HEAD; that
is out of date, and the file is not edited because it is hash-locked.

`scripts/record_books.py` runs as a service and snapshots Deribit option
books every 5 minutes. Its data validates the spread proxy in the forward
period.

## Layout

- `src/volsurface/`: pricing (`black76`), forwards, SVI/SSVI/SABR/spline,
  hourly snapshots, the VIX-style variance (`mfiv`), realized variance and
  HAR, statistics, the ledger, attribution, straddles, costs and periods.
- `scripts/`: the design, holdout, figure, download and unlock pipelines.
- `results/design/`, `results/holdout/`: committed outputs and run logs.
- `figures/`: the figures used in `RESULTS.md`.
