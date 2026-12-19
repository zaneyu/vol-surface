# vol-surface

Deribit BTC/ETH option volatility surfaces fitted to two years of trade
prints, and a pre-registered test of the variance risk premium.

**Headline:** the test is **underpowered**. On a retrospective, guarded BTC
holdout (window starts 2025-12-01 to 2026-11-13), the one-sided 95% lower
bound on the mean 30-day variance risk premium is −0.083 in variance units,
against a minimum detectable effect of 0.077 and a pre-registered δ of
0.024. A delta-hedged short ATM straddle gives the same answer. Two years of
Deribit history (about 22 independent 30-day windows) cannot settle the
premium question. See [RESULTS.md](RESULTS.md) for the full results and
limitations, and [PREREGISTRATION.md](PREREGISTRATION.md) for what was
frozen before the holdout was unlocked.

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
  contracts. They use six hedge rules, cost sensitivity, and a
  Greek-by-Greek P&L attribution (delta, gamma, theta, vega, vanna, volga,
  carry, residual).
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
