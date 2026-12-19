# vol-surface Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A public, test-covered research repo that measures the BTC 30-day
variance risk premium and a delta-hedged short-straddle P&L on Deribit data,
using arbitrage-checked SVI/SSVI surfaces, with a guarded retrospective
holdout. Its results are written up on the personal site.

**Architecture:** This is a `volsurface` Python package in src layout. There
are three layers, each feeding the next:
- **Pure numerics, unit-tested on planted data:** pricing, surfaces, variance,
  statistics and the ledger.
- **Data:** download, parquet store and the holdout lock.
- **Run scripts:** design-period selection, then the single holdout run.

Heavy downloads and fits run on remote-box (`rbox`); the Mac runs tests.

**Tech Stack:** Python 3.13, numpy, scipy, pandas, pyarrow, requests,
matplotlib (extra), pytest, ruff, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-18-vol-surface-design.md`
(revision 4). Executors read the spec and this plan together. The spec wins
on any conflict.

## Global Constraints

- Python `>=3.13`. pytest `filterwarnings = ["error"]`. ruff line-length 120.
  CI runs on ubuntu-latest with Python 3.13.
- Time is calendar time: `T` in years = seconds / (365·86400). Annualize
  variance ×365/days. Everything is in UTC.
- Daily window start is **08:00 UTC**.
- Split dates, from `volsurface.periods`:

  | Constant | Value |
  |---|---|
  | `DESIGN_START` | 2024-12-01 |
  | `DESIGN_LAST_START` | 2025-10-26 |
  | `DESIGN_OUTCOME_END` | 2025-11-30 23:59:59 |
  | `HOLDOUT_START` | 2025-12-01 |
  | `HOLDOUT_LAST_START` | 2026-11-13 |
  | `MAX_OUTCOME_DAYS` | 35 |
- **Pricing:** Black-76 on the forward with r = 0. The coin premium is
  `C_USD/F` and the USD premium is `coin×F`. Greeks are sticky-strike.
- **Contract specs:** checked 2026-12-18 via `get_instrument`. Record these in
  `configs/contracts.yaml`:
  - BTC-PERPETUAL: tick 0.5 USD, contract 10 USD, taker 0.00035.
  - ETH-PERPETUAL: tick 0.05, contract 1 USD, taker 0.00035.
  - Options: taker 0.0003 of underlying per contract, tick 0.0001 coin.
- **Pre-registered numbers:**

  | Item | Value |
  |---|---|
  | Bootstrap expected block | 30 days |
  | Test | one-sided 95% |
  | Coverage threshold | 90% |
  | δ for VRP | 0.10 × mean design IV² |
  | δ for straddle | 0.10 × premium |
  | DVOL investigate threshold | 3 vol points |
  | Forward tolerance | 0.5% of F |
  | Parity pairs | ≤ 60 s apart, same taker side, ≥ 3 pairs |
  | Filters | \|k\| ≤ 3σ_ATM√T; ≥ 5 strikes with both sides of F; T ≥ 2 days |
  | MFIV grid | ±4σ_ATM√T, 201 points; sensitivity ±3, ±5 |
  | Straddle expiry | first with 21 ≤ T ≤ 35 days |
  | Hedge half-spread | 1 tick, sensitivity 5 ticks |
  | Cost multipliers | 0×, 1× (primary), 2× |
- **Copy rules (RESULTS.md, site, résumé).** Every figure keeps its
  qualifiers:
  - "BTC";
  - "about two years";
  - "about 22 independent 30-day windows";
  - "retrospective holdout";
  - "1× estimated spread";
  - "model-price backtest".
- **Commits.** No Claude or Co-Authored-By trailer (user rule). Pushing
  waits for the user's go-ahead.

## Non-goals added in planning

- Perp funding on the hedge is excluded from P&L, because the hedge is
  marked at spot. Its size is reported descriptively in Task 16 and named in
  the `RESULTS.md` Limitations.

## Review Focus

1. **An hour or expiry with too few trades.** It is not fitted, it is counted
   in coverage, and it never yields NaNs that propagate silently into
   endpoints.
2. **A day where no two expiries bracket 30 days, or no straddle expiry fits
   21–35 days.** The day is recorded missing with a reason, not dropped
   silently and not filled.
3. **API gaps.** HTTP 429 or 5xx, an empty page mid-day, or a page of 1,000
   trades sharing one timestamp. The downloader retries with backoff and
   never loops forever or skips trades.
4. **Trade-record quirks.** Option prints with `iv` = 0, a price below
   intrinsic, or `block_trade_id` / `combo_id` present. These are excluded
   from fits with a counted reason, not passed into the IV solver.
5. **A holdout read via any path.** This covers direct parquet glob, cached
   results and plotting scripts. Every reader goes through
   `store.load_*`, which enforces the lock.

Each item's test is added to the owning task below and marked *(RF1)*–*(RF5)*.

---

## File structure

```
pyproject.toml  README.md  PREREGISTRATION.md  RESULTS.md  data_manifest_{design,gap,holdout,forward}.json
configs/contracts.yaml  configs/fees.yaml  configs/candidates.yaml
src/volsurface/
  periods.py      # split constants + HoldoutLocked + check_access()
  instruments.py  # parse "BTC-27DEC24-100000-C"
  black76.py      # inverse pricing, greeks, IV inversion
  deribit.py      # HTTP client: retry/backoff, rate limit
  download.py     # paginated trades, candles, DVOL, delivery prices → parquet + manifest
  store.py        # the ONLY reader of parquet; enforces the lock
  forward.py      # dated future / parity / basis interpolation
  svi.py          # raw SVI fit + Durrleman g(k) + calendar check
  ssvi.py         # constrained SSVI fit
  sabr.py  spline.py
  snapshot.py     # hourly filters, weights, fits, OOS scoring, coverage
  costs.py        # fees, spread-proxy buckets, hedge slippage
  mfiv.py         # VIX-construction 30d variance + truncation share
  realized.py     # 5-min RV, HAR-RV, QLIKE
  stats.py        # stationary bootstrap, HAC, MDE, coverage sim, decision rule
  ledger.py       # coin-margined position ledger + hedge delta
  attribution.py  # gamma/theta/vega/residual per step
  straddle.py     # selection, fill, hedge rules, settlement, normalized P&L
scripts/  record_books.py  unlock_holdout.py  check_unlock_order.py  run_design.py  run_holdout.py  make_figures.py
deploy/record-books.service
tests/   one test_<module>.py per module + conftest.py
.github/workflows/ci.yml
hedge/ledger.md
```

---

### Task 1: Scaffold, periods, holdout lock

**Files:**
- Create: `pyproject.toml`, `README.md` (stub), `.github/workflows/ci.yml`
- Create: `src/volsurface/__init__.py`, `src/volsurface/periods.py`
- Create: `scripts/unlock_holdout.py`, `scripts/check_unlock_order.py`
- Create: `tests/conftest.py`, `tests/test_periods.py`

**Interfaces:**
- Produces:
  - `periods.DESIGN_START`, `DESIGN_LAST_START`, `DESIGN_OUTCOME_END`,
    `HOLDOUT_START` and `HOLDOUT_LAST_START`, all `pd.Timestamp` with
    tz=UTC, plus `MAX_OUTCOME_DAYS: int = 35`.
  - `class HoldoutLocked(RuntimeError)`.
  - `periods.is_unlocked(root: Path | None = None) -> bool`, which is true
    only if `HOLDOUT_UNLOCK` exists at the repo root.
  - `periods.check_access(start: pd.Timestamp, outcome_end: pd.Timestamp) -> None`.
    It raises `HoldoutLocked` if locked and either `start >= HOLDOUT_START`
    or `outcome_end > DESIGN_OUTCOME_END`.
  - `periods.split_of(start) -> Literal["design","gap","holdout","forward"]`.
    It compares on the UTC **date** of `start`, so a bare day and 08:00 on
    that day give the same split. Last-start constants are dates at 00:00
    UTC, and the comparison is `start.normalize() <= DESIGN_LAST_START`.
- **Dependencies.** pyproject mirrors market-gnn: core deps are numpy,
  pandas, scipy, pyarrow, requests and pyyaml; extras are
  `viz = [matplotlib]` and `dev = [pytest, ruff]`;
  `pythonpath = ["src"]`.

- [ ] **Step 1: Write failing tests** in `tests/test_periods.py`:
```python
def test_design_edge_runs_for_35_day_outcome(locked):
    s = pd.Timestamp("2025-10-26 08:00", tz="UTC")
    check_access(s, s + pd.Timedelta(days=35))          # ends 2025-11-30 08:00 → allowed

def test_holdout_start_raises_when_locked(locked):
    s = pd.Timestamp("2025-12-01 08:00", tz="UTC")
    with pytest.raises(HoldoutLocked): check_access(s, s + pd.Timedelta(days=30))

def test_outcome_after_design_end_raises_when_locked(locked):
    s = pd.Timestamp("2025-10-26 08:00", tz="UTC")
    with pytest.raises(HoldoutLocked): check_access(s, pd.Timestamp("2025-12-01", tz="UTC"))

def test_unlock_allows(unlocked): check_access(pd.Timestamp("2026-06-01", tz="UTC"), pd.Timestamp("2026-07-06", tz="UTC"))

@pytest.mark.parametrize("d,exp", [("2025-10-26","design"),("2025-10-27","gap"),("2025-11-30","gap"),
                                   ("2025-12-01","holdout"),("2026-11-13","holdout"),("2026-11-14","forward")])
def test_split_of(d, exp): assert split_of(pd.Timestamp(d+" 08:00", tz="UTC")) == exp
```
  The `locked` and `unlocked` fixtures in `conftest.py` monkeypatch the repo
  root to a `tmp_path` that does or doesn't contain `HOLDOUT_UNLOCK`.
- [ ] **Step 2:** Run `pytest tests/test_periods.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement `periods.py`.**
- [ ] **Step 4: Implement `scripts/unlock_holdout.py`.**
  - It refuses if `PREREGISTRATION.md` is uncommitted or modified
    (`git status --porcelain PREREGISTRATION.md` must be empty, and
    `git log -1 --format=%H -- PREREGISTRATION.md` must be non-empty).
  - It then writes `HOLDOUT_UNLOCK` containing that hash and a UTC
    timestamp.
- [ ] **Step 5: Implement `scripts/check_unlock_order.py`.** Let H be the prereg hash recorded inside `HOLDOUT_UNLOCK`. The script
  exits 1 if `HOLDOUT_UNLOCK` is tracked and either of these holds:
  - H is not a strict ancestor of the commit that first added
    `HOLDOUT_UNLOCK`;
  - H differs from `git log -1 --format=%H <unlock_commit>^ -- PREREGISTRATION.md`,
    the last prereg commit before the unlock.
  Later typo fixes to the prereg file therefore don't break CI. Add a test
  with a temporary git repo covering four cases: same commit → 1, unlock
  first → 1, correct order → 0, prereg edited after unlock → 0, and prereg
  edited (twice) before unlock → 0.
- [ ] **Step 6: Write `ci.yml`.** Use `actions/checkout@v4` with
  `fetch-depth: 0` and Python 3.13 and run
  `pip install -e ".[dev]"`, then `ruff check src tests scripts`, then
  `pytest -q`, then `python scripts/check_unlock_order.py`.
- [ ] **Step 7:** Run `pytest -q && ruff check src tests scripts`. Expected:
  all pass.
- [ ] **Step 8: Commit** with the message "Scaffold package, split dates and holdout lock".

### Task 2: Live book recorder on remote-box (start early: forward data begins 2026-12-19)

**Files:**
- Create: `scripts/record_books.py`, `deploy/record-books.service`, `tests/test_record_books.py`

**Interfaces:**
- Produces: on remote-box,
  `~/vol-surface-data/forward/books/{currency}/{YYYY-MM-DD}.jsonl.gz`.
  - One line per 5-minute snapshot:
    `{"ts": ms, "options": [book_summary rows], "perp": ticker, "futures": [ticker per live dated future]}`.
  - Row fields are kept verbatim: `bid_price`, `ask_price`, `mark_iv`,
    `mark_price`, `underlying_price`, `interest_rate`, `open_interest`.
  - The perp and futures rows come from `public/ticker` (`best_bid_price`,
    `best_ask_price`, `best_bid_amount`, `best_ask_amount`).

- [ ] **Step 1: Write a failing test** for
  `snapshot_line(book_rows, perp, futures, ts) -> str`. The output must
  round-trip through JSON and keep `bid_price` and `ask_price` exact.
- [ ] **Step 2: Implement `record_books.py`.**
  - It loops every 300 s, aligned to the 5-minute wall-clock boundary.
  - It is standalone, with its own small retry loop, because it is copied
    alone to remote-box and must not import `volsurface`.
  - It covers BTC and ETH, using `get_book_summary_by_currency(kind=option)`,
    `ticker` for `{C}-PERPETUAL`, and `ticker` for every dated future from
    `get_instruments(kind=future)` with
    `settlement_period != "perpetual"`. The live enum values were checked on
    2026-12-18: `perpetual`, `day`, `week` and `month`. There is no
    `quarter`.
  - It appends to the day file. On error it logs, sleeps 30 s and continues;
    it never exits on an API error.
- [ ] **Step 3:** Run `pytest tests/test_record_books.py -v`. Expected: PASS.
- [ ] **Step 4: Deploy to remote-box** with the `remote-box` skill or the
  `rbox` toolbelt:
  - copy the script;
  - install the systemd user unit `record-books.service` with
    `Restart=always`;
  - `systemctl --user enable --now record-books`.
  To verify, run `rbox run 'ls -la ~/vol-surface-data/forward/books/BTC/'`
  after 10 minutes. Expected: today's file exists, with 2 or more lines.
- [ ] **Step 5: Commit** with the message "Forward book recorder for remote-box".

### Task 3: Instruments and inverse Black-76

**Files:**
- Create: `src/volsurface/instruments.py`, `src/volsurface/black76.py`, `tests/test_instruments.py`, `tests/test_black76.py`

**Interfaces:**
- Produces:
  - `instruments.parse(name: str) -> Instrument`. `Instrument` is a frozen
    dataclass with `currency: str`, `expiry: pd.Timestamp`, `strike: float`
    and `kind: Literal["C","P"]`. Deribit options expire at 08:00 UTC.
  - `black76.price_usd(F, K, T, sigma, kind) -> float | ndarray`, which is
    vectorized.
  - `black76.price_coin(F, K, T, sigma, kind)`, which is `price_usd / F`.
  - `black76.greeks_usd(F, K, T, sigma, kind) -> dict[str, ndarray]` with
    keys `delta`, `gamma`, `vega` and `theta`. They are per year and are
    derivatives in F.
  - `black76.implied_vol(price_coin, F, K, T, kind) -> float`. It uses
    Brent's method on [1e-4, 10]. It returns NaN if the price is below
    intrinsic or above the upper bound *(RF4)*.

- [ ] **Step 1: Write failing tests:**
```python
def test_parse(): i = parse("BTC-27DEC24-100000-C"); assert (i.strike, i.kind, i.expiry) == (100000.0, "C", pd.Timestamp("2024-12-27 08:00", tz="UTC"))
def test_parse_decimal_strike(): assert parse("ETH-5JAN25-3250-P").expiry.day == 5
def test_atm_hand_value(): assert price_usd(100, 100, 1.0, 0.2, "C") == pytest.approx(7.965567455405804, rel=1e-9)
def test_put_call_parity(): F,K,T,s = 95_000, 100_000, 0.1, 0.55; assert price_usd(F,K,T,s,"C") - price_usd(F,K,T,s,"P") == pytest.approx(F-K, abs=1e-6)
def test_coin_is_usd_over_F(): assert price_coin(95e3,1e5,.1,.55,"C") == pytest.approx(price_usd(95e3,1e5,.1,.55,"C")/95e3)
@pytest.mark.parametrize("K,s", [(9.5e4,0.05),(9e4,0.5),(8e4,2.0)])   # OTM puts (K<F): price is all time value
def test_iv_round_trip(K,s): assert implied_vol(price_coin(1e5,K,.08,s,"P"), 1e5,K,.08,"P") == pytest.approx(s, abs=1e-7)
def test_iv_below_intrinsic_is_nan(): assert np.isnan(implied_vol(0.0, 1e5, 9e4, .1, "C"))   # RF4
def test_greeks_match_finite_differences(): ...   # bump F by 1e-4·F, sigma by 1e-5, T by 1e-6; rel tol 1e-4
```
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3: Implement** both modules.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5: Commit** with the message "Instrument parsing and inverse Black-76".

### Task 4: Deribit client, downloader, store

**Files:**
- Create: `src/volsurface/deribit.py`, `src/volsurface/download.py`, `src/volsurface/store.py`, `configs/contracts.yaml`
- Test: `tests/test_download.py`, `tests/test_store.py`

**Interfaces:**
- Consumes: `periods.check_access` and `split_of`; `instruments.parse`.
- Produces:
  - `deribit.get(base: str, method: str, **params) -> dict`. It retries
    429/5xx and connection errors with exponential backoff (1, 2, 4, 8, 16,
    then 32 s, at most 8 tries, then it raises). It is rate-limited to
    5 req/s. *(RF3)*
  - `download.paginate_trades(fetch: Callable[[int,int], dict], start_ms, end_ms) -> Iterator[dict]`.
    - It advances `start_timestamp` to the last trade's timestamp, not +1,
      deduplicates by `trade_id`, and stops when `has_more` is false and the
      page is exhausted.
    - If a full page of 1,000 shares one timestamp, it re-queries that
      millisecond with `get_last_trades_by_currency_and_time` sorted by
      `trade_seq`, or splits per instrument, and raises if it still cannot
      make progress. *(RF3)*
  - `download.find_seq_gaps(trades: pd.DataFrame) -> pd.DataFrame` gives
    instrument, missing-seq ranges and a count.
  - `download.run(currency, kind, day: date, out_root: Path)` writes
    `{out_root}/{split}/trades/{currency}/{kind}/{day}.parquet`. Here `split`
    is `split_of` the day, with forward and gap folded into their own
    partitions.
    - The columns are the API fields, plus `block_trade_id` and `combo_id`
      (nullable), plus the parsed `expiry`, `strike` and `opt_kind`.
    - The same layout is used for `candles/{instrument}/{day}.parquet` at
      1-minute resolution (instruments: the perp, `{C}_USDC`, and every dated future (day, week, month) alive that day), `dvol/{currency}/{day}.parquet`
      hourly, and `delivery/{currency}/{day}.parquet`. Every split (design, gap,
    holdout, forward) gets its own manifest.
  - `download.write_manifest(root: Path, split: str) -> Path` writes
    `data_manifest_{split}.json` with `{relpath: sha256}`.
  - The store is the only reader:
    - `store.load_trades(currency, start, end, outcome_end=None) -> pd.DataFrame`;
    - `store.load_candles(instrument, start, end)`;
        - `store.load_dvol(currency, start, end)`;
    - `store.load_funding(currency, start, end)`, from
      `get_funding_rate_history` stored as `funding/{currency}/{day}.parquet`
      and downloaded in `download.run`;
    - `store.load_delivery(currency, start, end)`, filtered by delivery date
      and partitioned by split like everything else.
    Every loader calls `check_access(start, outcome_end or end)` first. *(RF5)*

- [ ] **Step 1: Write failing tests**, using a fake `fetch` that serves
  canned pages.
  - `test_paginate_dedupes_boundary_trade`: the last trade of page 1 repeats
    as the first of page 2. Expected: yielded once.
  - `test_paginate_handles_same_ms_full_page` *(RF3)*: 1,000 trades at one
    ms, then more. Expected: all yielded, no infinite loop (assert the call
    count is below 10).
  - `test_find_seq_gaps`: seqs 1, 2, 3, 5, 6 give one gap (4) for that
    instrument.
  - `test_get_retries_then_raises` *(RF3)*: a `requests` mock returns 429
    nine times. Expected: `RuntimeError` after 8 tries, with `time.sleep`
    monkeypatched.
  - `test_manifest_detects_change`: write, modify a byte, recompute.
    Expected: the hash differs.
  - `test_store_refuses_holdout_path_when_locked` *(RF5)*:
    `load_trades("BTC", 2025-12-02, 2025-12-03)` raises `HoldoutLocked`.
  - `test_store_allows_design_outcome_read_to_nov30`.
  - `test_load_delivery_refuses_holdout_dates_when_locked` *(RF5)*.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3: Implement** the three modules.
  - The bases are `https://history.deribit.com/api/v2/public` for trades and
    `https://www.deribit.com/api/v2/public` for candles
    (`get_tradingview_chart_data`, resolution 1), DVOL
    (`get_volatility_index_data`, resolution 3600) and delivery prices
    (`get_delivery_prices`, paged by `offset`).
  - Write `configs/contracts.yaml` with the Global Constraints values.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5: Run the full download on remote-box**, in the background via
  `rbox bg`. Cover 2024-11-20 to 2026-12-18 for BTC and ETH: option trades,
  perp and dated-futures trades for the forward fallback, candles, DVOL
  and delivery prices.
  - Then run `find_seq_gaps` over everything and write
    `results/data_gaps.csv`.
  - Then write all four manifests (design, gap, holdout, forward).
  - Expected: the job log ends with per-split trade counts. A gap count above
    0.1% of trades is investigated before continuing.
- [ ] **Step 6: Commit** the code, the manifests and `results/data_gaps.csv`.
  Data stays on remote-box and is gitignored; the manifests are committed.

### Task 5: Forward estimation

**Files:** Create `src/volsurface/forward.py`, `tests/test_forward.py`

**Interfaces:**
- Consumes: the `store` loaders and `black76`.
- Produces:
  - `forward.parity_forward(trades: pd.DataFrame, expiry, at: pd.Timestamp, window_s=60, min_pairs=3) -> float | None`.
    It uses the closed form for inverse options with r = 0: from
    F·(c − p) = F − K, F = K / (1 − c + p), where c and p are coin
    prices. There is no iteration and `index_price` is not used. It takes
    the median over pairs, using same taker side pairs only, and returns
    `None` if 1 − c + p ≤ 0.
  - `forward.forward_curve(at, future_px: dict[pd.Timestamp,float], perp_px: float, parity: dict[pd.Timestamp,float]) -> Callable[[pd.Timestamp], tuple[float, str]]`.
    It returns `(F, source)`, with source one of `"future"`, `"parity"` or
    `"interp"`. Interpolation uses the annualized log-basis, linear in T,
    with perp at T = 0, held flat beyond the last node.
  - `forward.curve_at(at: pd.Timestamp, currency: str) -> Callable`. This
    is the single builder of the hourly curve from the `store`: dated-future
    1-minute closes at `at` (any settlement period, matched to the option
    expiry by date), the perp close, and parity over trades in [at − 1h, at].
    Tasks 10, 15 and 16 all call this.
  - `forward.sensitivity(at, trades, cfg: SnapshotCfg, bump=0.01) -> pd.DataFrame`.
    It rebuilds the snapshot via `snapshot.build` with F scaled by
    1 ± bump. It gives the IV
    shift per expiry and moneyness bucket when F is bumped by ±1%, which is
    the spec's sensitivity table.
  - `forward.iv_field_discrepancy(trades, curve) -> pd.Series`. For each
    trade, it is the F that reproduces Deribit's `iv`, divided by our F,
    minus 1.

- [ ] **Step 1: Write failing tests.**
  - `test_parity_recovers_planted_forward`: synthetic C and P prints from
    Black-76 at F = 97,000, with ±2 s timestamps. Expected:
    `abs(F_hat/97000 - 1) < 1e-6`.
  - `test_parity_ignores_mixed_side_pairs`: buy-call with sell-put pairs
    only. Expected: `None`.
  - `test_parity_needs_three_pairs`.
  - `test_curve_prefers_future`, `test_curve_interp_linear_in_T`.
  - `test_curve_flat_beyond_last_node`: the basis at 2× the last T equals
    the basis at the last T.
  - `test_iv_field_discrepancy_zero_on_consistent_data`.
- [ ] **Step 2:** Run the tests. Expected: FAIL. **Step 3:** Implement.
  **Step 4:** Run the tests. Expected: PASS. **Step 5:** Commit with the
  message "Forward estimation".

### Task 6: Raw SVI and arbitrage checks

**Files:** Create `src/volsurface/svi.py`, `tests/test_svi.py`

**Interfaces:**
- Produces:
  - `svi.total_variance(k, a, b, rho, m, sigma) -> ndarray`.
  - `svi.fit(k: ndarray, w: ndarray, weights: ndarray) -> SVIParams`. This
    is a raw SVI fit with Zeliade quasi-explicit inner linear least squares
    over (a, d, c) and an outer Nelder-Mead over (m, σ). Raw SVI has no
    arbitrage constraint.
  - `svi.durrleman_g(k, w, w1, w2) -> ndarray`, using
    `g = (1 - k w'/(2w))² - (w')²/4 (1/w + 1/4) + w''/2`.
  - `svi.butterfly_violations(params, k_grid) -> int`, the number of grid
    points with g < -1e-10.
  - `svi.calendar_violations(w_by_expiry: dict[float, Callable], k_grid) -> int`,
    the number of points where w(T₂) < w(T₁) − 1e-10 for T₂ > T₁.

- [ ] **Step 1: Write failing tests.**
  - `test_fit_recovers_planted_svi`: params (0.04, 0.4, −0.4, 0.05, 0.2),
    with k in [−0.6, 0.6] at 25 points plus N(0, 1e-4) noise and seed 7.
    Expected: RMSE(w) < 2e-4, w(0) within 1% of planted, and ρ within 0.1.
    Raw SVI is poorly identified, so the individual parameters are not
    asserted.
  - `test_g_positive_for_flat_surface`.
  - `test_butterfly_flags_bad_params`: (a=−0.05, b=1.2, rho=−0.95, m=0,
    σ=0.05). Expected: violations > 0.
  - `test_calendar_flags_crossing_slices`.
- [ ] **Steps 2-5:** Run the tests (FAIL), implement, run the tests (PASS),
  commit with the message "Raw SVI with Durrleman and calendar checks".

### Task 7: Constrained SSVI

**Files:** Create `src/volsurface/ssvi.py`, `tests/test_ssvi.py`

**Interfaces:**
- Consumes: `svi.durrleman_g`, `svi.calendar_violations`.
- Produces:
  - `ssvi.total_variance(k, theta, rho, eta, gamma) -> ndarray` with the
    power-law φ(θ) = η/(θ^γ (1+θ)^{1-γ}).
  - `ssvi.fit(slices: list[Slice]) -> SSVIParams`. `Slice` has fields
    `T: float`, `k: ndarray`, `w: ndarray` and `weight: ndarray`.
  - `SSVIParams` has `theta: dict[float,float]` (ATM total variance per T),
    `rho`, `eta` and `gamma`, plus `w(k, T)`, which interpolates θ linearly
    in T between fitted expiries.
- **Constraints**, explicit in `scipy.optimize.minimize(method="SLSQP")`:
  - θ is non-decreasing across sorted T (differences ≥ 0);
  - η(1+|ρ|) ≤ 2 with γ ∈ (0, 0.5], which is Gatheral-Jacquier's
    sufficient no-butterfly condition for the power-law φ;
  - θφ(θ)(1+|ρ|) < 4 and θφ(θ)²(1+|ρ|) ≤ 4 at every fitted θ;
  - |ρ| < 1.
  Calendar safety comes from θ monotone together with ∂(θφ(θ))/∂θ ≥ 0,
  which holds for γ ≤ 0.5.

- [ ] **Step 1: Write failing tests.**
  - `test_recovers_planted_ssvi`: θ = {0.02: 0.004, 0.08: 0.018, 0.25: 0.06}
    and (ρ, η, γ) = (−0.3, 1.0, 0.4), with noise 1e-4. Expected: ρ, η and γ
    within 10%.
  - `test_fitted_surface_has_no_numeric_arbitrage`: zero violations on k in
    [−1.5, 1.5] at 301 points.
  - `test_checker_flags_hand_built_bad_ssvi`: ρ = −0.9, η = 3.0, γ = 0.5 and θ = 0.05. This was checked numerically on
    k ∈ [−1.5, 1.5] at 301 points: 44 points have g < −1e-10, and min g is
    about −0.457. Expected: violations ≥ 40.
  - `test_analytic_derivatives_match_finite_difference`: h = 1e-5, rel tol
    1e-4.
- [ ] **Steps 2-5:** Run the tests (FAIL), implement, run the tests (PASS),
  commit with the message "Constrained SSVI".

### Task 8: Baselines: SABR (β=1) and spline

**Files:** Create `src/volsurface/sabr.py`, `src/volsurface/spline.py`, `tests/test_baselines.py`

**Interfaces:**
- Produces:
  - `sabr.implied_vol(F, K, T, alpha, rho, nu) -> ndarray`, using the Hagan
    2002 expansion at β=1.
  - `sabr.fit(F, K, T, iv, vega) -> (alpha, rho, nu)`. The objective is
    Σvega·(iv_model−iv)².
  - `spline.fit(k, w, weights) -> Callable`. It wraps
    `scipy.interpolate.make_smoothing_spline` with `lam` from GCV (`lam=None`).
- **Tests:**
  - `test_sabr_recovers_planted` (α=0.6, ρ=−0.2, ν=1.5): params within 5%.
  - `test_sabr_atm_limit`: at K=F the IV is α·(1+(ρνα/4+(2−3ρ²)ν²/24)T).
  - `test_spline_interpolates_smooth_data`: RMSE below 1e-5 on a quadratic
    in k.
- [ ] **Steps:** Tests (FAIL), implement, tests (PASS), commit with the
  message "SABR and spline baselines".

### Task 9: Costs and fees

**Files:** Create `src/volsurface/costs.py`, `configs/fees.yaml`, `tests/test_costs.py`

**Interfaces:**
- Produces:
  - `costs.option_fee_coin(amount, price_coin, date) -> float`, which is
    `min(rate·amount, 0.125·price_coin·amount)`. The rate comes from the
    `fees.yaml` entry in force on `date`.
  - `costs.delivery_fee_coin(amount, settlement_value_coin, date)`.
  - `costs.perp_fee_usd(notional_usd, date)`.
  - `costs.hedge_slippage_usd(contracts, currency, price, ticks=1)`, which
    is `ticks·tick_size·|contracts|·contract_size/price`. That is already
    USD.
  - `costs.proxy_lookup(proxy_df, k, sigma_atm, T) -> float`. It gives the
    coin proxy for that bucket, or the pooled median when the bucket has
    fewer than 30 trades. Task 15 calls this, not the DataFrame directly.
  - `costs.spread_proxy(trades: pd.DataFrame, forward, buckets) -> pd.DataFrame`.
    It gives the median of `(price − mark_price)·side` per (moneyness
    bucket, tenor bucket), in coin and as a fraction of mark, with n per
    bucket. Blocks and combos are excluded.
  - `costs.BUCKETS`, with moneyness edges in |k|/(σ√T) = [0, .5, 1, 2, 3]
    and tenor edges in days = [2, 7, 21, 35, 90, 400].
- **`configs/fees.yaml`.** A list of `{effective_from, option_taker, option_cap,
  delivery_rate, delivery_cap, perp_taker, source_url, checked}`.
  - Fill it from Deribit's fees page, scraped with `mcp__firecrawl__firecrawl_scrape`
    on `https://www.deribit.com/kb/fees`, plus the 2026-12-18
    `get_instrument` values.
  - If the page or the Wayback archive shows a change inside 2024-12 to
    2026-12, add one dated entry per regime.
  - Never invent a rate: if the delivery fee can't be confirmed, record
    `null` and make `delivery_fee_coin` raise until it is filled.
- **Tests:**
  - `test_option_fee_capped`: an option priced at 0.001 coin with rate
    0.0003 gives the fee 0.000125 per contract.
  - `test_option_fee_uncapped`: at 0.05 coin, 0.0003.
  - `test_fee_regime_by_date`: two regimes; the date picks the right one.
  - `test_spread_proxy_sign`: a buy above mark plus a sell below mark gives a
    positive proxy.
  - `test_spread_proxy_excludes_block_and_combo` *(RF4)*.
- [ ] **Steps:** Tests (FAIL), implement, tests (PASS), commit with the
  message "Fee schedule and spread proxy".

### Task 10: Hourly snapshots, filters, OOS scoring

**Files:** Create `src/volsurface/snapshot.py`, `configs/candidates.yaml`, `tests/test_snapshot.py`

**Interfaces:**
- Consumes: `store`, `forward`, `black76.implied_vol`, `svi`, `ssvi`, `sabr`,
  `spline` and `costs.spread_proxy`.
- Produces:
  - `snapshot.clean(trades) -> (kept: DataFrame, dropped: Counter[str])`.
    Reasons are `block`, `combo`, `iv_nan` (NaN from implied_vol, including
    `iv`=0 or below intrinsic) and `T_lt_2d`. *(RF4)*
  - `snapshot.build(at: pd.Timestamp, trades, curve, cfg: SnapshotCfg, proxy) -> Snapshot`.
    - `SnapshotCfg` has `window_h: int`, `weight_cap: float` and
      `direction_aware: bool`. Its candidates live in
      `configs/candidates.yaml`: window_h ∈ {1, 3, 6}, weight_cap ∈ {5, 20}
      and direction_aware ∈ {True, False}.
    - `Snapshot` has `slices: list[Slice]`, `fits: dict[str, object]` (keys
      `svi`, `ssvi`, `sabr`, `spline`), `coverage: dict` (expiries
      seen/kept, strikes kept, `one_sided_adjusted` count and drop reasons),
      and `forward_source: dict[expiry, str]`.
    - It applies the spec filters. A failing expiry is recorded with a reason
      and never raises *(RF1)*. If no expiry passes, `fits` is empty and
      `coverage["usable"]` is False.
  - `snapshot.score_oos(snap_t, trades_next, curve_next) -> dict[str, float]`.
    It gives the IV RMSE per model on t+1 trades at k recomputed against
    `curve_next`, using the `snap_t` surface.
  - `snapshot.mark_iv_rmse(snap, trades) -> dict[str, float]`, against IVs
    inverted from `mark_price`.

- [ ] **Step 1: Write failing tests.**
  - `test_filters_drop_wide_k_and_short_T`.
  - `test_expiry_with_4_strikes_is_skipped_and_counted` *(RF1)*.
  - `test_no_usable_expiry_gives_empty_fits_not_nan` *(RF1)*.
  - `test_clean_counts_reasons` *(RF4)*: one block, one combo, one iv=0 and
    one below intrinsic give each counter = 1.
  - `test_direction_aware_equalizes_side_weight`.
  - `test_one_sided_strike_shifted_by_proxy`.
  - `test_oos_uses_new_forward`: a planted static surface where F moves 2%
    between windows. Expected: OOS RMSE < 1e-3 because k is recomputed.
- [ ] **Steps 2-5:** Run the tests (FAIL), implement, run the tests (PASS),
  commit with the message "Hourly snapshots and OOS scoring".

### Task 11: 30-day SSVI-implied variance and DVOL diagnostic

**Files:** Create `src/volsurface/mfiv.py`, `tests/test_mfiv.py`

**Interfaces:**
- Consumes: `SSVIParams`, `black76.price_usd` and the forward curve.
- Produces:
  - `mfiv.variance_at(params, T, F, n_sd=4.0, n=201) -> (var: float, beyond_share: float, k_obs_range)`.
    This is the VIX integral 2/T·Σ ΔK/K²·Q(K) − (1/T)(F/K₀ − 1)², with OTM
    prices from SSVI. `beyond_share` is the share of the variance from
    strikes outside the observed k range.
  - `mfiv.var30(snap, at) -> float | None`. It interpolates linearly in
    total variance between the bracketing expiries, then divides by 30/365.
    It returns `None` with a reason if no bracketing pair passes the filters
    *(RF2)*.
  - `mfiv.dvol_gap(var30_series, dvol_series) -> pd.Series`, which is
    `100·sqrt(var30) − dvol`.
- **Tests:**
  - `test_flat_surface_equals_sigma2`: σ=0.6 everywhere gives var within
    0.5% of 0.36.
  - `test_wider_grid_increases_or_holds_var` (±3 ≤ ±4 ≤ ±5).
  - `test_interpolation_hits_30d_exactly` with expiries at 20 and 40 days.
  - `test_no_bracket_returns_none` *(RF2)*.
- [ ] **Steps:** Tests (FAIL), implement, tests (PASS), commit with the
  message "VIX-construction 30-day variance".

### Task 12: Realized variance and HAR-RV

**Files:** Create `src/volsurface/realized.py`, `tests/test_realized.py`

**Interfaces:**
- Produces:
  - `realized.rv(instrument: str, start, end) -> float`. It loads through
    `store.load_candles(instrument, start, end)`, so the lock applies with
    `outcome_end=end`. It delegates to `realized._rv_from_frame(candles_1m,
    start, end)`, which the planted tests use. The frame helper
    resamples closes to 5-minute bars on a fixed UTC grid, sums squared log
    returns and annualizes ×365/days.
    - Missing 5-minute bars are forward-filled only if 3 or fewer are
      consecutive; beyond that it returns NaN, with the gap logged
      *(RF1-style)*.
  - `realized.daily_rv(candles, days) -> pd.Series`.
  - `realized.har_fit(daily_rv) -> params` and
    `realized.har_forecast(params, history, horizon=30) -> float`.
  - `realized.qlike(forecast, realized) -> float`, which is `r/f − ln(r/f) − 1`.
- **Tests:**
  - `test_rv_of_planted_gbm`: σ=0.5 over 30 days of 1-minute data gives RV
    within 5% of 0.25.
  - `test_rv_nan_on_long_gap`.
  - `test_qlike_zero_at_equality`.
  - `test_har_recovers_ar_coefficients` on a planted HAR series.
- [ ] **Steps:** Tests (FAIL), implement, tests (PASS), commit with the
  message "Realized variance and HAR-RV".

### Task 13: Statistics and decision rule

**Files:** Create `src/volsurface/stats.py`, `tests/test_stats.py`

**Interfaces:**
- Produces:
  - `stats.stationary_bootstrap_lower(x: ndarray, mean_block=30, alpha=0.05, n_boot=10000, seed=0) -> float`,
    giving a one-sided percentile lower bound for the mean (Politis-Romano).
  - `stats.hac_t(x, lags=30) -> float` (Newey-West, Bartlett).
  - `stats.mde(x_design: ndarray, n_holdout: int, mean_block=30, alpha=0.05, power=0.8) -> float`.
    It uses the long-run variance from the design series, estimated with
    Newey-West Bartlett weights at 30 lags, the same estimator as `hac_t`:
    `(z₁₋α + z_power)·sqrt(LRV/n_holdout)`.
  - `stats.coverage_sim(phi: float, n=330, true_mean=1.0, n_sims=2000, seed=0) -> float`.
    This is the share of simulated AR(1) series whose lower bound is at or
    below `true_mean`.
  - `stats.nonoverlap_t_lower(x_daily, window=30) -> float`, the fallback.
  - `stats.decide(lower: float, mde: float, delta: float) -> Literal["premium","no_evidence","underpowered"]`.
- **Tests:**
  - `test_bootstrap_lower_below_mean_iid`.
  - `test_coverage_iid_near_95`: φ=0 gives coverage in [0.90, 0.98]. The observed value is recorded.
  - `test_hac_equals_ols_t_when_lags_0`.
  - `test_decide_table`: (0.1, any, any) → premium; (−0.1, 0.5, 1.0) →
    no_evidence; (−0.1, 2.0, 1.0) → underpowered.
- [ ] **Steps:** Tests (FAIL), implement, tests (PASS), commit with the
  message "Bootstrap, HAC, MDE and decision rule".

### Task 14: Coin-margined ledger, hedge delta, attribution

**Files:** Create `src/volsurface/ledger.py`, `src/volsurface/attribution.py`, `hedge/ledger.md`, `tests/test_ledger.py`, `tests/test_attribution.py`

**Interfaces:**
- Consumes: `black76` and `costs`.
- Produces:
  - `ledger.Position` (a dataclass): `coin_balance: float`,
    `options: list[(Instrument, qty)]` (negative qty means short) and
    `perp_contracts: float` (USD-sized, negative means short), plus
    `perp_entry: float`.
  - `ledger.value_usd(pos, S, F_of: Callable, iv_of: Callable, t) -> float`,
    which is `S·(coin_balance + Σqty·price_coin + perp_contracts·(1/perp_entry − 1/S))`.
    The perp is marked at S; the basis is ignored and documented.
  - `ledger.hedge_delta(pos, S, F_of, iv_of, t) -> float`, the closed form
    of d value_usd/dS, derived in `hedge/ledger.md`. It includes the
    coin-balance term and F's dependence on S
    (`dF/dS = F/S` under a constant basis).
  - `ledger.contracts_to_neutralize(delta_usd, S) -> float`.
  - `ledger.trade_perp(pos, dcontracts, price, fee_usd) -> Position`.
    - Adding in the same direction sets the entry to the harmonic average
      `(c₀+dc)/(c₀/e₀ + dc/price)`.
    - Reducing books realized coin P&L, `closed·(1/e₀ − 1/price)`, into
      `coin_balance` and keeps e₀.
    - Flipping through zero closes the old leg and opens the rest at
      `price`.
    - The fee is debited in coin, `fee_usd/price`.
  - `attribution.step(pos, S0, S1, F0, F1, iv0_K, iv1_K, dt) -> dict`, with
    keys gamma, theta, vega, residual and total.
    - gamma = ½Γ(ΔF)², theta = Θ·dt and vega = V·Δσ_K.
    - residual = exact revaluation of options at (F1, σ1, t+dt) minus the
      second-order Taylor value. This is computed directly, not as
      total − Σ.
    - The perp P&L and coin-balance revaluation are reported as a `hedge`
      term.
- **Tests:**
  - `test_hedge_delta_matches_finite_difference`: a short straddle with
    coin premium; bump S by ±0.01%; rel tol 1e-5.
  - `test_attribution_reconciles`: total == the sum of terms, to 1e-9 USD.
  - `test_trade_perp_value_continuous`: with fee = 0, `value_usd` is the
    same immediately before and after an increase, a reduction and a flip,
    to 1e-9.
  - `test_planted_gbm_usd_linear`: S₀=100k, σ_imp=0.6, σ_real=0.4, T=30d,
    hedged every 5 minutes, 200 paths, seed 1. The mean cumulative P&L of the short-option position is within 10% of
    E∫½ΓS²(σ_imp² − σ_real²)dt computed on the same paths.
    - The cumulative (gamma + theta) is within 10% of the same.
    - The cumulative gamma alone is within 10% of −E∫½ΓS²σ_real²dt.
    - Sign convention: a short has gamma < 0 and theta > 0, where theta is
      the decay P&L +½ΓS²σ_imp²·dt for the short.
  - `test_planted_gbm_coin_margined`: the same setup through `Position` with
    an inverse-perp hedge. The same 10% band holds in USD.
- [ ] **Steps:** Write `hedge/ledger.md` (the derivation, about 1 page),
  then tests (FAIL), implement, tests (PASS), commit with the message
  "Coin-margined ledger, hedge delta and attribution".

### Task 15: Straddle backtest

**Files:** Create `src/volsurface/straddle.py`, `tests/test_straddle.py`

**Interfaces:**
- Consumes: Tasks 5, 9, 10, 11 (`mfiv.variance_at`), 12 (`realized.rv`)
  and 14, plus `store.load_delivery`.
- Produces:
  - `straddle.pick_expiry(at, listed_expiries) -> pd.Timestamp | None`, the
    first with 21 ≤ T ≤ 35 days, else `None` *(RF2)*.
  - `straddle.entry(at, snap, curve, proxy_df, mult: float) -> Entry`.
    Strike nearest F; price = SSVI coin price minus
    mult·`costs.proxy_lookup(...)` per leg;
    premium in USD. It includes `nearest_trade_gap` (vs the nearest trade
    `price` within ±1h, or NaN).
  - `straddle.run(at, rule: HedgeRule, mult: float, snapshots: Callable[[pd.Timestamp], Snapshot], curves: Callable[[pd.Timestamp], Callable], proxy_df: pd.DataFrame) -> Result`.
    `curves` is `functools.partial(forward.curve_at, currency=...)`.
    - It reads with `outcome_end=expiry`.
    - `HedgeRule` is `("interval", hours ∈ {1,4,24})` or
      `("band", delta_frac)`; the band candidates are in
      `configs/candidates.yaml` ∈ {0.05, 0.1, 0.2} of option-vega-equivalent
      delta.
    - `Result` has `pnl_usd`, `pnl_norm` (pnl/premium), the hourly
      attribution sums, `fees` and `slippage`.
    - It settles at the delivery price and pays the delivery fee.
  - `straddle.matched_vrp(at, expiry, snap) -> float`, the IV² for the
    straddle's own T from SSVI minus RV over [at, expiry].
- **Tests:**
  - `test_pick_expiry_window` (20 d → None, 21 d → it, 36 d → None) *(RF2)*.
  - `test_fill_rule_sells_below_model_by_proxy`.
  - `test_run_on_planted_constant_vol_market_has_small_pnl`: a synthetic
    store where σ_imp = σ_real and the proxy and fees are 0 gives
    |pnl_norm| < 0.05 on average over 50 seeds.
  - `test_run_reads_settlement_through_lock` *(RF5)*: with the store locked,
    a run starting 2025-10-26 with a 35-day expiry succeeds, and one starting
    2025-10-28 raises.
- [ ] **Steps:** Tests (FAIL), implement, tests (PASS), commit with the
  message "Straddle backtest".

### Task 16: Design-period run and PREREGISTRATION.md

**Files:** Create `scripts/run_design.py`, `PREREGISTRATION.md`, `results/design/*.csv`, `tests/test_design_locked.py`

**Interfaces:**
- Consumes: everything above. It runs on remote-box with the holdout locked.

- [ ] **Step 1: Write `run_design.py`.** On design starts only, it does the
  following:
  - **Rolling-origin snapshot selection.** Monthly expanding origins; the
    selection metric is the median OOS IV RMSE of SSVI. Choose the
    `SnapshotCfg`.
  - **Coverage tables.** Per model: OOS RMSE, mark-IV RMSE and raw-SVI and
    spline arbitrage-violation rates.
  - **Daily var30, the DVOL gap and RV,** giving the design VRP series.
    - If the median |gap| exceeds 3 vol points, stop and write
      `results/design/dvol_investigation.md`. Do not continue until the user
      has reviewed it.
  - **Hedge-rule selection.** Choose the rule with the best median
    `pnl_norm` net at 1× on design starts. Report all rules.
  - **Power.** MDE for VRP and straddle with n_holdout = the count of
    holdout start days, from `periods`, without reading holdout data.
  - **Inference check.** `coverage_sim` with φ = the design-VRP lag-1
    autocorrelation. If it is below 0.90, the primary inference becomes
    `nonoverlap_t_lower`.
  - **Descriptive outputs.** ETH, cost multipliers, hedge slippage at 5
    ticks, DVOL terciles (cuts saved here), HAR QLIKE, the
    forward-sensitivity table and the funding cost that the hedge ignores,
    from `get_funding_rate_history`.
  - **Lock coverage.** `tests/test_design_locked.py` runs
    `run_design.main(smoke=True)` on a two-week synthetic store with
    `HOLDOUT_UNLOCK` absent. The run covers every stage, and the test
    asserts that it completes.
- [ ] **Step 2:** Run it on remote-box via `rbox bg`. Pull `results/design/`.
  Expected: every CSV is written and `ruff` and `pytest` are green.
- [ ] **Step 3: Write `PREREGISTRATION.md`.** It records:
  - the chosen `SnapshotCfg` and hedge rule (the frozen candidate sets with
    the winners);
  - δ values computed from the design data, and the MDEs;
  - the coverage-sim result and the inference method it selects;
  - the DVOL terciles;
  - the decision rule text from the spec, verbatim;
  - the list of holdout outputs to be produced.
- [ ] **Step 4: Commit** with the message "Design-period results and
  pre-registration".
- [ ] **Step 5: CHECKPOINT. Stop and ask the user to review
  `PREREGISTRATION.md`** before Task 17. The unlock is a one-shot.

### Task 17: Holdout run and RESULTS.md

**Files:** Create `scripts/run_holdout.py`, `scripts/make_figures.py`, `RESULTS.md`, `figures/*.png`, `HOLDOUT_UNLOCK`

- [ ] **Step 1:** Run `python scripts/unlock_holdout.py`, then commit
  `HOLDOUT_UNLOCK` alone in its own commit. CI's
  `check_unlock_order.py` must pass.
- [ ] **Step 2: Run `run_holdout.py` once on remote-box.** It reads only the
  frozen config and does the following:
  - computes the primary endpoint and `decide()`;
  - computes the secondary endpoint and `decide()`;
  - writes the entry-gap report and the descriptive grid with raw intervals;
  - produces the forward-period descriptive look (trade data after
    2026-11-13, plus the recorder's quote-versus-proxy comparison);
  - writes outputs to `results/holdout/`.
- [ ] **Step 3: Write `make_figures.py`.** The figures are:
  - a surface smile per tenor on one date;
  - the VRP time series with split shading;
  - the DVOL gap;
  - the straddle P&L attribution stack;
  - the hedge-rule grid;
  - the proxy versus the recorded bid/ask.
- [ ] **Step 4: Write `RESULTS.md`.** It contains:
  - the verdict first, in the decision rule's wording;
  - then the qualifiers from Global Constraints;
  - then the surface results, the VRP, the straddle and the descriptive
    results;
  - then a "Limitations" section covering trade prints, the proxy, the
    retrospective holdout, two years and the mark-IV dependence on the
    forward.
- [ ] **Step 5:** Update `README.md` with the run instructions and the
  headline with its qualifiers. Commit with the message "Holdout results".

### Task 18: Personal site and résumé

**Files:**
- Modify: `~/personal-website/lib/content.ts`, adding an `artifacts.volSurface`
  entry, a `projectStats.volSurface` block and a `projects` entry.
- Modify: `~/personal-website/components/home/Work.tsx`, adding the card on
  the market-gnn pattern.
- Modify: `~/personal-website/app/sitemap.ts`, adding `/vol-surface`.
- Modify: `~/personal-website/tests/content.test.mjs`, adding assertions on
  the market-gnn pattern.
- Create: `~/personal-website/app/vol-surface/page.tsx`, modelled on
  `app/market-gnn/page.tsx`.
- Modify: `~/personal-website/resume/resume.tex`

- [ ] **Step 1:** Pin the evidence links to the commit hash of the Task 17
  commit. This needs the user's go-ahead to push the repo public as
  `zaneyu/vol-surface`; ask before pushing.
- [ ] **Step 2:** Add the project card, the `/vol-surface` note and one résumé
  bullet. Every number is copied from `RESULTS.md` with its qualifiers, per
  `PRODUCT.md`'s anti-references.
- [ ] **Step 3:** Run `npm run lint && npm run typecheck && npm test && npm run build`
  in `~/personal-website`, and rebuild `resume.pdf`. Expected: all succeed.
- [ ] **Step 4:** Preview `/vol-surface` with the browser tools (desktop and
  mobile). Commit with the message "vol-surface: project card, note,
  résumé bullet".
