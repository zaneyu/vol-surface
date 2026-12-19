"""Realized variance from BTC_USDC spot 1-minute candles, and the HAR-RV benchmark forecast (Corsi 2009)."""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from volsurface import store

log = logging.getLogger(__name__)

BAR = pd.Timedelta(minutes=5)
MAX_FFILL = 3  # longest run of missing 5-minute bars that is forward-filled
HAR_MIN_HISTORY = 22


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _five_minute_closes(candles_1m: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Closes on the fixed UTC 5-minute grid floor5(start)..floor5(end); NaN where no candle ended in the bar.

    Bar g covers candle-end times in (g-5min, g]; a candle's end is its start + 60 s, so a candle never
    contributes to a grid point earlier than its end (no look-ahead), and candles ending after `end` are dropped.
    """
    grid = pd.date_range(start.floor(BAR), end.floor(BAR), freq=BAR)
    if candles_1m is None or len(candles_1m) == 0:
        return pd.Series(np.nan, index=grid)
    ends = pd.to_datetime(candles_1m["timestamp"].to_numpy(), unit="ms", utc=True) + pd.Timedelta(seconds=60)
    close = pd.Series(candles_1m["close"].to_numpy(dtype=float), index=ends).sort_index()
    close = close[(close.index <= grid[-1]) & (close.index > grid[0] - BAR)]
    bins = close.index.ceil(BAR)
    return close.groupby(bins).last().reindex(grid)


def _max_run(missing: np.ndarray) -> tuple[int, int]:
    """(length, start position) of the longest run of True."""
    best, best_i, run, i0 = 0, 0, 0, 0
    for i, m in enumerate(missing):
        if m:
            if run == 0:
                i0 = i
            run += 1
            if run > best:
                best, best_i = run, i0
        else:
            run = 0
    return best, best_i


def _rv_from_frame(candles_1m: pd.DataFrame, start, end, instrument: str = "") -> float:
    """Annualized realized variance over [start, end]: sum of squared 5-minute log returns x 365/days."""
    start, end = _utc(start), _utc(end)
    closes = _five_minute_closes(candles_1m, start, end)
    missing = closes.isna().to_numpy()
    if len(closes) < 2 or missing[0]:
        log.warning("realized variance NaN for %s over %s..%s: no close at or before start", instrument, start, end)
        return float("nan")
    run, i0 = _max_run(missing)
    if run > MAX_FFILL:
        log.warning("realized variance NaN for %s: gap of %d missing 5-minute bars from %s to %s (limit %d)",
                    instrument, run, closes.index[i0], closes.index[i0 + run - 1], MAX_FFILL)
        return float("nan")
    r = np.diff(np.log(closes.ffill().to_numpy()))
    days = (end - start) / pd.Timedelta(days=1)
    return float(np.sum(r**2) * 365.0 / days)


def rv(instrument: str, start, end) -> float:
    """Annualized RV of `instrument` over [start, end], read through the lock-checked store."""
    start, end = _utc(start), _utc(end)
    # one extra bar before start so the first grid point has its close
    candles = store.load_candles(instrument, start.floor(BAR) - BAR, end, outcome_end=end)
    return _rv_from_frame(candles, start, end, instrument)


def daily_rv(candles: pd.DataFrame, days, instrument: str = "") -> pd.Series:
    """Annualized (x365) RV of each UTC date in `days` over [00:00, 24:00), indexed by date."""
    out = {}
    for d in days:
        s = _utc(d).normalize()
        out[d] = _rv_from_frame(candles, s, s + pd.Timedelta(days=1), instrument)
    return pd.Series(out, dtype=float)


@dataclass(frozen=True)
class HarParams:
    b0: float
    bd: float
    bw: float
    bm: float


def har_fit(daily_rv: pd.Series) -> HarParams:
    """OLS of RV_{t+1} on RV_t, mean(RV_{t-4..t}), mean(RV_{t-21..t}); rows with NaN dropped."""
    x = pd.Series(np.asarray(daily_rv, dtype=float))
    df = pd.DataFrame({"y": x.shift(-1), "d": x, "w": x.rolling(5).mean(), "m": x.rolling(22).mean()}).dropna()
    if len(df) < 10:
        raise ValueError(f"HAR fit needs more data: {len(df)} complete rows")
    X = np.column_stack([np.ones(len(df)), df["d"], df["w"], df["m"]])
    b = np.linalg.lstsq(X, df["y"].to_numpy(), rcond=None)[0]
    return HarParams(*map(float, b))


def har_forecast(params: HarParams, history, horizon: int = 30) -> float:
    """Mean forecast daily RV over the next `horizon` days (iterated one-step recursion), annualized like RV."""
    h = list(np.asarray(history, dtype=float))
    if len(h) < HAR_MIN_HISTORY or not np.all(np.isfinite(h[-HAR_MIN_HISTORY:])):
        raise ValueError(f"need {HAR_MIN_HISTORY} finite trailing daily RV values")
    preds = []
    for _ in range(horizon):
        f = params.b0 + params.bd * h[-1] + params.bw * np.mean(h[-5:]) + params.bm * np.mean(h[-22:])
        preds.append(f)
        h.append(f)
    return float(np.mean(preds))


def qlike(forecast, realized):
    """QLIKE loss r/f - ln(r/f) - 1 (>= 0, zero at equality)."""
    ratio = np.asarray(realized, dtype=float) / np.asarray(forecast, dtype=float)
    out = ratio - np.log(ratio) - 1.0
    return float(out) if out.ndim == 0 else out
