"""Forward estimation for inverse (coin-settled) options with r = 0.

Per expiry the forward F comes, in priority order, from a dated future with the same expiry date ("future"), from
put-call parity over recent prints ("parity"), or from interpolation of the annualized log-basis ("interp").
"""

import re
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from volsurface import black76, instruments, store

YEAR_S = 365 * 86400
_FUT_RE = re.compile(r"^[A-Z]+-(\d{1,2})([A-Z]{3})(\d{2})$")


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _T(expiry: pd.Timestamp, at: pd.Timestamp) -> float:
    return (expiry - at).total_seconds() / YEAR_S


def _parsed(trades: pd.DataFrame) -> pd.DataFrame:
    """Ensure expiry/strike/opt_kind columns exist (parsed from instrument_name if the loader did not add them)."""
    if trades.empty or {"expiry", "strike", "opt_kind"} <= set(trades.columns):
        return trades
    ins = {n: instruments.parse(n) for n in trades["instrument_name"].unique()}
    out = trades.copy()
    out["expiry"] = out["instrument_name"].map(lambda n: ins[n].expiry)
    out["strike"] = out["instrument_name"].map(lambda n: ins[n].strike)
    out["opt_kind"] = out["instrument_name"].map(lambda n: ins[n].kind)
    return out


def parity_forward(trades: pd.DataFrame, expiry, at: pd.Timestamp, window_s=60, min_pairs=3) -> float | None:
    """Median parity forward for ``expiry`` from prints at or before ``at``, or None.

    Closed form for inverse options with r = 0: F (c - p) = F - K, so F = K / (1 - c + p) with c, p coin prices; no
    iteration, ``index_price`` unused. A pair is a call and a put of the same strike and expiry with the same taker
    ``direction`` at most ``window_s`` apart (each print used once, nearest in time first). Block and combo prints
    are excluded. Pairs with 1 - c + p <= 0 are dropped; None if fewer than ``min_pairs`` pairs remain.
    """
    if trades is None or trades.empty:
        return None
    t = _parsed(trades)
    expiry, at = _utc(expiry), _utc(at)
    m = (t["expiry"] == expiry) & (t["timestamp"] <= int(at.timestamp() * 1000))
    for col in ("block_trade_id", "combo_id"):
        if col in t.columns:
            m &= t[col].isna()
    t = t[m]
    lim = window_s * 1000
    ests: list[float] = []
    for (strike, _), g in t.groupby(["strike", "direction"]):
        calls = g[g["opt_kind"] == "C"].sort_values("timestamp")
        puts = g[g["opt_kind"] == "P"]
        if calls.empty or puts.empty:
            continue
        cand = sorted(((abs(int(c.timestamp) - int(p.timestamp)), i, j)
                       for i, c in enumerate(calls.itertuples()) for j, p in enumerate(puts.itertuples())
                       if abs(int(c.timestamp) - int(p.timestamp)) <= lim))
        used_c, used_p = set(), set()
        c_px, p_px = calls["price"].to_numpy(), puts["price"].to_numpy()
        for _, i, j in cand:
            if i in used_c or j in used_p:
                continue
            used_c.add(i)
            used_p.add(j)
            den = 1.0 - c_px[i] + p_px[j]
            if den > 0:
                ests.append(float(strike) / den)
    if len(ests) < min_pairs:
        return None
    return float(np.median(ests))


def forward_curve(at, future_px: dict, perp_px: float, parity: dict,
                  min_node_T: float = 0.0) -> Callable[[pd.Timestamp], tuple[float, str]]:
    """Return ``curve(expiry) -> (F, source)`` with source in {"future", "parity", "interp"}.

    Source priority: a dated future with the same expiry *date* (any settlement period) > parity (same date) > interp.
    Interpolation is on the annualized log-basis b(T) = ln(F / perp) / T, linear in T over all future/parity nodes
    (future wins where both exist) and F = perp * exp(b(T) * T). Log-basis / T is undefined at T = 0, so b(0) is
    defined as the first (nearest) node's basis: b is flat from 0 to the first node and flat beyond the last node.
    With no nodes, F = perp. Nodes at or before ``at`` are ignored, and so are nodes with T < ``min_node_T`` (years)
    as interpolation nodes: near expiry ln(F/S)/T blows up and would set b(0). An excluded expiry's own future or
    parity price is still returned for that expiry itself.
    """
    at = _utc(at)
    fut = {_utc(k).normalize(): float(v) for k, v in future_px.items()}
    par = {_utc(k).normalize(): float(v) for k, v in parity.items()}
    nodes: dict[pd.Timestamp, tuple[float, float]] = {}  # date -> (T, F)
    for d, f in {**par, **fut}.items():
        T = _T(d + pd.Timedelta(hours=8), at)
        if T > 0 and T >= min_node_T:
            nodes[d] = (T, f)
    pts = sorted(nodes.values())
    Ts = np.array([p[0] for p in pts])
    bs = np.array([np.log(p[1] / perp_px) / p[0] for p in pts])

    def curve(expiry) -> tuple[float, str]:
        expiry = _utc(expiry)
        d = expiry.normalize()
        if d in fut:
            return fut[d], "future"
        if d in par:
            return par[d], "parity"
        if not len(pts):
            return float(perp_px), "interp"
        T = _T(expiry, at)
        b = float(np.interp(T, Ts, bs))  # np.interp holds the end values flat on both sides
        return float(perp_px * np.exp(b * T)), "interp"

    return curve


def _last_close(candles: pd.DataFrame, at: pd.Timestamp) -> float | None:
    """Close of the last 1-minute candle that has fully closed by ``at`` (start + 60 s <= at): no look-ahead.

    Candles with a non-positive or missing close are skipped: Deribit zero-fills a newly listed future until its first
    print, and 0 is not a price.
    """
    if candles.empty:
        return None
    c = candles[(candles["timestamp"] + 60_000 <= int(at.timestamp() * 1000)) & (candles["close"] > 0)]
    return float(c.sort_values("timestamp")["close"].iloc[-1]) if len(c) else None


def curve_inputs(at, currency: str) -> tuple[dict, float, dict]:
    """``(future_px, perp_px, parity)`` read from the store for :func:`curve_at` (picklable, so callers can cache).

    Dated-future closes (futures listed by ``store.candle_instruments`` for the day, still unexpired), the perp close,
    and parity over option trades in [at - 1h, at]. Candles are the last fully closed 1-minute bar within the hour
    before ``at``. Raises ValueError if the perp has no such candle.
    """
    at = _utc(at)
    start = at - pd.Timedelta(hours=1)
    perp = _last_close(store.load_candles(f"{currency}-PERPETUAL", start, at), at)
    if perp is None:
        raise ValueError(f"no {currency}-PERPETUAL candle before {at}")
    future_px: dict[pd.Timestamp, float] = {}
    days = {start.normalize(), at.normalize()}
    names = sorted({n for d in days for n in store.candle_instruments(currency, d)})
    for name in names:
        m = _FUT_RE.match(name)
        expiry = instruments.parse(f"{name}-1-C").expiry if m else None
        if expiry is None or expiry <= at:
            continue
        px = _last_close(store.load_candles(name, start, at), at)
        if px is not None:
            future_px[expiry] = px
    parity: dict[pd.Timestamp, float] = {}
    trades = store.load_trades(currency, start, at)
    if not trades.empty:
        trades = trades[trades["block_trade_id"].isna() & trades["combo_id"].isna()] \
            if {"block_trade_id", "combo_id"} <= set(trades.columns) else trades
        trades = _parsed(trades)
        for expiry in sorted(trades["expiry"].unique()):
            expiry = pd.Timestamp(expiry)
            if expiry > at and expiry.normalize() not in {k.normalize() for k in future_px}:
                f = parity_forward(trades, expiry, at)
                if f is not None:
                    parity[expiry] = f
    return future_px, perp, parity


def curve_at(at, currency: str, min_node_T: float = 0.0) -> Callable[[pd.Timestamp], tuple[float, str]]:
    """Hourly forward curve at ``at`` built only from the store (no API): :func:`curve_inputs` fed to
    :func:`forward_curve` with ``min_node_T``. Raises ValueError if the perp has no candle in the hour before ``at``.
    """
    at = _utc(at)
    return forward_curve(at, *curve_inputs(at, currency), min_node_T=min_node_T)


def iv_field_discrepancy(trades: pd.DataFrame, curve) -> pd.Series:
    """Per trade: (F that reproduces Deribit's ``iv`` at the traded coin price) / (our F) - 1.

    ``iv`` is in vol points. T is measured from each trade's own timestamp. NaN where iv <= 0, T <= 0, or no F in
    [K/10, 10K] reproduces the price.
    """
    t = _parsed(trades)
    out = np.full(len(t), np.nan)
    for n, row in enumerate(t.itertuples()):
        ts = pd.Timestamp(row.timestamp, unit="ms", tz="UTC")
        T = _T(row.expiry, ts)
        sigma = row.iv / 100.0
        if not (sigma > 0 and T > 0 and np.isfinite(row.price)):
            continue
        K, kind = float(row.strike), row.opt_kind

        def g(F, K=K, T=T, sigma=sigma, kind=kind, px=row.price):
            return black76.price_coin(F, K, T, sigma, kind) - px

        lo, hi = K / 10, K * 10
        if g(lo) * g(hi) > 0:
            continue
        out[n] = brentq(g, lo, hi, xtol=1e-9, rtol=1e-13) / curve(row.expiry)[0] - 1.0
    return pd.Series(out, index=trades.index)
