"""Hourly surface snapshots: trade cleaning, spec filters, weights, model fits, OOS and mark scoring, coverage.

Pipeline for one hour ``at`` (``build``):

1. Window: option prints with timestamp in (at - window_h, at].
2. ``clean``: drop block / combo prints, prints with T < 2 days at the trade, and prints whose IV is NaN. IV is
   inverted on the OTM leg only (calls for K >= F, puts for K < F): an ITM print is converted to its OTM leg by
   inverse put-call parity in coin, c - p = (F - K) / F, and that price is inverted. A converted price <= 0 (a print
   at or below intrinsic) inverts to NaN and is dropped as ``iv_nan``, as is a print whose Deribit ``iv`` field is
   <= 0 (counted as ``iv_field_zero``, before the solver). Each print's forward moves with the perp inside the
   window: F_i = F(expiry) * perp(t_i) / perp(at), perp(t) being the close of the last 1-minute perp candle fully
   closed by t (the anchor perp(at) is the one ``forward.curve_at`` uses). ``index_price`` is never used. Without a
   perp series F_i = F(expiry).
3. Per expiry: T(at) >= 2 days; sigma_ATM interpolated to k = 0 from the nearest strike on each side of F;
   |k| <= 3 sigma_ATM sqrt(T); with ``direction_aware``, one-sided strikes are shifted toward mid by the signed
   spread proxy for their bucket and re-inverted; then >= 5 distinct strikes with at least one on each side of F.
4. Weights: coin vega x recency (half-life ``window_h`` hours), divided by their median and capped at
   ``weight_cap``. With ``direction_aware``, at a strike traded on both sides the heavier side is scaled down to the
   lighter side's total weight, so both sides weigh the same and no weight exceeds the cap.
5. Fits: raw SVI, spline and SABR (beta = 1) per expiry, SSVI jointly. A failure is recorded in
   ``coverage["fit_failures"]`` and never raised; ``fits`` keeps only models with at least one success.

The surface is in total variance w = sigma^2 T(at) against k = ln(K / F_i): a print's IV (inverted at its own T)
is held fixed in moneyness to ``at``.
"""

import itertools
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm

from volsurface import black76, costs, forward, sabr, spline, ssvi, store, svi

YEAR_S = 365 * 86400
MIN_T = 2 / 365
MIN_STRIKES = 5
K_SD = 3.0
MIN_NODE_T = 1 / 365  # forward-curve basis nodes nearer than 1 day are excluded for snapshots
MODELS = ("svi", "ssvi", "sabr", "spline")
SENS_EDGES = [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]
CANDIDATES_PATH = Path(__file__).resolve().parents[2] / "configs" / "candidates.yaml"
_FIT_ERRORS = (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError)


@dataclass(frozen=True)
class SnapshotCfg:
    window_h: int
    weight_cap: float
    direction_aware: bool


@dataclass
class Snapshot:
    """One hour's surface.

    ``slices`` (``ssvi.Slice``, sorted by T) align with ``T`` (expiry -> T in years at ``at``, same order).
    ``fits``: ``svi`` / ``sabr`` / ``spline`` are dicts expiry -> SVIParams / (alpha, rho, nu) / callable w(k);
    ``ssvi`` is one SSVIParams whose theta is keyed by T. ``forwards`` / ``forward_source`` are the curve's F and
    source per expiry seen; ``atm_vol`` is sigma_ATM per kept expiry; ``prints`` the kept prints with k, sigma,
    weight and side.
    """

    at: pd.Timestamp
    slices: list = field(default_factory=list)
    fits: dict = field(default_factory=dict)
    coverage: dict = field(default_factory=dict)
    forward_source: dict = field(default_factory=dict)
    forwards: dict = field(default_factory=dict)
    T: dict = field(default_factory=dict)
    atm_vol: dict = field(default_factory=dict)
    prints: pd.DataFrame = field(default_factory=pd.DataFrame)


def candidates(path: Path = CANDIDATES_PATH) -> list[SnapshotCfg]:
    """The frozen candidate grid from ``configs/candidates.yaml`` (Cartesian product)."""
    c = yaml.safe_load(path.read_text())
    return [SnapshotCfg(int(w), float(cap), bool(d))
            for w, cap, d in itertools.product(c["window_h"], c["weight_cap"], c["direction_aware"])]


def curve_for(at, currency: str) -> Callable:
    """The hourly forward curve used for snapshots: ``forward.curve_at`` without basis nodes under 1 day."""
    return forward.curve_at(at, currency, min_node_T=MIN_NODE_T)


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _T(expiry, at) -> float:
    return (expiry - at).total_seconds() / YEAR_S


def _otm_iv(price, F, K, T, kind) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(sigma, otm_kind, otm_price) per print: ITM prints converted to the OTM leg by c - p = (F - K) / F."""
    price, F, K, T = (np.asarray(x, dtype=float) for x in (price, F, K, T))
    kind = np.asarray(kind)
    otm = np.where(K >= F, "C", "P")
    fwd = (F - K) / F  # c - p in coin
    px = np.where(kind == otm, price, np.where(kind == "C", price - fwd, price + fwd))
    sig = np.array([black76.implied_vol(p, f, k, t, o) for p, f, k, t, o in zip(px, F, K, T, otm, strict=True)])
    return sig, otm, px


def perp_series(candles: pd.DataFrame) -> pd.Series:
    """1-minute perp closes indexed by candle start (ms), from a ``store.load_candles`` frame."""
    if candles is None or candles.empty:
        return pd.Series(dtype=float)
    c = candles.sort_values("timestamp")
    return pd.Series(c["close"].to_numpy(dtype=float), index=c["timestamp"].to_numpy(dtype=np.int64))


def load_perp(currency: str, start, end) -> pd.Series:
    """Perp closes for [start, end] through ``store.load_candles`` (holdout lock applies)."""
    return perp_series(store.load_candles(f"{currency}-PERPETUAL", _utc(start), _utc(end)))


def perp_at(perp: pd.Series, t_ms) -> np.ndarray:
    """Close of the last candle fully closed by each t (start + 60 s <= t), as ``forward.curve_at``; NaN if none."""
    t = np.atleast_1d(np.asarray(t_ms, dtype=np.int64))
    if perp is None or perp.empty:
        return np.full(t.shape, np.nan)
    ends = perp.index.to_numpy(dtype=np.int64) + 60_000
    i = np.searchsorted(ends, t, side="right") - 1
    v = perp.to_numpy(dtype=float)
    return np.where(i >= 0, v[np.clip(i, 0, None)], np.nan)


def _trade_forwards(t: pd.DataFrame, curve, perp, at) -> np.ndarray:
    """F_i = F(expiry) * perp(t_i) / perp(at); F(expiry) when no perp series is given."""
    F = t["expiry"].map({e: float(curve(e)[0]) for e in t["expiry"].unique()}).to_numpy(dtype=float)
    if perp is None:
        return F
    ref = perp_at(perp, int(_utc(at).timestamp() * 1000))[0]
    return F * perp_at(perp, t["timestamp"].to_numpy()) / ref


def clean(trades: pd.DataFrame, curve, perp: pd.Series | None = None, at=None) -> tuple[pd.DataFrame, Counter]:
    """Drop unusable prints and invert IV on the OTM leg; returns (kept, Counter of drop reasons).

    ``curve`` is ``expiry -> (F, source)`` (needed to invert). ``perp`` (see :func:`perp_series`) moves each print's
    forward with the perp, anchored at ``at`` (required with ``perp``). Reasons, first match wins: ``block``,
    ``combo``, ``T_lt_2d`` (T at the trade < 2 days), ``iv_field_zero`` (Deribit ``iv`` <= 0; never sent to the
    solver), ``no_perp`` (no perp candle closed by the print, or none by ``at``), ``iv_nan``. Kept rows gain
    ``T_trade``, ``F``, ``k``, ``otm_kind``, ``price_otm``, ``sigma`` and ``side`` (+1 taker buy, -1 taker sell);
    the original index is kept.
    """
    if perp is not None and at is None:
        raise ValueError("clean: `at` is required with `perp`")
    dropped: Counter = Counter()
    if trades is None or trades.empty:
        return pd.DataFrame(), dropped
    t = forward._parsed(trades)
    n = len(t)
    reason = np.full(n, "", dtype=object)
    for col, name in (("block_trade_id", "block"), ("combo_id", "combo")):
        if col in t.columns:
            reason[(reason == "") & t[col].notna().to_numpy()] = name
    ts = pd.to_datetime(t["timestamp"], unit="ms", utc=True)
    T = ((t["expiry"] - ts).dt.total_seconds() / YEAR_S).to_numpy(dtype=float)
    reason[(reason == "") & (T < MIN_T)] = "T_lt_2d"
    if "iv" in t.columns:
        reason[(reason == "") & (t["iv"] <= 0).to_numpy()] = "iv_field_zero"
    F = np.full(n, np.nan)
    if (reason == "").any():
        F[reason == ""] = _trade_forwards(t[reason == ""], curve, perp, at)
    reason[(reason == "") & ~(np.isfinite(F) & (F > 0))] = "no_perp" if perp is not None else "iv_nan"
    ok = reason == ""
    sub = t[ok]
    sig, otm, px = _otm_iv(sub["price"], F[ok], sub["strike"], T[ok], sub["opt_kind"])
    bad = ~np.isfinite(sig)
    r_ok = reason[ok]
    r_ok[bad] = "iv_nan"
    reason[ok] = r_ok
    dropped.update(r for r in reason if r)
    keep = ~bad
    kept = sub[keep].copy()
    kept["T_trade"] = T[ok][keep]
    kept["F"] = F[ok][keep]
    kept["k"] = np.log(kept["strike"].to_numpy(dtype=float) / kept["F"].to_numpy())
    kept["otm_kind"] = otm[keep]
    kept["price_otm"] = px[keep]
    kept["sigma"] = sig[keep]
    kept["side"] = np.where(kept["direction"] == "buy", 1.0, -1.0)
    return kept, dropped


def _atm_vol(g: pd.DataFrame) -> float | None:
    """sigma at k = 0, linear in k between the per-strike medians nearest F on each side; None if one-sided."""
    s = g.groupby("strike").agg(k=("k", "median"), sigma=("sigma", "median"))
    lo, hi = s[s["k"] < 0], s[s["k"] >= 0]
    if lo.empty or hi.empty:
        return None
    a, b = lo.loc[lo["k"].idxmax()], hi.loc[hi["k"].idxmin()]
    return float(a["sigma"] + (b["sigma"] - a["sigma"]) * (0 - a["k"]) / (b["k"] - a["k"]))


def _shift_one_sided(g: pd.DataFrame, proxy, atm: float, T: float) -> tuple[pd.DataFrame, int, int]:
    """Shift prints at one-sided strikes toward mid by side x proxy (coin) and re-invert.

    Returns (g, n shifted, n left unshifted because ``proxy`` is None or an empty table)."""
    sides = g.groupby("strike")["side"].nunique()
    one = g["strike"].isin(sides.index[sides == 1]).to_numpy()
    if not one.any():
        return g, 0, 0
    kmed = g.groupby("strike")["k"].median()
    try:
        if proxy is None:
            raise ValueError("no proxy")
        edge = {K: costs.proxy_lookup(proxy, float(kmed[K]), atm, T) for K in kmed.index[sides == 1]}
    except ValueError:
        return g, 0, int(one.sum())
    g = g.copy()
    s = g[one]
    px = s["price_otm"].to_numpy() - s["side"].to_numpy() * s["strike"].map(edge).to_numpy()
    sig = [black76.implied_vol(p, f, k, t, o)
           for p, f, k, t, o in zip(px, s["F"], s["strike"], s["T_trade"], s["otm_kind"], strict=True)]
    g.loc[one, "price_otm"] = px
    g.loc[one, "sigma"] = sig
    return g, int(one.sum()), 0


def _weights(g: pd.DataFrame, at: pd.Timestamp, cfg: SnapshotCfg) -> np.ndarray:
    sd = g["sigma"].to_numpy() * np.sqrt(g["T_trade"].to_numpy())
    d1 = -g["k"].to_numpy() / sd + 0.5 * sd
    vega = norm.pdf(d1) * np.sqrt(g["T_trade"].to_numpy())  # coin vega: d(price_coin)/d(sigma)
    age_h = (int(at.timestamp() * 1000) - g["timestamp"].to_numpy()) / 3.6e6
    raw = vega * 0.5 ** (age_h / cfg.window_h)
    w = np.minimum(raw / np.median(raw), cfg.weight_cap)
    if cfg.direction_aware:
        side, strike = g["side"].to_numpy(), g["strike"].to_numpy()
        for K in np.unique(strike):
            m = strike == K
            b, s = m & (side > 0), m & (side < 0)
            if b.any() and s.any():  # scale the heavier side down to the lighter: equal totals, cap kept
                low = min(w[b].sum(), w[s].sum())
                w[b] *= low / w[b].sum()
                w[s] *= low / w[s].sum()
    return w


def _count(c: Counter, key: str, n) -> None:
    if n:
        c[key] += int(n)


def _prepare(g: pd.DataFrame, T: float, at, cfg: SnapshotCfg, proxy, cov) -> tuple[pd.DataFrame | None, float, str]:
    """Filters, shifts and weights for one expiry; returns (prints | None, sigma_ATM, failure reason)."""
    atm = _atm_vol(g)
    if atm is None:
        return None, float("nan"), "one_side_of_F"
    wide = np.abs(g["k"].to_numpy()) > K_SD * atm * math.sqrt(T)
    _count(cov["dropped"], "wide_k", wide.sum())
    g = g[~wide]
    n_adj = n_un = 0
    if cfg.direction_aware:
        g, n_adj, n_un = _shift_one_sided(g, proxy, atm, T)
        nan = ~np.isfinite(g["sigma"].to_numpy())
        _count(cov["dropped"], "iv_nan_after_shift", nan.sum())
        g = g[~nan]
    kmed = g.groupby("strike")["k"].median()
    if len(kmed) < MIN_STRIKES:
        return None, atm, "lt_5_strikes"
    if not ((kmed < 0).any() and (kmed >= 0).any()):
        return None, atm, "one_side_of_F"
    cov["one_sided_adjusted"] += n_adj
    cov["one_sided_unadjusted"] += n_un
    g = g.copy()
    g["weight"] = _weights(g, at, cfg)
    return g, atm, ""


def _fail(cov, model, key, err) -> None:
    cov["fit_failures"].setdefault(model, {})[key] = f"{type(err).__name__}: {err}"


def _finite(x) -> bool:
    vals = [v for v in (x.__dict__.values() if hasattr(x, "__dict__") else x) if not isinstance(v, dict)]
    return bool(np.all(np.isfinite(np.asarray(vals, dtype=float))))


def _fit(snap: Snapshot, models, cov) -> None:
    exps = list(snap.T)
    per = {m: {} for m in ("svi", "sabr", "spline") if m in models}
    for e, sl in zip(exps, snap.slices, strict=True):
        p = snap.prints[snap.prints["expiry"] == e]
        for m in per:
            try:
                if m == "svi":
                    r = svi.fit(sl.k, sl.w, sl.weight)
                elif m == "spline":
                    r = spline.fit(sl.k, sl.w, sl.weight)
                else:
                    F = snap.forwards[e]
                    r = sabr.fit(F, F * np.exp(sl.k), sl.T, p["sigma"].to_numpy(), sl.weight)
                if m != "spline" and not _finite(r):
                    raise ValueError("non-finite parameters")
                per[m][e] = r
            except _FIT_ERRORS as err:
                _fail(cov, m, e, err)
    for m, d in per.items():
        if d:
            snap.fits[m] = d
    if "ssvi" in models:
        try:
            r = ssvi.fit(snap.slices)
            if not _finite(r) or not np.all(np.isfinite(list(r.theta.values()))):
                raise ValueError("non-finite parameters")
            snap.fits["ssvi"] = r
        except _FIT_ERRORS as err:
            _fail(cov, "ssvi", "all", err)
    snap.fits = {m: snap.fits[m] for m in MODELS if m in snap.fits}


def build(at, trades: pd.DataFrame, curve, cfg: SnapshotCfg, proxy, models=MODELS, perp=None) -> Snapshot:
    """Snapshot at ``at`` from prints in (at - window_h, at]; never raises on bad data (see module docstring).

    ``proxy`` is a ``costs.spread_proxy`` table (None: one-sided strikes are left unshifted). ``models`` restricts
    the fitted models (all four by default). ``perp`` is the perp close series (:func:`perp_series`, covering the
    window up to ``at``) that moves each print's forward; None holds F at the curve's value. ``coverage`` holds: ``usable``, ``expiries_seen``, ``expiries_kept``,
    ``strikes_kept``, ``n_prints``, ``iv_field_zero`` (prints dropped for Deribit ``iv`` <= 0, also in ``dropped``),
    ``one_sided_adjusted`` (prints shifted), ``one_sided_unadjusted`` (one-sided
    prints left unshifted because ``proxy`` is None or empty), ``dropped`` (print-level reasons:
    clean's plus ``wide_k`` and ``iv_nan_after_shift``), ``expiry_reasons`` (expiry -> ``T_lt_2d`` /
    ``one_side_of_F`` / ``lt_5_strikes``) and ``fit_failures`` (model -> expiry or ``"all"`` -> message).
    """
    at = _utc(at)
    cov = {"usable": False, "expiries_seen": 0, "expiries_kept": 0, "strikes_kept": 0, "n_prints": 0,
           "iv_field_zero": 0,
           "one_sided_adjusted": 0, "one_sided_unadjusted": 0, "dropped": Counter(), "expiry_reasons": {}, "fit_failures": {}}
    snap = Snapshot(at=at, coverage=cov)
    if trades is None or trades.empty:
        return snap
    hi = int(at.timestamp() * 1000)
    win = trades[(trades["timestamp"] > hi - cfg.window_h * 3_600_000) & (trades["timestamp"] <= hi)]
    kept, dropped = clean(win, curve, perp, at)
    cov["dropped"].update(dropped)
    cov["iv_field_zero"] = dropped["iv_field_zero"]
    if kept.empty:
        return snap
    parts = []
    for e in sorted(kept["expiry"].unique()):
        e = pd.Timestamp(e)
        cov["expiries_seen"] += 1
        F, src = curve(e)
        snap.forwards[e], snap.forward_source[e] = float(F), src
        T = _T(e, at)
        if T < MIN_T:
            cov["expiry_reasons"][e] = "T_lt_2d"
            continue
        g, atm, why = _prepare(kept[kept["expiry"] == e], T, at, cfg, proxy, cov)
        if g is None:
            cov["expiry_reasons"][e] = why
            continue
        snap.T[e], snap.atm_vol[e] = T, atm
        snap.slices.append(ssvi.Slice(T, g["k"].to_numpy(), g["sigma"].to_numpy() ** 2 * T, g["weight"].to_numpy()))
        parts.append(g)
        cov["expiries_kept"] += 1
        cov["strikes_kept"] += int(g["strike"].nunique())
        cov["n_prints"] += len(g)
    if not parts:
        return snap
    snap.prints = pd.concat(parts)
    _fit(snap, models, cov)
    cov["usable"] = bool(snap.fits)
    return snap


def model_iv(snap: Snapshot, model: str, expiry, k) -> np.ndarray:
    """IV of ``model`` at log-moneyness ``k`` for a fitted ``expiry`` (w held at the snapshot's T)."""
    k = np.asarray(k, dtype=float)
    T = snap.T[expiry]
    f = snap.fits[model]
    if model == "ssvi":
        w = f.w(k, T)
    elif model == "svi":
        w = f[expiry].w(k)
    elif model == "spline":
        w = np.maximum(f[expiry](k), 0.0)  # a negative spline variance scores as zero vol
    elif model == "sabr":
        F = snap.forwards[expiry]
        return np.asarray(sabr.implied_vol(F, F * np.exp(k), T, *f[expiry]), dtype=float)
    else:
        raise ValueError(f"unknown model {model!r}")
    return np.sqrt(np.asarray(w, dtype=float) / T)


def _rmse(snap: Snapshot, p: pd.DataFrame, target: np.ndarray) -> dict[str, float]:
    """IV RMSE per model of ``target`` at the prints' k, over expiries that model fitted (finite values only)."""
    out = {}
    for m in snap.fits:
        err = []
        for e, g in p.groupby("expiry"):
            e = pd.Timestamp(e)
            if m != "ssvi" and e not in snap.fits[m]:
                continue
            d = model_iv(snap, m, e, g["k"].to_numpy()) - target[p.index.get_indexer(g.index)]
            err.append(d[np.isfinite(d)])
        err = np.concatenate(err) if err else np.array([])
        if err.size:
            out[m] = float(np.sqrt(np.mean(err**2)))
    return out


def _in_range(snap: Snapshot, kept: pd.DataFrame) -> pd.DataFrame:
    if kept.empty:
        return kept
    p = kept[kept["expiry"].isin(list(snap.T))]
    if p.empty:
        return p
    lim = p["expiry"].map({e: K_SD * a * math.sqrt(snap.T[e]) for e, a in snap.atm_vol.items()})
    return p[np.abs(p["k"]) <= lim].reset_index(drop=True)


def score_oos(snap_t: Snapshot, trades_next: pd.DataFrame, curve_next, perp=None, at_next=None) -> dict[str, float]:
    """IV RMSE per model of the t+1 prints (cleaned, as given) against the frozen ``snap_t`` surface.

    k is recomputed against ``curve_next`` (built at ``at_next``, default ``snap_t.at`` + 1 h; with ``perp`` each
    print's F moves with the perp anchored at ``at_next``); only expiries fitted at t and |k| <= 3 sigma_ATM sqrt(T) (sigma_ATM, T
    from ``snap_t``) are scored. Raw prints are the target (no one-sided shift). Empty dict if nothing to score.
    """
    if not snap_t.fits:
        return {}
    at_next = snap_t.at + pd.Timedelta(hours=1) if at_next is None else _utc(at_next)
    kept, _ = clean(trades_next, curve_next, perp, at_next)
    p = _in_range(snap_t, kept)
    return _rmse(snap_t, p, p["sigma"].to_numpy()) if len(p) else {}


def mark_iv_rmse(snap: Snapshot, trades: pd.DataFrame, perp=None) -> dict[str, float]:
    """IV RMSE per model against IVs inverted from ``mark_price`` with the snapshot's forwards (OTM leg, per-print F
    as in ``clean``, anchored at ``snap.at``). Prints failing ``clean`` or with a non-invertible mark are skipped.
    Empty dict if none."""
    if not snap.fits or trades is None or trades.empty:
        return {}
    kept, _ = clean(trades, lambda e: (snap.forwards.get(pd.Timestamp(e), float("nan")), ""), perp, snap.at)
    p = _in_range(snap, kept)
    if p.empty:
        return {}
    sig, _, _ = _otm_iv(p["mark_price"], p["F"], p["strike"], p["T_trade"], p["opt_kind"])
    p = p[np.isfinite(sig)].reset_index(drop=True)
    return _rmse(snap, p, sig[np.isfinite(sig)]) if len(p) else {}


def _scaled(curve, f: float):
    return lambda e: (curve(e)[0] * f, curve(e)[1])


def forward_sensitivity(at, trades: pd.DataFrame, cfg: SnapshotCfg, bump: float = 0.01, curve=None,
                        proxy=None, perp=None) -> pd.DataFrame:
    """IV shift per 1% forward error, per expiry and signed moneyness bucket k / (sigma_ATM sqrt T).

    Rebuilds the snapshot (SSVI only) with every F scaled by 1 + bump and 1 - bump. ``iv_per_pct`` is the mean over
    prints of (sigma_up - sigma_down) / (2 bump * 100) for the market IV; ``ssvi_per_pct`` the same for the SSVI
    IV at the print's strike (k against each build's own F), NaN if either SSVI fit failed. Buckets use the base
    build's k and sigma_ATM; a print is counted only if all three builds keep it. With ``curve`` None the curve
    comes from :func:`curve_for` and ``perp`` from :func:`load_perp` over the window; ``proxy`` defaults to
    ``costs.spread_proxy`` over the given prints at or before ``at``.
    """
    at = _utc(at)
    trades = trades.reset_index(drop=True)
    if curve is None:
        cur = str(trades["instrument_name"].iloc[0]).split("-")[0]
        curve = curve_for(at, cur)
        if perp is None:
            perp = load_perp(cur, at - pd.Timedelta(hours=cfg.window_h + 1), at)
    if proxy is None:
        proxy = costs.spread_proxy(forward._parsed(trades[trades["timestamp"] <= int(at.timestamp() * 1000)]), curve)
    b = {name: build(at, trades, c, cfg, proxy, models=("ssvi",), perp=perp)
         for name, c in (("base", curve), ("up", _scaled(curve, 1 + bump)), ("dn", _scaled(curve, 1 - bump)))}
    cols = ["expiry", "T_days", "m_lo", "m_hi", "n", "iv_per_pct", "ssvi_per_pct"]
    if any(s.prints.empty for s in b.values()):
        return pd.DataFrame(columns=cols)
    j = b["base"].prints[["expiry", "strike", "k", "sigma"]]
    for s in ("up", "dn"):
        j = j.join(b[s].prints[["k", "sigma"]].rename(columns=lambda c, s=s: f"{c}_{s}"), how="inner")
    j = j[j["expiry"].isin(list(b["base"].T))]
    scale = 2 * bump * 100
    j["d_iv"] = (j["sigma_up"] - j["sigma_dn"]) / scale
    j["d_ssvi"] = np.nan
    if all("ssvi" in s.fits for s in b.values()):
        for e, g in j.groupby("expiry"):
            e = pd.Timestamp(e)
            if e in b["up"].T and e in b["dn"].T:
                j.loc[g.index, "d_ssvi"] = (model_iv(b["up"], "ssvi", e, g["k_up"]) -
                                            model_iv(b["dn"], "ssvi", e, g["k_dn"])) / scale
    base = b["base"]
    j["m"] = j["k"] / j["expiry"].map({e: base.atm_vol[e] * math.sqrt(base.T[e]) for e in base.T})
    edges = np.asarray(SENS_EDGES)
    j["mb"] = np.digitize(j["m"], edges) - 1
    j = j[(j["mb"] >= 0) & (j["mb"] < len(edges) - 1)]
    rows = []
    for (e, mb), g in j.groupby(["expiry", "mb"]):
        e = pd.Timestamp(e)
        rows.append({"expiry": e, "T_days": base.T[e] * 365, "m_lo": edges[mb], "m_hi": edges[mb + 1], "n": len(g),
                     "iv_per_pct": float(g["d_iv"].mean()), "ssvi_per_pct": float(g["d_ssvi"].mean())})
    return pd.DataFrame(rows, columns=cols)
