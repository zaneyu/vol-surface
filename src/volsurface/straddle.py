"""Secondary endpoint: a daily short ATM straddle, delta-hedged with the inverse perp, in a coin-margined USD ledger.

One run opens at ``at`` (08:00 UTC) and holds to expiry. Conventions:

- **Expiry.** The first listed expiry with 21 <= T <= 35 days (:func:`pick_expiry`). "Listed" means an option on it
  traded in the 24 h up to ``at`` or appears in the entry snapshot's kept prints; the strikes come from the same prints.
- **Spot S.** The ``{CUR}_USDC`` 1-minute close of the last candle fully closed by t. Deribit's index series is not
  downloaded, so the USDC spot pair stands in for the index the spec marks the ledger at. S marks the ledger and gives
  the hedge delta.
- **Forward.** Each hour ``curves(t)`` is rebuilt and ``F_of(expiry, S) = S * F_curve(expiry) / S_t``: the curve's
  basis is held fixed within the hour (``ledger`` assumes this form). If ``curves(t)`` raises ValueError the previous
  hour's F/S ratio is held and the hour is counted in ``stale_curve_hours``.
- **IV.** Sticky strike: each leg's sigma is the hour's SSVI vol at its k = ln(K/F) and T. An hour whose snapshot has no
  SSVI fit (or a non-finite vol) holds the previous hour's vol and is counted in ``stale_iv_hours``.
- **Entry** (:func:`entry`). Strike nearest F; sell 1 call and 1 put (1 coin each). Fill per leg = SSVI coin price
  - mult x ``costs.proxy_lookup`` (sold below model; floored at 0). The coin premium is credited and the option taker
  fee debited per leg. ``premium_usd = premium_coin x F`` (spec pricing convention).
- **Hedging.** At entry and then hourly the rule is checked: ``("interval", h)`` rehedges every h hours since entry;
  ``("band", f)`` rehedges when |hedge_delta| (coin) exceeds f x 2 coins, the straddle's gross notional. A rehedge
  trades ``contracts_to_neutralize`` rounded to whole perp contracts at the perp close (last fully closed candle;
  spot if there is none, counted in ``perp_missing_hours``), paying ``perp_fee_usd`` plus ``hedge_slippage_usd``
  (``ticks`` half-spread), both booked through ``ledger.trade_perp`` as coin.
- **Settlement.** The last hourly step marks at S = F = D, the delivery price. Each leg settles in coin,
  ``max(+-(D - K), 0) / D``, minus ``delivery_fee_coin``; the perp is closed at the perp close at expiry (fee and
  slippage as above).
- **P&L.** The account starts empty; ``pnl_usd`` is the final ledger (all coin) valued at D, and ``pnl_norm =
  pnl_usd / premium_usd``. Exactly, ``pnl_usd = attribution["total"] + spread_usd - fees - slippage + basis_usd``:
  ``attribution`` sums the hourly ``attribution.step`` terms; ``spread_usd = S_0 x sum(fill - model)`` is the entry
  fill below the model mark; ``fees`` and ``slippage`` are USD costs (coin debits valued at the mark S at the time);
  ``basis_usd`` is the value change from trading the perp at its own price while the ledger marks at spot (and, at the
  close, at D). Perp funding is excluded (global non-goal).
- **Lock.** Every outcome read (trades after ``at``, candles, delivery) passes ``outcome_end=expiry``, and
  ``periods.check_access(at, expiry)`` is called as soon as the expiry is known.

``snapshots(t)`` and ``curves(t)`` are callables so the caller can cache them across overlapping straddles; ``market``
is any object with the ``store`` loader signatures (``load_trades``, ``load_candles``, ``load_delivery``).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
import yaml

from volsurface import attribution, black76, costs, forward, mfiv, periods, realized, store
from volsurface.instruments import Instrument
from volsurface.ledger import Position, contracts_to_neutralize, hedge_delta, trade_perp, value_usd, year_frac
from volsurface.snapshot import CANDIDATES_PATH, Snapshot, perp_at, perp_series

HOUR = pd.Timedelta(hours=1)
LISTING_LOOKBACK = pd.Timedelta(hours=24)
TRADE_GAP_WINDOW = pd.Timedelta(hours=1)
MIN_DAYS, MAX_DAYS = 21, 35
GROSS_COIN = 2.0  # 1 call + 1 put, 1 coin each


class HedgeRule(NamedTuple):
    kind: Literal["interval", "band"]
    value: float


def hedge_rules(path: Path = CANDIDATES_PATH) -> list[HedgeRule]:
    """The hedge-rule grid from ``configs/candidates.yaml``."""
    c = yaml.safe_load(Path(path).read_text())
    return ([HedgeRule("interval", int(h)) for h in c["hedge_interval_h"]]
            + [HedgeRule("band", float(f)) for f in c["hedge_band"]])


@dataclass(frozen=True)
class Entry:
    """The sold straddle. ``model``/``proxy``/``fill``/``sigma``/``trade_gaps`` are per leg kind ("C", "P"), in coin
    except sigma. ``trade_gaps[kind]`` = fill - the nearest observed trade price of that instrument within +-1 h of
    ``at`` (block and combo prints excluded), NaN if none; ``nearest_trade_gap`` is their mean over legs that have
    one (NaN if neither)."""

    at: pd.Timestamp
    expiry: pd.Timestamp
    strike: float
    F: float
    T: float
    legs: tuple[Instrument, Instrument]
    sigma: dict
    model: dict
    proxy: dict
    fill: dict
    premium_coin: float
    premium_usd: float
    fee_coin: float
    trade_gaps: dict
    nearest_trade_gap: float


@dataclass(frozen=True)
class Missing:
    """A start with no straddle, and why (``no_ssvi_at_entry``, ``no_expiry_21_35d``, ``no_curve_at_entry``,
    ``no_spot``, ``no_delivery_price``, ``bad_premium`` (non-finite or <= 0, e.g. a non-finite SSVI vol at entry))."""

    at: pd.Timestamp
    reason: str


@dataclass
class Result:
    at: pd.Timestamp
    expiry: pd.Timestamp
    strike: float
    rule: HedgeRule
    mult: float
    entry: Entry
    pnl_usd: float
    pnl_norm: float
    premium_usd: float
    attribution: dict = field(default_factory=dict)
    fees: float = 0.0
    slippage: float = 0.0
    spread_usd: float = 0.0
    basis_usd: float = 0.0
    delivery_price: float = float("nan")
    hours: int = 0
    n_hedges: int = 0
    stale_iv_hours: int = 0
    stale_curve_hours: int = 0
    perp_missing_hours: int = 0
    perp_path: list = field(default_factory=list)  # perp USD face held over each hourly step i -> i + 1


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _ms(t: pd.Timestamp) -> int:
    return int(t.timestamp() * 1000)


def pick_expiry(at, listed_expiries) -> pd.Timestamp | None:
    """The first (earliest) expiry with 21 <= T <= 35 days from ``at``, else None."""
    at = _utc(at)
    for e in sorted({_utc(x) for x in listed_expiries}):
        if MIN_DAYS <= (e - at) / pd.Timedelta(days=1) <= MAX_DAYS:
            return e
    return None


def _clean_trades(trades: pd.DataFrame | None) -> pd.DataFrame:
    """Option prints with expiry/strike/opt_kind parsed, block and combo prints dropped (empty frame if none)."""
    if trades is None or trades.empty:
        return pd.DataFrame(columns=["timestamp", "price", "expiry", "strike", "opt_kind"])
    t = trades
    for col in ("block_trade_id", "combo_id"):
        if col in t.columns:
            t = t[t[col].isna()]
    return forward._parsed(t)


def _listing(snap: Snapshot, trades: pd.DataFrame, at: pd.Timestamp) -> dict:
    """expiry -> set of strikes, from the snapshot's kept prints and trades at or before ``at``."""
    out: dict = {}
    frames = [trades[trades["timestamp"] <= _ms(at)]] if len(trades) else []
    if snap.prints is not None and len(snap.prints):
        frames.append(snap.prints)
    for f in frames:
        for e, k in zip(f["expiry"], f["strike"], strict=True):
            out.setdefault(_utc(e), set()).add(float(k))
    return out


def _ssvi_sigma(params, K, F, T) -> float:
    return float(np.sqrt(params.w(math.log(K / F), T) / T))


def entry(at, snap: Snapshot, curve, proxy_df: pd.DataFrame | None, mult: float, *, expiry=None,
          trades: pd.DataFrame | None = None, currency: str = "BTC") -> Entry:
    """Price the short straddle at ``at`` (see the module docstring).

    ``expiry`` defaults to :func:`pick_expiry` over the listed expiries. ``trades`` (option prints, raw store frame)
    add listing evidence (prints at or before ``at``) and give the nearest-trade gap (prints within +-1 h). ``proxy_df``
    is only read when ``mult != 0``. Raises ValueError if there is no SSVI fit, no 21-35 day expiry or no strike.
    """
    at = _utc(at)
    params = snap.fits.get("ssvi")
    if params is None:
        raise ValueError(f"no SSVI fit at {at}")
    tr = _clean_trades(trades)
    listing = _listing(snap, tr, at)
    if expiry is None:
        expiry = pick_expiry(at, listing)
        if expiry is None:
            raise ValueError(f"no listed expiry with {MIN_DAYS} <= T <= {MAX_DAYS} days at {at}")
    expiry = _utc(expiry)
    strikes = sorted(listing.get(expiry, ()))
    if not strikes:
        raise ValueError(f"no listed strike for {expiry} at {at}")
    F = float(curve(expiry)[0])
    T = year_frac(expiry, at)
    K = min(strikes, key=lambda s: (abs(s - F), s))
    sigma = _ssvi_sigma(params, K, F, T)
    sigma_atm = snap.atm_vol.get(expiry) or float(np.sqrt(params.w(0.0, T) / T))
    edge = 0.0 if mult == 0 else costs.proxy_lookup(proxy_df, math.log(K / F), sigma_atm, T)
    legs = (Instrument(currency, expiry, K, "C"), Instrument(currency, expiry, K, "P"))
    model, proxy, fill, gaps = {}, {}, {}, {}
    near = tr[(tr["timestamp"] - _ms(at)).abs() <= TRADE_GAP_WINDOW.total_seconds() * 1000] if len(tr) else tr
    for leg in legs:
        kind = leg.kind
        model[kind] = float(black76.price_coin(F, K, T, sigma, kind))
        proxy[kind] = float(edge)
        fill[kind] = max(model[kind] - mult * edge, 0.0)
        m = near[(near["expiry"] == expiry) & (near["strike"] == K) & (near["opt_kind"] == kind)] if len(near) else near
        if len(m):
            i = (m["timestamp"] - _ms(at)).abs().to_numpy().argmin()
            gaps[kind] = fill[kind] - float(m["price"].iloc[i])
        else:
            gaps[kind] = float("nan")
    have = [g for g in gaps.values() if not math.isnan(g)]
    premium = fill["C"] + fill["P"]
    return Entry(at=at, expiry=expiry, strike=K, F=F, T=T, legs=legs, sigma={"C": sigma, "P": sigma}, model=model,
                 proxy=proxy, fill=fill, premium_coin=premium, premium_usd=premium * F,
                 fee_coin=sum(costs.option_fee_coin(1.0, fill[k], at) for k in fill),
                 trade_gaps=gaps, nearest_trade_gap=float(np.mean(have)) if have else float("nan"))


@dataclass(frozen=True)
class _Mark:
    """Market state of one hour: spot, forward/spot ratio of the straddle's expiry, and the legs' vols."""

    t: pd.Timestamp
    S: float
    ratio: float
    sigma: float  # both legs share the strike, hence the sticky-strike vol

    def F(self, _expiry=None) -> float:
        return self.S * self.ratio

    def F_of(self, _expiry, S) -> float:
        return S * self.ratio

    def iv_of(self, _inst) -> float:
        return self.sigma


def _should_hedge(rule: HedgeRule, hour: int, delta_coin: float) -> bool:
    if hour == 0:
        return True
    if rule.kind == "interval":
        return hour % int(rule.value) == 0
    if rule.kind == "band":
        return abs(delta_coin) > rule.value * GROSS_COIN
    raise ValueError(f"unknown hedge rule {rule!r}")


def run(at, rule, mult: float, snapshots: Callable[[pd.Timestamp], Snapshot],
        curves: Callable[[pd.Timestamp], Callable], proxy_df: pd.DataFrame | None, *, currency: str = "BTC",
        ticks: float = 1, market=store) -> "Result | Missing":
    """Backtest the straddle opened at ``at`` under hedge ``rule`` at spread multiplier ``mult`` (module docstring).

    ``curves`` is e.g. ``functools.partial(forward.curve_at, currency=...)``; ``ticks`` is the hedge half-spread in
    perp ticks. Returns :class:`Missing` with a reason when the start has no straddle.
    """
    at = _utc(at)
    rule = HedgeRule(*rule)
    snap0 = snapshots(at)
    if snap0.fits.get("ssvi") is None:
        return Missing(at, "no_ssvi_at_entry")
    pre = market.load_trades(currency, at - LISTING_LOOKBACK, at)  # nothing after `at`: default outcome_end
    expiry = pick_expiry(at, _listing(snap0, _clean_trades(pre), at))
    if expiry is None:
        return Missing(at, "no_expiry_21_35d")
    periods.check_access(at, expiry)
    if (expiry - at) % HOUR != pd.Timedelta(0):
        raise ValueError(f"start {at} is not a whole number of hours before expiry {expiry}")
    post = market.load_trades(currency, at + pd.Timedelta(milliseconds=1), at + TRADE_GAP_WINDOW, outcome_end=expiry)
    dl = market.load_delivery(currency, expiry, expiry, outcome_end=expiry)
    if dl is None or dl.empty:
        return Missing(at, "no_delivery_price")
    D = float(dl["delivery_price"].iloc[0])
    hours = pd.date_range(at, expiry, freq="h")
    n = len(hours) - 1
    t_ms = hours.as_unit("ms").asi8
    spot = perp_at(perp_series(market.load_candles(f"{currency}_USDC", at - HOUR, expiry, outcome_end=expiry)), t_ms)
    perp = perp_at(perp_series(market.load_candles(f"{currency}-PERPETUAL", at - HOUR, expiry, outcome_end=expiry)),
                   t_ms)
    if not np.isfinite(spot[0]):
        return Missing(at, "no_spot")
    try:
        curve0 = curves(at)
    except ValueError:
        return Missing(at, "no_curve_at_entry")
    frames = [f for f in (pre, post) if f is not None and len(f)]
    trades = pd.concat(frames, ignore_index=True) if frames else None
    e = entry(at, snap0, curve0, proxy_df, mult, expiry=expiry, trades=trades, currency=currency)
    if not (np.isfinite(e.premium_coin) and e.premium_coin > 0):
        return Missing(at, "bad_premium")

    S0 = float(spot[0])
    cs = costs.perp_contract_usd(currency)
    acc = {"fees": e.fee_coin * S0, "slippage": 0.0, "basis": 0.0, "hedges": 0, "perp_missing": 0}
    pos = Position(coin_balance=e.premium_coin - e.fee_coin, options=[(e.legs[0], -1.0), (e.legs[1], -1.0)])

    def trade(pos, dc, mark_S, F_of, iv_of, t, i):
        """Trade dc USD perp contracts at the hour's perp close; book fee, slippage and basis at mark S."""
        P = float(perp[i])
        if not np.isfinite(P):
            P = mark_S
            acc["perp_missing"] += 1
        fee = costs.perp_fee_usd(dc, t)
        slip = costs.hedge_slippage_usd(dc / cs, currency, P, ticks)
        v0 = value_usd(pos, mark_S, F_of, iv_of, t)
        pos = trade_perp(pos, dc, P, fee + slip)
        v1 = value_usd(pos, mark_S, F_of, iv_of, t)
        acc["fees"] += fee * mark_S / P
        acc["slippage"] += slip * mark_S / P
        acc["basis"] += v1 - v0 + (fee + slip) * mark_S / P
        return pos

    def maybe_hedge(pos, mk: _Mark, i):
        d = hedge_delta(pos, mk.S, mk.F_of, mk.iv_of, mk.t)
        if not _should_hedge(rule, i, d):
            return pos
        dc = round(contracts_to_neutralize(d, mk.S) / cs) * cs
        if dc == 0:
            return pos
        acc["hedges"] += 1
        return trade(pos, dc, mk.S, mk.F_of, mk.iv_of, mk.t, i)

    mk = _Mark(at, S0, e.F / S0, e.sigma["C"])
    pos = maybe_hedge(pos, mk, 0)
    sums = dict.fromkeys((*attribution.TERMS, "total"), 0.0)
    stale_iv = stale_curve = 0
    K = e.strike
    path = []
    for i in range(n):
        path.append(pos.perp_contracts)
        t1 = hours[i + 1]
        if i + 1 < n:
            S1 = float(spot[i + 1])
            try:
                ratio = float(curves(t1)(expiry)[0]) / S1
            except ValueError:
                ratio, stale_curve = mk.ratio, stale_curve + 1
            params = snapshots(t1).fits.get("ssvi")
            sigma = _ssvi_sigma(params, K, S1 * ratio, year_frac(expiry, t1)) if params is not None else float("nan")
            if not (np.isfinite(sigma) and sigma > 0):
                sigma, stale_iv = mk.sigma, stale_iv + 1
            nxt = _Mark(t1, S1, ratio, sigma)
        else:
            nxt = _Mark(t1, D, 1.0, mk.sigma)  # expiry: S = F = delivery price; vol irrelevant at T = 0
        a = attribution.step(pos, mk.S, nxt.S, mk.F, nxt.F, mk.iv_of, nxt.iv_of, HOUR, mk.t)
        for k in sums:
            sums[k] += a[k]
        mk = nxt
        if i + 1 < n:
            pos = maybe_hedge(pos, mk, i + 1)

    # settlement at expiry, marked at D
    coin = pos.coin_balance
    for inst, qty in pos.options:
        payoff = max(D - inst.strike, 0.0) / D if inst.kind == "C" else max(inst.strike - D, 0.0) / D
        fee = costs.delivery_fee_coin(abs(qty), payoff, expiry, expiry)
        coin += qty * payoff - fee
        acc["fees"] += fee * D
    pos = Position(coin_balance=coin, perp_contracts=pos.perp_contracts, perp_entry=pos.perp_entry)
    if pos.perp_contracts != 0:
        pos = trade(pos, -pos.perp_contracts, D, mk.F_of, mk.iv_of, expiry, n)
    pnl = float(value_usd(pos, D, mk.F_of, mk.iv_of, expiry))
    return Result(at=at, expiry=expiry, strike=K, rule=rule, mult=mult, entry=e, pnl_usd=pnl,
                  pnl_norm=pnl / e.premium_usd, premium_usd=e.premium_usd, attribution=sums, fees=acc["fees"],
                  slippage=acc["slippage"], spread_usd=S0 * sum(e.fill[k] - e.model[k] for k in e.fill),
                  basis_usd=acc["basis"], delivery_price=D, hours=n, n_hedges=acc["hedges"], stale_iv_hours=stale_iv,
                  stale_curve_hours=stale_curve, perp_missing_hours=acc["perp_missing"], perp_path=path)


def matched_vrp(at, expiry, snap: Snapshot, currency: str = "BTC") -> float:
    """SSVI implied variance at the straddle's own T (VIX construction, ``mfiv.variance_at``) minus the annualized
    realized variance of ``{CUR}_USDC`` over [at, expiry] (``realized.rv``, lock-checked with outcome_end = expiry).

    T is measured from ``snap.at``. The VIX sum is invariant to the scale of F, so a missing forward uses F = 1.
    """
    at, expiry = _utc(at), _utc(expiry)
    iv2 = mfiv.variance_at(snap.fits["ssvi"], year_frac(expiry, snap.at), snap.forwards.get(expiry, 1.0))[0]
    return float(iv2 - realized.rv(f"{currency}_USDC", at, expiry))
