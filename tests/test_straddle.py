import math

import numpy as np
import pandas as pd
import pytest

from volsurface import black76, costs, periods, straddle
from volsurface.attribution import TERMS
from volsurface.periods import HoldoutLocked
from volsurface.snapshot import Snapshot
from volsurface.ssvi import SSVIParams

YEAR_S = 365 * 86400
HOUR = pd.Timedelta(hours=1)
AT = pd.Timestamp("2025-03-03 08:00", tz="UTC")


def flat_ssvi(sigma):
    """SSVI with eta = 0: w(k, T) = theta(T) = sigma^2 T exactly (theta linear in T through the origin)."""
    return SSVIParams(theta={0.01: sigma**2 * 0.01, 1.0: sigma**2}, rho=0.0, eta=0.0, gamma=0.5)


def snap_for(at, expiry, sigma, strikes):
    prints = pd.DataFrame({"expiry": [expiry] * len(strikes), "strike": [float(k) for k in strikes]})
    return Snapshot(at=at, fits={"ssvi": flat_ssvi(sigma)}, prints=prints)


def const_curve(F):
    return lambda e: (F, "interp")


def name(expiry, K, kind):
    return f"BTC-{expiry.day}{expiry.strftime('%b').upper()}{expiry.strftime('%y')}-{int(K)}-{kind}"


# ---------------------------------------------------------------------------------------------------- pick_expiry


def test_pick_expiry_window():
    e = {d: AT + pd.Timedelta(days=d) for d in (20, 21, 35, 36)}
    assert straddle.pick_expiry(AT, [e[20]]) is None
    assert straddle.pick_expiry(AT, [e[36], e[21], e[20]]) == e[21]
    assert straddle.pick_expiry(AT, [e[36]]) is None
    assert straddle.pick_expiry(AT, [e[35], e[36]]) == e[35]
    assert straddle.pick_expiry(AT, []) is None


# ---------------------------------------------------------------------------------------------------- entry


def _proxy(edge):
    df = pd.DataFrame({"m_bucket": [0], "t_bucket": [2], "m_lo": [0.0], "m_hi": [0.5], "t_lo": [21.0],
                       "t_hi": [35.0], "median_coin": [edge], "median_frac": [0.05], "n": [500]})
    df.attrs["pooled_median_coin"] = edge
    return df


def test_fill_rule_sells_below_model_by_proxy():
    expiry = AT + pd.Timedelta(days=28)
    F, sigma = 101_000.0, 0.55
    snap = snap_for(AT, expiry, sigma, [90_000, 95_000, 100_000, 105_000, 110_000])
    T = (expiry - AT).total_seconds() / YEAR_S
    e0 = straddle.entry(AT, snap, const_curve(F), _proxy(0.002), 0.0)
    e1 = straddle.entry(AT, snap, const_curve(F), _proxy(0.002), 1.0)
    e2 = straddle.entry(AT, snap, const_curve(F), _proxy(0.002), 2.0)
    assert e1.expiry == expiry and e1.strike == 100_000.0  # nearest listed strike to F
    for kind in ("C", "P"):
        model = black76.price_coin(F, 100_000.0, T, sigma, kind)
        assert e0.model[kind] == pytest.approx(model, rel=1e-12)
        assert e0.fill[kind] == pytest.approx(model, rel=1e-12)
        assert e1.fill[kind] == pytest.approx(model - 0.002, rel=1e-12)  # sold BELOW model by 1x the proxy
        assert e2.fill[kind] == pytest.approx(model - 0.004, rel=1e-12)
    assert e1.premium_coin == pytest.approx(e1.fill["C"] + e1.fill["P"])
    assert e1.premium_usd == pytest.approx(e1.premium_coin * F)  # coin x F, spec pricing convention
    assert e1.fee_coin == pytest.approx(sum(costs.option_fee_coin(1.0, e1.fill[k], AT) for k in "CP"))
    assert math.isnan(e1.nearest_trade_gap)  # no trades given


def test_entry_nearest_trade_gap_within_one_hour():
    expiry = AT + pd.Timedelta(days=28)
    snap = snap_for(AT, expiry, 0.5, [95_000, 100_000, 105_000])
    ms = lambda t: int(t.timestamp() * 1000)  # noqa: E731
    trades = pd.DataFrame({
        "instrument_name": [name(expiry, 100_000, "C"), name(expiry, 100_000, "C"), name(expiry, 100_000, "P"),
                            name(expiry, 100_000, "P")],
        "timestamp": [ms(AT + pd.Timedelta(minutes=40)), ms(AT - pd.Timedelta(minutes=10)),
                      ms(AT + pd.Timedelta(minutes=61)), ms(AT - pd.Timedelta(minutes=5))],
        "price": [0.05, 0.06, 0.07, 0.08],
        "block_trade_id": [None, None, None, "B1"],  # the block put print is excluded
        "combo_id": [None, None, None, None],
    })
    e = straddle.entry(AT, snap, const_curve(100_000.0), None, 0.0, trades=trades)
    assert e.trade_gaps["C"] == pytest.approx(e.fill["C"] - 0.06)  # nearest in time: 10 min before
    assert math.isnan(e.trade_gaps["P"])  # 61 min is outside +-1 h; the other print is a block trade
    assert e.nearest_trade_gap == pytest.approx(e.trade_gaps["C"])


# ---------------------------------------------------------------------------------------------------- synthetic market


class PlantedMarket:
    """GBM spot = forward (basis 0), hourly candles closing 1 minute before each hour, delivery = S(expiry). The perp
    equals spot unless ``perp_basis`` sets the amplitude of a time-varying perp/spot basis.

    ``snapshots``/``curves`` serve a flat SSVI at ``sigma_imp`` and F = spot. Strikes every 1000 USD."""

    def __init__(self, seed, sigma_real=0.6, sigma_imp=0.6, days=21, S0=100_000.0, perp_basis=0.0):
        rng = np.random.default_rng(seed)
        self.expiry = AT + pd.Timedelta(days=days)
        n = days * 24
        dt = 1 / (365 * 24)
        z = rng.standard_normal(n)
        logS = np.concatenate([[0.0], np.cumsum(sigma_real * math.sqrt(dt) * z - 0.5 * sigma_real**2 * dt)])
        self.hours = pd.date_range(AT, self.expiry, freq="h")
        self.S = pd.Series(S0 * np.exp(logS), index=self.hours)
        self.sigma_imp = sigma_imp
        self.perp_basis = perp_basis
        self.strikes = np.arange(round(S0 / 1000) * 1000 - 20_000, round(S0 / 1000) * 1000 + 20_001, 1000)

    def load_candles(self, instrument, start, end, outcome_end=None):
        wave = 1 + self.perp_basis * np.sin(np.arange(len(self.S)) / 7.0)  # time-varying perp/spot basis
        px = self.S * wave if instrument.endswith("PERPETUAL") else self.S
        ts = (self.hours - pd.Timedelta(minutes=1)).as_unit("ms").asi8
        return pd.DataFrame({"timestamp": ts, "close": px.to_numpy()})

    def load_delivery(self, currency, start, end, outcome_end=None):
        return pd.DataFrame({"date": [str(self.expiry.date())], "delivery_price": [float(self.S.iloc[-1])]})

    def load_trades(self, currency, start, end, outcome_end=None, kind="option"):
        return pd.DataFrame()

    def snapshots(self, t):
        return snap_for(t, self.expiry, self.sigma_imp, self.strikes)

    def curves(self, t):
        return const_curve(float(self.S[t]))


def _zero_costs(monkeypatch):
    monkeypatch.setattr(costs, "option_fee_coin", lambda *a, **k: 0.0)
    monkeypatch.setattr(costs, "delivery_fee_coin", lambda *a, **k: 0.0)
    monkeypatch.setattr(costs, "perp_fee_usd", lambda *a, **k: 0.0)
    monkeypatch.setattr(costs, "hedge_slippage_usd", lambda *a, **k: 0.0)


def _run(m, rule=("interval", 1), mult=0.0, proxy=None, **kw):
    return straddle.run(AT, rule, mult, m.snapshots, m.curves, proxy, market=m, **kw)


def test_run_on_planted_constant_vol_market_has_small_pnl(monkeypatch):
    _zero_costs(monkeypatch)
    norms = []
    for seed in range(50):
        r = _run(PlantedMarket(seed))
        assert isinstance(r, straddle.Result)
        assert r.fees == 0.0 and r.slippage == 0.0
        norms.append(r.pnl_norm)
    norms = np.array(norms)
    assert abs(norms.mean()) < 0.05
    # hourly hedging error: baseline sd ~0.040; a hedge delta missing the coin-premium term gives sd ~0.138
    assert norms.std() < 0.08


def test_run_short_straddle_loses_when_realized_exceeds_implied(monkeypatch):
    _zero_costs(monkeypatch)
    pnl = [_run(PlantedMarket(s, sigma_real=0.9, sigma_imp=0.5)).pnl_norm for s in range(10)]
    assert np.mean(pnl) < -0.3
    r = _run(PlantedMarket(0, sigma_real=0.9, sigma_imp=0.5))
    assert r.attribution["gamma"] < 0 < r.attribution["theta"]


def test_pnl_reconciles_to_attribution_and_costs():
    m = PlantedMarket(3, perp_basis=0.001)  # perp trades up to 10 bp off spot: a basis effect at each hedge
    r = _run(m, rule=("interval", 4), mult=1.0, proxy=_proxy(0.001), ticks=5)
    assert set(r.attribution) == {*TERMS, "total"}
    assert r.attribution["total"] == pytest.approx(sum(r.attribution[k] for k in TERMS), abs=1e-6)
    assert r.fees > 0 and r.slippage > 0 and abs(r.basis_usd) > 1.0
    assert r.spread_usd < 0  # mult 1x of a positive proxy sells below model
    assert r.pnl_usd == pytest.approx(r.attribution["total"] + r.spread_usd - r.fees - r.slippage + r.basis_usd,
                                      abs=1e-6)
    assert r.pnl_norm == pytest.approx(r.pnl_usd / r.premium_usd)
    assert r.delivery_price == pytest.approx(m.S.iloc[-1])
    assert len(r.perp_path) == r.hours and r.perp_path[0] != 0  # perp held over each hour, hedged at entry


def test_band_rule_hedges_less_often_than_hourly(monkeypatch):
    _zero_costs(monkeypatch)
    m = PlantedMarket(1)
    hourly, band = _run(m, ("interval", 1)), _run(m, ("band", 0.2))
    daily = _run(m, ("interval", 24))
    assert 1 <= band.n_hedges < hourly.n_hedges
    assert daily.n_hedges <= 21  # entry + once a day
    assert hourly.n_hedges > 400


def test_stale_iv_hour_holds_previous_iv(monkeypatch):
    _zero_costs(monkeypatch)
    m = PlantedMarket(2)
    holes = {AT + 5 * HOUR, AT + 6 * HOUR}

    def snaps(t):
        s = m.snapshots(t)
        if t in holes:
            s.fits = {}
        return s

    r = straddle.run(AT, ("interval", 1), 0.0, snaps, m.curves, None, market=m)
    assert r.stale_iv_hours == 2


def test_run_records_non_finite_premium_as_missing(monkeypatch):
    m = PlantedMarket(0)
    monkeypatch.setattr(straddle, "_ssvi_sigma", lambda *a: float("nan"))
    r = _run(m)
    assert isinstance(r, straddle.Missing) and r.reason == "bad_premium"


def test_run_records_missing_day_with_reason():
    m = PlantedMarket(0, days=40)  # only a 40-day expiry is listed: no 21-35 day expiry
    r = _run(m)
    assert isinstance(r, straddle.Missing) and r.reason == "no_expiry_21_35d"


def test_matched_vrp_uses_own_tenor(monkeypatch):
    expiry = AT + pd.Timedelta(days=28)
    snap = snap_for(AT, expiry, 0.5, [100_000])
    snap.forwards = {expiry: 100_000.0}
    seen = {}

    def fake_rv(instrument, start, end):
        seen.update(instrument=instrument, start=start, end=end)
        return 0.16

    monkeypatch.setattr(straddle.realized, "rv", fake_rv)
    v = straddle.matched_vrp(AT, expiry, snap)
    assert v == pytest.approx(0.25 - 0.16, abs=2e-3)
    assert seen == {"instrument": "BTC_USDC", "start": AT, "end": expiry}


def test_hedge_rules_from_candidates():
    rules = straddle.hedge_rules()
    assert {("interval", 1), ("interval", 4), ("interval", 24)} <= {tuple(r) for r in rules}
    assert {("band", 0.05), ("band", 0.1), ("band", 0.2)} <= {tuple(r) for r in rules}


# ---------------------------------------------------------------------------------------------------- RF5 lock


def _write(root, sub, day, df):
    d = root / periods.split_of(day) / sub
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / f"{day.date()}.parquet")


def _synthetic_store(root, start, expiry):
    """Hourly USDC and perp candles from start - 1 day to expiry, and the delivery price at expiry."""
    for day in pd.date_range(start.normalize() - pd.Timedelta(days=1), expiry.normalize(), freq="D"):
        hours = pd.date_range(day, day + pd.Timedelta(hours=23), freq="h")
        ts = (hours - pd.Timedelta(minutes=1)).as_unit("ms").asi8
        px = 100_000.0 + 50.0 * np.sin(np.arange(len(hours)))
        for inst in ("BTC_USDC", "BTC-PERPETUAL"):
            _write(root, f"candles/{inst}", day, pd.DataFrame({"timestamp": ts, "close": px}))
    _write(root, "delivery/BTC", expiry.normalize(),
           pd.DataFrame({"date": [str(expiry.date())], "delivery_price": [100_500.0], "currency": ["BTC"]}))


def test_run_reads_settlement_through_lock(locked, monkeypatch):
    root = locked / "data"
    monkeypatch.setenv("VOLSURFACE_DATA", str(root))
    strikes = np.arange(90_000, 110_001, 1000)

    def snaps_for(expiry):
        return lambda t: snap_for(t, expiry, 0.5, strikes)

    curves = lambda t: const_curve(100_000.0)  # noqa: E731
    ok_at = pd.Timestamp("2025-10-26 08:00", tz="UTC")
    ok_exp = ok_at + pd.Timedelta(days=35)
    assert ok_exp == pd.Timestamp("2025-11-30 08:00", tz="UTC")
    _synthetic_store(root, ok_at, ok_exp)
    r = straddle.run(ok_at, ("interval", 24), 0.0, snaps_for(ok_exp), curves, None)
    assert isinstance(r, straddle.Result) and r.expiry == ok_exp and r.delivery_price == 100_500.0

    bad_at = pd.Timestamp("2025-10-28 08:00", tz="UTC")
    bad_exp = bad_at + pd.Timedelta(days=35)
    with pytest.raises(HoldoutLocked):
        straddle.run(bad_at, ("interval", 24), 0.0, snaps_for(bad_exp), curves, None)
