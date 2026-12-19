import math

import numpy as np
import pandas as pd
import pytest

from volsurface import black76
from volsurface.attribution import step
from volsurface.instruments import Instrument
from volsurface.ledger import Position, contracts_to_neutralize, hedge_delta, trade_perp, value_usd

YEAR_S = 365 * 86400
T0 = pd.Timestamp("2025-01-01 08:00", tz="UTC")
EXP = T0 + pd.Timedelta(days=30)
TERMS = ("delta", "gamma", "theta", "vega", "vanna", "volga", "carry", "residual", "hedge")


def test_attribution_reconciles():
    b = 0.07
    c = Instrument("BTC", EXP, 104_000.0, "C")
    p = Instrument("BTC", EXP, 96_000.0, "P")
    pos = Position(coin_balance=0.09, options=[(c, -1.5), (p, 0.7)], perp_contracts=-12_000.0, perp_entry=98_300.0)
    dt = pd.Timedelta(hours=1)
    S0, S1 = 100_000.0, 101_350.0

    def fwd(S, t):
        return S * math.exp(b * (EXP - t).total_seconds() / YEAR_S)

    def iv0(i):
        return 0.55 + 0.3 * (i.strike / 1e5 - 1) ** 2

    def iv1(i):
        return iv0(i) + (0.012 if i.kind == "C" else -0.004)

    out = step(pos, S0, S1, fwd(S0, T0), fwd(S1, T0 + dt), iv0, iv1, dt, T0)
    assert set(out) == {*TERMS, "total"}
    v0 = value_usd(pos, S0, lambda e, S: fwd(S, T0), iv0, T0)
    v1 = value_usd(pos, S1, lambda e, S: fwd(S, T0 + dt), iv1, T0 + dt)
    assert out["total"] == pytest.approx(v1 - v0, abs=1e-9)
    assert out["total"] == pytest.approx(sum(out[k] for k in TERMS), abs=1e-9)
    assert out["hedge"] == pytest.approx((0.09 - 12_000.0 / 98_300.0) * (S1 - S0), abs=1e-9)


def _scaled_residual(eps, dsig):
    """Residual of one step with dS ~ eps, dsigma ~ eps, dt ~ eps^2 at basis b = 0.08 (non-zero conversion drift)."""
    b = 0.08
    pos = Position(coin_balance=0.05, options=[(Instrument("BTC", EXP, 104_000.0, "C"), -1.5),
                                               (Instrument("BTC", EXP, 96_000.0, "P"), 0.7)],
                   perp_contracts=-8_000.0, perp_entry=99_000.0)
    dt = pd.Timedelta(days=1) * eps**2
    S0, S1 = 100_000.0, 100_000.0 + 2_000.0 * eps

    def fwd(S, t):
        return S * math.exp(b * (EXP - t).total_seconds() / YEAR_S)

    def iv0(i):
        return 0.55 + 0.3 * (i.strike / 1e5 - 1) ** 2

    def iv1(i):
        return iv0(i) + eps * (dsig if i.kind == "C" else -0.5 * dsig)

    out = step(pos, S0, S1, fwd(S0, T0), fwd(S1, T0 + dt), iv0, iv1, dt, T0)
    assert out["total"] == pytest.approx(sum(out[k] for k in TERMS), abs=1e-9)
    return out["residual"]


@pytest.mark.parametrize("dsig", [0.0, 0.03])
def test_residual_is_third_order(dsig):
    """Each 10x shrink of eps must shrink the residual ~1000x (third order). A missing or wrong first/second-order
    term (delta, gamma, theta, vega, vanna, volga, carry) would leave a 10x or 100x shrink."""
    r = [abs(_scaled_residual(eps, dsig)) for eps in (1.0, 0.1, 0.01)]
    assert r[0] > 0
    assert r[1] < 3e-3 * r[0] and r[2] < 3e-3 * r[1], r


# ---- planted GBM: S0=100k, sigma_imp=0.6, sigma_real=0.4, 30 days, 5-minute hedges, 200 paths ----

S_INIT, SIG_IMP, SIG_REAL, N_PATHS = 100_000.0, 0.6, 0.4, 200
DT = pd.Timedelta(minutes=5)
N_STEPS = int(pd.Timedelta(days=30) / DT)
DT_Y = DT.total_seconds() / YEAR_S
CALL = Instrument("BTC", EXP, S_INIT, "C")
PUT = Instrument("BTC", EXP, S_INIT, "P")
LEGS = [(CALL, -1.0), (PUT, -1.0)]


def _iv(_inst):
    return SIG_IMP


def _F(_expiry, S):  # basis 0: F = S
    return S


def _paths(seed):
    z = np.random.default_rng(seed).standard_normal((N_STEPS, N_PATHS))
    logS = np.vstack([np.zeros(N_PATHS), np.cumsum(SIG_REAL * math.sqrt(DT_Y) * z - 0.5 * SIG_REAL**2 * DT_Y, 0)])
    return S_INIT * np.exp(logS)


def _simulate(seed, coin_margined):
    """Per-path cumulative P&L, gamma, theta and the planted integrals, both hedged every 5 minutes.

    USD-linear: premium in USD, hedge in units of the underlying. Coin-margined: premium held in coin, hedged with
    the inverse perp through ``Position`` / ``trade_perp``.
    """
    S = _paths(seed)
    acc = {k: np.zeros(N_PATHS) for k in ("pnl", "gamma", "theta", "planted", "planted_gamma")}
    if coin_margined:
        prem = sum(black76.price_coin(S_INIT, i.strike, 30 / 365, SIG_IMP, i.kind) for i, _ in LEGS)
        pos = Position(coin_balance=np.full(N_PATHS, prem), options=LEGS, perp_contracts=np.zeros(N_PATHS),
                       perp_entry=np.full(N_PATHS, S_INIT))
        start = value_usd(pos, S[0], _F, _iv, T0)
    else:
        pos = Position(coin_balance=0.0, options=LEGS)
    for k in range(N_STEPS):
        t = T0 + k * DT
        if coin_margined:
            pos = trade_perp(pos, contracts_to_neutralize(hedge_delta(pos, S[k], _F, _iv, t), S[k]), S[k], 0.0)
        r = step(pos, S[k], S[k + 1], S[k], S[k + 1], _iv, _iv, DT, t)
        acc["pnl"] += r["total"]
        if not coin_margined:  # hold -(option delta) units of underlying
            acc["pnl"] -= hedge_delta(pos, S[k], _F, _iv, t) * (S[k + 1] - S[k])
        acc["gamma"] += r["gamma"]
        acc["theta"] += r["theta"]
        T = (EXP - t).total_seconds() / YEAR_S
        g = sum(black76.greeks_usd(S[k], i.strike, T, SIG_IMP, i.kind)["gamma"] for i, _ in LEGS)
        acc["planted"] += 0.5 * g * S[k] ** 2 * (SIG_IMP**2 - SIG_REAL**2) * DT_Y
        acc["planted_gamma"] -= 0.5 * g * S[k] ** 2 * SIG_REAL**2 * DT_Y
    if coin_margined:
        acc["end_minus_start"] = value_usd(pos, S[-1], _F, _iv, EXP) - start
    return acc


def _ratios(acc):
    planted = acc["planted"].mean()
    return {
        "pnl": acc["pnl"].mean() / planted,
        "gamma+theta": (acc["gamma"] + acc["theta"]).mean() / planted,
        "gamma": acc["gamma"].mean() / acc["planted_gamma"].mean(),
    }


def _check_bands(acc):
    assert (acc["gamma"] <= 0).all() and (acc["theta"] > 0).all()  # short: gamma < 0, theta > 0
    for name, ratio in _ratios(acc).items():
        assert abs(ratio - 1) < 0.10, (name, ratio)


@pytest.fixture(scope="module")
def usd_linear():
    return _simulate(1, coin_margined=False)


def test_planted_gbm_usd_linear(usd_linear):
    _check_bands(usd_linear)


def test_planted_gbm_coin_margined(usd_linear):
    acc = _simulate(1, coin_margined=True)
    _check_bands(acc)
    np.testing.assert_allclose(acc["pnl"], acc["end_minus_start"], rtol=0, atol=1e-6)
    # with basis 0 the inverse-perp hedge on the coin ledger replicates the linear hedge path by path
    np.testing.assert_allclose(acc["pnl"], usd_linear["pnl"], rtol=0, atol=1e-6)
