import math

import pandas as pd
import pytest

from volsurface import black76
from volsurface.instruments import Instrument
from volsurface.ledger import Position, contracts_to_neutralize, hedge_delta, trade_perp, value_usd

T0 = pd.Timestamp("2025-01-01 08:00", tz="UTC")
EXP = pd.Timestamp("2025-01-31 08:00", tz="UTC")
YEAR_S = 365 * 86400
B = 0.08  # annualized basis, so dF/dS = F/S matters


def _T(t=T0):
    return (EXP - t).total_seconds() / YEAR_S


def F_of(expiry, S):
    return S * math.exp(B * (expiry - T0).total_seconds() / YEAR_S)


def iv_of(inst):
    return 0.6 + 0.2 * (inst.strike / 1e5 - 1.0)


CALL = Instrument("BTC", EXP, 105_000.0, "C")
PUT = Instrument("BTC", EXP, 105_000.0, "P")


def _short_straddle(S=100_000.0, perp=0.0, entry=1.0):
    F = F_of(EXP, S)
    prem = sum(black76.price_coin(F, i.strike, _T(), iv_of(i), i.kind) for i in (CALL, PUT))
    return Position(coin_balance=prem, options=[(CALL, -1.0), (PUT, -1.0)], perp_contracts=perp, perp_entry=entry)


@pytest.mark.parametrize("perp,entry", [(0.0, 1.0), (-25_000.0, 97_000.0), (40_000.0, 103_000.0)])
def test_hedge_delta_matches_finite_difference(perp, entry):
    pos = _short_straddle(perp=perp, entry=entry)
    S, h = 100_000.0, 100_000.0 * 1e-4
    fd = (value_usd(pos, S + h, F_of, iv_of, T0) - value_usd(pos, S - h, F_of, iv_of, T0)) / (2 * h)
    assert hedge_delta(pos, S, F_of, iv_of, T0) == pytest.approx(fd, rel=1e-5)


def test_coin_premium_has_spot_delta():
    pos = _short_straddle()
    F = F_of(EXP, 100_000.0)
    bs = sum(-black76.greeks_usd(F, i.strike, _T(), iv_of(i), i.kind)["delta"] for i in (CALL, PUT))
    assert hedge_delta(pos, 100_000.0, F_of, iv_of, T0) == pytest.approx(pos.coin_balance + bs, rel=1e-12)


def test_value_usd_formula():
    pos = _short_straddle(perp=-30_000.0, entry=98_000.0)
    S = 101_000.0
    F = F_of(EXP, S)
    coin = pos.coin_balance - sum(black76.price_coin(F, i.strike, _T(), iv_of(i), i.kind) for i in (CALL, PUT))
    coin += -30_000.0 * (1 / 98_000.0 - 1 / S)
    assert value_usd(pos, S, F_of, iv_of, T0) == pytest.approx(S * coin, rel=1e-12)


def test_value_usd_at_expiry_is_intrinsic():
    pos = Position(coin_balance=0.0, options=[(CALL, -1.0), (PUT, 2.0)])
    S = 110_000.0
    assert value_usd(pos, S, lambda e, s: s, iv_of, EXP) == pytest.approx(-(S - 105_000.0), rel=1e-12)
    assert value_usd(pos, 100_000.0, lambda e, s: s, iv_of, EXP) == pytest.approx(2 * 5_000.0, rel=1e-12)


def test_contracts_to_neutralize():
    pos = _short_straddle(perp=-20_000.0, entry=99_000.0)
    S = 100_500.0
    d = hedge_delta(pos, S, F_of, iv_of, T0)
    dc = contracts_to_neutralize(d, S)
    assert dc == pytest.approx(-d * S)
    assert hedge_delta(trade_perp(pos, dc, S, 0.0), S, F_of, iv_of, T0) == pytest.approx(0.0, abs=1e-12)


def test_trade_perp_rules():
    p = Position(coin_balance=1.0, options=[], perp_contracts=10_000.0, perp_entry=100_000.0)
    add = trade_perp(p, 5_000.0, 90_000.0, 0.0)
    assert add.perp_contracts == 15_000.0
    assert add.perp_entry == pytest.approx(15_000.0 / (10_000.0 / 100_000.0 + 5_000.0 / 90_000.0))
    assert add.coin_balance == 1.0
    red = trade_perp(p, -4_000.0, 110_000.0, 0.0)
    assert red.perp_contracts == 6_000.0 and red.perp_entry == 100_000.0
    assert red.coin_balance == pytest.approx(1.0 + 4_000.0 * (1 / 100_000.0 - 1 / 110_000.0))
    flip = trade_perp(p, -25_000.0, 80_000.0, 0.0)
    assert flip.perp_contracts == -15_000.0 and flip.perp_entry == 80_000.0
    assert flip.coin_balance == pytest.approx(1.0 + 10_000.0 * (1 / 100_000.0 - 1 / 80_000.0))
    fee = trade_perp(p, 5_000.0, 90_000.0, 3.0)
    assert fee.coin_balance == pytest.approx(1.0 - 3.0 / 90_000.0)
    opened = trade_perp(Position(0.0, []), -7_000.0, 95_000.0, 0.0)
    assert opened.perp_contracts == -7_000.0 and opened.perp_entry == 95_000.0


@pytest.mark.parametrize("dc", [-15_000.0, 12_000.0, 60_000.0, 40_000.0])  # increase, reduce, flip, to flat
def test_trade_perp_value_continuous(dc):
    pos = _short_straddle(perp=-40_000.0, entry=97_500.0)
    S = 100_700.0
    before = value_usd(pos, S, F_of, iv_of, T0)
    after = value_usd(trade_perp(pos, dc, S, 0.0), S, F_of, iv_of, T0)
    assert after == pytest.approx(before, abs=1e-9)
