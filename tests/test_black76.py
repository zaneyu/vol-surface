import numpy as np
import pytest

from volsurface.black76 import greeks_usd, implied_vol, price_coin, price_usd


def test_atm_hand_value():
    assert price_usd(100, 100, 1.0, 0.2, "C") == pytest.approx(7.965567455405804, rel=1e-9)


def test_put_call_parity():
    F, K, T, s = 95_000, 100_000, 0.1, 0.55
    assert price_usd(F, K, T, s, "C") - price_usd(F, K, T, s, "P") == pytest.approx(F - K, abs=1e-6)


def test_coin_is_usd_over_F():
    assert price_coin(95e3, 1e5, 0.1, 0.55, "C") == pytest.approx(price_usd(95e3, 1e5, 0.1, 0.55, "C") / 95e3)


def test_vectorized():
    out = price_usd(np.array([100.0, 100.0]), np.array([90.0, 110.0]), 0.5, 0.3, "C")
    assert out.shape == (2,) and out[0] > out[1]


@pytest.mark.parametrize("K,s", [(9.5e4, 0.05), (9e4, 0.5), (8e4, 2.0)])
def test_iv_round_trip(K, s):
    assert implied_vol(price_coin(1e5, K, 0.08, s, "P"), 1e5, K, 0.08, "P") == pytest.approx(s, abs=1e-7)


def test_iv_round_trip_call():
    assert implied_vol(price_coin(1e5, 1.1e5, 0.2, 0.6, "C"), 1e5, 1.1e5, 0.2, "C") == pytest.approx(0.6, abs=1e-7)


def test_iv_below_intrinsic_is_nan():
    assert np.isnan(implied_vol(0.0, 1e5, 9e4, 0.1, "C"))  # RF4


def test_iv_at_intrinsic_is_nan():
    assert np.isnan(implied_vol(0.1, 1e5, 9e4, 0.1, "C"))  # intrinsic is exactly 0.1 coin


def test_iv_above_upper_bound_is_nan():
    assert np.isnan(implied_vol(1.0, 1e5, 9e4, 0.1, "C"))
    assert np.isnan(implied_vol(0.9, 1e5, 9e4, 0.1, "P"))  # K/F = 0.9


@pytest.mark.parametrize("p,T", [(float("nan"), 0.1), (0.01, 0.0), (0.01, -1.0), (float("inf"), 0.1)])
def test_iv_degenerate_is_nan(p, T):
    assert np.isnan(implied_vol(p, 1e5, 1e5, T, "C"))


@pytest.mark.parametrize("kind", ["C", "P"])
def test_greeks_match_finite_differences(kind):
    F, K, T, s = 95_000.0, 100_000.0, 0.1, 0.55
    g = greeks_usd(F, K, T, s, kind)
    hF, hs, hT = 1e-4 * F, 1e-5, 1e-6
    p = lambda F_=F, T_=T, s_=s: price_usd(F_, K, T_, s_, kind)  # noqa: E731
    delta = (p(F_=F + hF) - p(F_=F - hF)) / (2 * hF)
    gamma = (p(F_=F + hF) - 2 * p() + p(F_=F - hF)) / hF**2
    vega = (p(s_=s + hs) - p(s_=s - hs)) / (2 * hs)
    theta = -(p(T_=T + hT) - p(T_=T - hT)) / (2 * hT)
    vanna = (p(F_=F + hF, s_=s + hs) - p(F_=F + hF, s_=s - hs) - p(F_=F - hF, s_=s + hs)
             + p(F_=F - hF, s_=s - hs)) / (4 * hF * hs)
    volga = (p(s_=s + 1e-3) - 2 * p() + p(s_=s - 1e-3)) / 1e-6
    assert float(g["delta"]) == pytest.approx(delta, rel=1e-4)
    assert float(g["gamma"]) == pytest.approx(gamma, rel=1e-4)
    assert float(g["vega"]) == pytest.approx(vega, rel=1e-4)
    assert float(g["theta"]) == pytest.approx(theta, rel=1e-4)
    assert float(g["vanna"]) == pytest.approx(vanna, rel=1e-4)
    assert float(g["volga"]) == pytest.approx(volga, rel=1e-4)
    assert float(g["theta"]) < 0
