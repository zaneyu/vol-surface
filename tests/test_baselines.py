import numpy as np
import pytest

from volsurface import sabr, spline

F, T = 100.0, 0.25
PLANTED = (0.6, -0.2, 1.5)


def test_sabr_recovers_planted():
    K = F * np.exp(np.linspace(-0.4, 0.4, 21))
    iv = sabr.implied_vol(F, K, T, *PLANTED)
    vega = np.ones_like(K)
    alpha, rho, nu = sabr.fit(F, K, T, iv, vega)
    for got, want in zip((alpha, rho, nu), PLANTED, strict=True):
        assert abs(got - want) <= 0.05 * abs(want)


def test_sabr_atm_limit():
    alpha, rho, nu = PLANTED
    expected = alpha * (1 + (rho * nu * alpha / 4 + (2 - 3 * rho**2) * nu**2 / 24) * T)
    got = sabr.implied_vol(F, np.array([F, F * (1 + 1e-12)]), T, alpha, rho, nu)
    assert got == pytest.approx(expected, rel=1e-9)


def test_spline_interpolates_smooth_data():
    k = np.linspace(-0.5, 0.5, 15)
    w = 0.04 + 0.1 * k + 0.3 * k**2
    f = spline.fit(k, w, np.ones_like(k))
    # natural boundary (w'' = 0 at the end knots) biases the outermost segments, so score the interior
    kk = np.linspace(-0.4, 0.4, 101)
    rmse = np.sqrt(np.mean((f(kk) - (0.04 + 0.1 * kk + 0.3 * kk**2)) ** 2))
    assert rmse < 1e-5


def test_spline_aggregates_duplicate_k():
    k = np.array([-0.4, -0.2, -0.2, 0.0, 0.0, 0.2, 0.4])
    w = 0.04 + 0.3 * k**2
    f = spline.fit(k, w, np.array([1.0, 1, 3, 2, 2, 1, 1]))
    assert np.all(np.isfinite(f(np.linspace(-0.4, 0.4, 9))))


def test_spline_too_few_distinct_k_raises():
    k = np.array([-0.2, -0.2, 0.0, 0.1, 0.1, 0.3])
    with pytest.raises(ValueError):
        spline.fit(k, 0.04 + k**2, np.ones_like(k))
