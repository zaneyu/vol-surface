import numpy as np

from volsurface import ssvi

K = np.linspace(-1.5, 1.5, 301)


def _planted():
    rng = np.random.default_rng(0)
    theta = {0.02: 0.004, 0.08: 0.018, 0.25: 0.06}
    slices = []
    for T, th in theta.items():
        k = np.linspace(-0.5, 0.5, 21)
        w = ssvi.total_variance(k, th, -0.3, 1.0, 0.4) + rng.normal(0, 1e-4, k.size)
        slices.append(ssvi.Slice(T, k, w, np.ones_like(k)))
    return slices


def test_recovers_planted_ssvi():
    p = ssvi.fit(_planted())
    assert abs(p.rho - -0.3) <= 0.03
    assert abs(p.eta - 1.0) <= 0.1
    assert abs(p.gamma - 0.4) <= 0.04


def test_fitted_surface_has_no_numeric_arbitrage():
    p = ssvi.fit(_planted())
    assert ssvi.butterfly_violations(p, K) == 0
    assert ssvi.calendar_violations(p, K) == 0


def test_checker_flags_hand_built_bad_ssvi():
    p = ssvi.SSVIParams(theta={0.25: 0.05}, rho=-0.9, eta=3.0, gamma=0.5)
    assert ssvi.butterfly_violations(p, K) >= 40


def test_analytic_derivatives_match_finite_difference():
    p = ssvi.SSVIParams(theta={0.02: 0.004, 0.08: 0.018, 0.25: 0.06}, rho=-0.3, eta=1.0, gamma=0.4)
    h = 1e-5
    k = np.linspace(-1.0, 1.0, 11)
    for T in (0.05, 0.25):
        d1 = (p.w(k + h, T) - p.w(k - h, T)) / (2 * h)
        d2 = (p.w(k + h, T) - 2 * p.w(k, T) + p.w(k - h, T)) / h**2
        np.testing.assert_allclose(p.dw(k, T), d1, rtol=1e-4)
        np.testing.assert_allclose(p.d2w(k, T), d2, rtol=1e-4)
