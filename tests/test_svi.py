import numpy as np

from volsurface import svi

PLANTED = (0.04, 0.4, -0.4, 0.05, 0.2)


def test_fit_recovers_planted_svi():
    rng = np.random.default_rng(7)
    k = np.linspace(-0.6, 0.6, 25)
    w_true = svi.total_variance(k, *PLANTED)
    w = w_true + rng.normal(0, 1e-4, k.size)
    p = svi.fit(k, w, np.ones_like(k))
    rmse = np.sqrt(np.mean((p.w(k) - w_true) ** 2))
    assert rmse < 2e-4
    assert abs(p.w(0.0) - svi.total_variance(0.0, *PLANTED)) / svi.total_variance(0.0, *PLANTED) < 0.01
    assert abs(p.rho - PLANTED[2]) < 0.1


def test_g_positive_for_flat_surface():
    k = np.linspace(-1, 1, 41)
    w = np.full_like(k, 0.04)
    g = svi.durrleman_g(k, w, np.zeros_like(k), np.zeros_like(k))
    assert np.all(g > 0)
    # analytic derivatives of a benign raw SVI also give g >= 0
    p = svi.SVIParams(*PLANTED)
    assert svi.butterfly_violations(p, k) == 0


def test_butterfly_flags_bad_params():
    p = svi.SVIParams(a=-0.05, b=1.2, rho=-0.95, m=0.0, sigma=0.05)
    assert svi.butterfly_violations(p, np.linspace(-1, 1, 401)) > 0


def test_calendar_flags_crossing_slices():
    k = np.linspace(-0.5, 0.5, 11)
    slices = {0.1: lambda x: 0.02 + 0.0 * x, 0.2: lambda x: 0.03 - 0.05 * x}
    assert svi.calendar_violations(slices, k) > 0
    ok = {0.1: lambda x: 0.02 + 0.0 * x, 0.2: lambda x: 0.03 + 0.0 * x}
    assert svi.calendar_violations(ok, k) == 0
