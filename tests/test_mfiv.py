import math

import numpy as np
import pandas as pd

from volsurface import mfiv, ssvi
from volsurface.snapshot import Snapshot

AT = pd.Timestamp("2025-03-01 08:00", tz="UTC")


def flat(sigma, Ts, rho=0.0):
    return ssvi.SSVIParams({T: sigma**2 * T for T in Ts}, rho, 1e-9, 0.5)


def snap_for(days, sigmas, F=100_000.0, with_fit=True):
    Ts = [d / 365 for d in days]
    snap = Snapshot(at=AT)
    for d, T in zip(days, Ts, strict=True):
        e = AT + pd.Timedelta(days=d)
        snap.T[e] = T
        snap.forwards[e] = F
        snap.slices.append(ssvi.Slice(T=T, k=np.linspace(-0.2, 0.2, 9), w=np.full(9, 0.1), weight=np.ones(9)))
    if with_fit:
        snap.fits["ssvi"] = flat(sigmas[0], Ts)
    return snap


def test_flat_surface_equals_sigma2():
    T = 30 / 365
    var, share, rng = mfiv.variance_at(flat(0.6, [T]), T, 100_000.0)
    assert abs(var - 0.36) / 0.36 < 0.005
    assert math.isnan(share) and rng is None


def test_wider_grid_increases_or_holds_var():
    T = 30 / 365
    p = ssvi.SSVIParams({T: 0.36 * T}, -0.3, 0.8, 0.5)
    v3, v4, v5 = (mfiv.variance_at(p, T, 100_000.0, n_sd=s)[0] for s in (3.0, 4.0, 5.0))
    assert v3 <= v4 + 1e-12 <= v5 + 2e-12


def test_beyond_share_with_observed_range():
    T = 30 / 365
    p = flat(0.6, [T])
    sd = 0.6 * math.sqrt(T)
    _, narrow, _ = mfiv.variance_at(p, T, 1e5, k_obs=(-sd, sd))
    _, wide, _ = mfiv.variance_at(p, T, 1e5, k_obs=(-4 * sd, 4 * sd))
    assert narrow > 0.1 and wide < 1e-9


def test_interpolation_hits_30d_exactly():
    snap = snap_for([20, 40], [0.6])
    v = mfiv.var30(snap, AT)
    assert abs(v - 0.36) / 0.36 < 0.005
    d = mfiv.var30_detail(snap, AT)
    assert d["T1"] == 20 / 365 and d["T2"] == 40 / 365
    assert d["var30_3sd"] <= d["var30"] <= d["var30_5sd"] + 1e-9


def test_interpolation_is_linear_in_total_variance():
    snap = snap_for([20, 40], [0.6])
    snap.fits["ssvi"] = ssvi.SSVIParams({20 / 365: 0.5 * 20 / 365, 40 / 365: 0.2 * 40 / 365}, 0.0, 1e-9, 0.5)
    # w1 = 0.1*... var1=0.5, var2=0.2: w1=0.5*20/365, w2=0.2*40/365; midpoint weight 0.5
    w30 = 0.5 * (0.5 * 20 / 365 + 0.2 * 40 / 365)
    assert abs(mfiv.var30(snap, AT) - w30 / (30 / 365)) < 0.01


def test_no_bracket_returns_none():
    snap = snap_for([35, 60], [0.6])
    assert mfiv.var30(snap, AT) is None
    assert snap.coverage["var30"] == "no_bracket"
    snap2 = snap_for([20, 40], [0.6], with_fit=False)
    assert mfiv.var30(snap2, AT) is None
    assert snap2.coverage["var30"] == "no_ssvi"


def test_dvol_gap_aligns_on_index():
    i = pd.date_range("2025-03-01", periods=3, freq="h", tz="UTC")
    v = pd.Series([0.36, 0.25, 0.16], index=i)
    d = pd.Series([58.0, 51.0], index=i[1:])
    g = mfiv.dvol_gap(v, d)
    assert list(g.index) == list(i[1:])
    assert np.allclose(g.to_numpy(), [100 * 0.5 - 58.0, 100 * 0.4 - 51.0])


def test_vix_correction_term_applied_off_grid():
    T = 30 / 365
    K = np.array([80.0, 90.0, 95.0, 105.0, 110.0])
    put = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    call = np.array([6.0, 7.0, 8.0, 9.0, 10.0])
    F = 100.0  # K0 = 95 < F
    Q = np.array([1.0, 2.0, 0.5 * (3.0 + 8.0), 9.0, 10.0])
    dK = np.array([10.0, 7.5, 7.5, 7.5, 5.0])
    expect = 2 / T * np.sum(dK / K**2 * Q) - (F / 95.0 - 1) ** 2 / T
    var, _ = mfiv._vix_sum(K, put, call, F, T)
    assert abs(var - expect) < 1e-12
    assert (F / 95.0 - 1) ** 2 / T > 0


def test_exact_30d_expiry_used_directly():
    snap = snap_for([20, 30], [0.6])
    v = mfiv.var30(snap, AT)
    assert v is not None and abs(v - 0.36) / 0.36 < 0.005
    assert snap.coverage["var30"] == "ok"


def test_success_overwrites_stale_reason():
    snap = snap_for([20, 40], [0.6])
    snap.coverage["var30"] = "no_bracket"
    assert mfiv.var30(snap, AT) is not None
    assert snap.coverage["var30"] == "ok"
