"""30-day SSVI-implied variance by the VIX construction, and the DVOL diagnostic.

Model-based, not model-free: OTM prices come from fitted SSVI on a log-moneyness grid and strikes beyond the observed
ones are SSVI extrapolation. Prices are USD Black-76 with r = 0, so 2/T * sum(dK/K^2 * Q) is dimensionless.

Conventions:
- Grid: k = +-n_sd * sqrt(w(0, T)) with n points, K = F e^k. sigma_ATM is taken from the params themselves,
  sigma_ATM = sqrt(w(0, T) / T), so ``variance_at`` needs no snapshot.
- K0 = the largest grid strike <= F; Q is the put below K0, the call above, the call/put average at K0.
  dK is a central difference ((K[i+1] - K[i-1]) / 2), one-sided at the two ends.
- ``beyond_share`` = share of the summed integrand from grid points with k outside ``k_obs``; NaN when ``k_obs`` is
  None (no observed range known, e.g. a direct call).
- ``var30``: only expiries in ``snap.slices`` / ``snap.T`` with an SSVI fit; bracket T1 < 30/365 < T2; an expiry within 1e-9 of
  30/365 is used directly (T1 = T2, VIX convention) whether or not a longer one exists, linear in total variance w_i = var_i * T_i.
"""

import math

import numpy as np
import pandas as pd

from volsurface import black76

T30 = 30 / 365


def _vix_sum(K, put, call, F, T):
    """(var, per-strike integrand): 2/T sum(dK/K^2 Q) - (1/T)(F/K0 - 1)^2 for an explicit ascending strike array.

    K0 = largest strike <= F; Q = put below K0, call above, their average at K0. On the default symmetric grid with
    odd n, K0 = F by construction and the correction term vanishes; it is applied for any other grid or F."""
    K = np.asarray(K, dtype=float)
    n = len(K)
    i0 = max(int(np.searchsorted(K, F, side="right")) - 1, 0)
    Q = np.where(np.arange(n) < i0, put, call)
    Q[i0] = 0.5 * (put[i0] + call[i0])
    dK = np.empty(n)
    dK[1:-1] = (K[2:] - K[:-2]) / 2
    dK[0] = K[1] - K[0]
    dK[-1] = K[-1] - K[-2]
    contrib = 2.0 / T * dK / K**2 * Q
    return float(contrib.sum() - (F / K[i0] - 1.0) ** 2 / T), contrib


def variance_at(params, T, F, n_sd=4.0, n=201, k_obs=None):
    """(var, beyond_share, k_obs_range): annualized VIX-construction variance at T from SSVI prices."""
    half = n_sd * math.sqrt(float(params.w(0.0, T)))
    k = np.linspace(-half, half, n)
    K = F * np.exp(k)
    sig = np.sqrt(np.maximum(params.w(k, T), 1e-16) / T)
    put = black76.price_usd(F, K, T, sig, "P")
    call = black76.price_usd(F, K, T, sig, "C")
    var, contrib = _vix_sum(K, put, call, F, T)
    if k_obs is None:
        share = float("nan")
    else:
        out = (k < k_obs[0]) | (k > k_obs[1])
        share = float(contrib[out].sum() / contrib.sum())
    return var, share, k_obs


def _interp(w1, w2, T1, T2):
    if T2 == T1:
        return w1
    return w1 + (w2 - w1) * (T30 - T1) / (T2 - T1)


def var30_detail(snap, at) -> dict | None:
    """var30, beyond_share, +-3/+-5 sd sensitivities and the bracketing T1, T2; None with the reason in
    ``snap.coverage["var30"]``. ``at`` is the snapshot hour (T values in ``snap`` are already at ``snap.at``)."""
    params = snap.fits.get("ssvi")
    if params is None:
        snap.coverage["var30"] = "no_ssvi"
        return None
    by_T = {s.T: s for s in snap.slices}
    items = sorted((T, e) for e, T in snap.T.items() if T in by_T)
    exact = [x for x in items if abs(x[0] - T30) < 1e-9]
    if exact:
        lo, hi = exact, exact
    else:
        lo = [x for x in items if x[0] < T30]
        hi = [x for x in items if x[0] > T30]
    if not lo or not hi:
        snap.coverage["var30"] = "no_bracket"
        return None
    (T1, e1), (T2, e2) = lo[-1], hi[0]

    def one(T, e, n_sd):
        sl = by_T[T]
        var, share, _ = variance_at(params, T, snap.forwards[e], n_sd=n_sd, k_obs=(float(sl.k.min()), float(sl.k.max())))
        return var * T, share * var * T

    out = {"T1": T1, "T2": T2}
    for name, n_sd in (("var30", 4.0), ("var30_3sd", 3.0), ("var30_5sd", 5.0)):
        a, b = one(T1, e1, n_sd), one(T2, e2, n_sd)
        w30 = _interp(a[0], b[0], T1, T2)
        out[name] = w30 / T30
        if name == "var30":
            out["beyond_share"] = _interp(a[1], b[1], T1, T2) / w30
    snap.coverage["var30"] = "ok"
    return out


def var30(snap, at) -> float | None:
    d = var30_detail(snap, at)
    return None if d is None else d["var30"]


def dvol_gap(var30_series: pd.Series, dvol_series: pd.Series) -> pd.Series:
    """100 * sqrt(var30) - DVOL on the inner join of the two hourly indexes (signed; expected >= 0)."""
    a, b = var30_series.align(dvol_series, join="inner")
    return 100.0 * np.sqrt(a) - b
