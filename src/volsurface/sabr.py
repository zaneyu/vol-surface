"""SABR baseline at beta = 1: Hagan et al. (2002) lognormal implied-vol expansion, vega-weighted IV least squares."""

import numpy as np
from scipy.optimize import least_squares

_Z_EPS = 1e-7


def implied_vol(F, K, T, alpha, rho, nu):
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    ln_fk = np.log(F / K)
    z = (nu / alpha) * ln_fk
    small = np.abs(z) < _Z_EPS
    zs = np.where(small, 1.0, z)  # placeholder keeps the unused branch free of division warnings
    x = np.log((np.sqrt(1.0 - 2.0 * rho * zs + zs * zs) + zs - rho) / (1.0 - rho))
    ratio = np.where(small, 1.0 - 0.5 * rho * z, zs / x)
    return alpha * ratio * (1.0 + (rho * nu * alpha / 4.0 + (2.0 - 3.0 * rho * rho) * nu * nu / 24.0) * T)


def fit(F, K, T, iv, vega):
    K = np.asarray(K, dtype=float)
    iv = np.asarray(iv, dtype=float)
    sw = np.sqrt(np.asarray(vega, dtype=float))
    eps = 1e-6

    def resid(p):
        return sw * (implied_vol(F, K, T, p[0], p[1], p[2]) - iv)

    atm = float(np.median(iv))
    best = None
    for rho0 in (-0.3, 0.0, 0.3):
        for nu0 in (0.5, 1.5):
            r = least_squares(
                resid,
                x0=[atm, rho0, nu0],
                bounds=([1e-6, -1 + eps, 0.0], [np.inf, 1 - eps, np.inf]),
                xtol=1e-12,
                ftol=1e-12,
                gtol=1e-12,
            )
            if best is None or r.cost < best.cost:
                best = r
    alpha, rho, nu = best.x
    return float(alpha), float(rho), float(nu)
