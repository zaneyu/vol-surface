"""Raw SVI total-variance slices, Zeliade quasi-explicit calibration, and no-arbitrage diagnostics.

w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2)),  w = sigma_BS^2 T,  k = ln(K / F).

Inner problem (fixed m, sigma): with y = (k - m) / sigma, w = a + d y + c sqrt(y^2 + 1), c = b sigma, d = rho b sigma.
It is a weighted linear least squares in (a, d, c) under the Zeliade domain
(0 <= c <= 4 sigma, |d| <= c, |d| <= 4 sigma - c, 0 <= a <= max w), solved with SLSQP (linear inequality
constraints, warm-started at a feasible point). Outer problem: Nelder-Mead over (m, log sigma) from several starts.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

G_TOL = -1e-10
CAL_TOL = 1e-10


def total_variance(k, a, b, rho, m, sigma):
    k = np.asarray(k, dtype=float)
    x = k - m
    return a + b * (rho * x + np.sqrt(x * x + sigma * sigma))


@dataclass(frozen=True)
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def w(self, k):
        return total_variance(k, self.a, self.b, self.rho, self.m, self.sigma)

    def w1(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.b * (self.rho + x / np.sqrt(x * x + self.sigma**2))

    def w2(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.b * self.sigma**2 / (x * x + self.sigma**2) ** 1.5


def _inner(k, w, wt, m, sigma):
    """Constrained weighted LS over (a, d, c); returns (sse, (a, d, c))."""
    y = (k - m) / sigma
    X = np.column_stack([np.ones_like(y), y, np.sqrt(y * y + 1.0)])
    sw = np.sqrt(wt)
    A, t = X * sw[:, None], w * sw
    wmax = float(np.max(w))
    # rows: s . (a, d, c) <= u
    G = np.array([[0, 1, -1], [0, -1, -1], [0, 1, 1], [0, -1, 1], [0, 0, 1]], dtype=float)
    u = np.array([0, 0, 4 * sigma, 4 * sigma, 4 * sigma])
    cons = [{"type": "ineq", "fun": lambda v: u - G @ v, "jac": lambda v: -G}]
    x0 = np.array([0.5 * float(np.min(w)), 0.0, min(0.1 * wmax, 2 * sigma)])
    res = minimize(
        lambda v: np.sum((A @ v - t) ** 2),
        x0,
        jac=lambda v: 2 * A.T @ (A @ v - t),
        bounds=[(0.0, wmax), (None, None), (0.0, 4 * sigma)],
        constraints=cons,
        method="SLSQP",
        options={"maxiter": 100, "ftol": 1e-14},
    )
    v = res.x
    return float(np.sum((A @ v - t) ** 2)), v


def fit(k, w, weights) -> SVIParams:
    """Raw SVI fit (no arbitrage constraint) by Zeliade quasi-explicit calibration."""
    k, w, wt = (np.asarray(x, dtype=float) for x in (k, w, weights))

    def obj(p):
        return _inner(k, w, wt, p[0], float(np.exp(p[1])))[0]

    m0 = float(k[np.argmin(w)])
    best = None
    for s0 in (0.05, 0.2, 0.5):
        for dm in (0.0, 0.1):
            r = minimize(obj, [m0 + dm, np.log(s0)], method="Nelder-Mead",
                         options={"xatol": 1e-7, "fatol": 1e-14, "maxiter": 400})
            if best is None or r.fun < best.fun:
                best = r
    m, sigma = float(best.x[0]), float(np.exp(best.x[1]))
    _, (a, d, c) = _inner(k, w, wt, m, sigma)
    b = c / sigma
    rho = d / c if c > 0 else 0.0
    return SVIParams(float(a), float(b), float(rho), m, sigma)


def durrleman_g(k, w, w1, w2):
    """g = (1 - k w'/(2w))^2 - w'^2/4 (1/w + 1/4) + w''/2; butterfly-free iff g >= 0 and w > 0.

    Where w <= 0 the slice is invalid and g is returned as -inf.
    """
    k, w, w1, w2 = (np.asarray(x, dtype=float) for x in (k, w, w1, w2))
    ws = np.where(w > 0, w, 1.0)
    g = (1 - k * w1 / (2 * ws)) ** 2 - w1**2 / 4 * (1 / ws + 0.25) + w2 / 2
    return np.where(w > 0, g, -np.inf)


def butterfly_violations(params: SVIParams, k_grid) -> int:
    k = np.asarray(k_grid, dtype=float)
    g = durrleman_g(k, params.w(k), params.w1(k), params.w2(k))
    return int(np.sum(g < G_TOL))


def calendar_violations(w_by_expiry: dict[float, Callable], k_grid) -> int:
    """Count (adjacent-expiry pair, k) points where w(T2) < w(T1) - 1e-10 for T2 > T1."""
    k = np.asarray(k_grid, dtype=float)
    ts = sorted(w_by_expiry)
    n = 0
    for t1, t2 in zip(ts[:-1], ts[1:]):
        n += int(np.sum(np.asarray(w_by_expiry[t2](k)) < np.asarray(w_by_expiry[t1](k)) - CAL_TOL))
    return n
