"""Constrained SSVI (Gatheral-Jacquier 2014) with power-law phi, fitted by SLSQP.

w(k, theta) = theta/2 (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2)),  phi = eta / (theta^g (1+theta)^(1-g)).

Parameterisation: x = (rho, eta, gamma, theta_1..theta_n) over expiries sorted by T. Monotonicity theta_{i+1} >= theta_i is
passed as linear inequality constraints (not cumulative increments). Other constraints, all explicit in SLSQP:
eta (1+|rho|) <= 2 (as two linear rows), theta phi (1+|rho|) < 4 - 1e-9 and theta phi^2 (1+|rho|) <= 4 at every fitted
theta; bounds |rho| <= 0.999, gamma in [0.01, 0.5]. With gamma <= 0.5, d(theta phi)/d theta >= 0, so monotone theta
means no calendar arbitrage.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from volsurface.svi import calendar_violations as _svi_calendar_violations
from volsurface.svi import durrleman_g

G_TOL = -1e-10
MARGIN = 1e-9
THETA_MIN = 1e-8


def _phi(theta, eta, gamma):
    theta = np.asarray(theta, dtype=float)
    return eta / (theta**gamma * (1.0 + theta) ** (1.0 - gamma))


def total_variance(k, theta, rho, eta, gamma):
    k = np.asarray(k, dtype=float)
    ph = _phi(theta, eta, gamma)
    return 0.5 * theta * (1.0 + rho * ph * k + np.sqrt((ph * k + rho) ** 2 + 1.0 - rho * rho))


@dataclass(frozen=True)
class Slice:
    T: float
    k: np.ndarray
    w: np.ndarray
    weight: np.ndarray


@dataclass(frozen=True)
class SSVIParams:
    theta: dict[float, float]
    rho: float
    eta: float
    gamma: float

    def theta_at(self, T: float) -> float:
        """Linear interpolation of theta in T between fitted expiries; below the first node theta scales as
        theta_1 * T / T_1 (proportional); beyond the last node theta is held flat."""
        ts = np.array(sorted(self.theta))
        th = np.array([self.theta[t] for t in ts])
        if T <= ts[0]:
            return float(th[0] * T / ts[0])
        return float(np.interp(T, ts, th))

    def _parts(self, k, T):
        k = np.asarray(k, dtype=float)
        th = self.theta_at(T)
        ph = float(_phi(th, self.eta, self.gamma))
        s = np.sqrt((ph * k + self.rho) ** 2 + 1.0 - self.rho**2)
        return k, th, ph, s

    def w(self, k, T):
        k, th, ph, s = self._parts(k, T)
        return 0.5 * th * (1.0 + self.rho * ph * k + s)

    def dw(self, k, T):
        k, th, ph, s = self._parts(k, T)
        return 0.5 * th * ph * (self.rho + (ph * k + self.rho) / s)

    def d2w(self, k, T):
        k, th, ph, s = self._parts(k, T)
        return 0.5 * th * ph**2 * (1.0 - self.rho**2) / s**3


def butterfly_violations(params: SSVIParams, k_grid) -> int:
    k = np.asarray(k_grid, dtype=float)
    n = 0
    for T in sorted(params.theta):
        g = durrleman_g(k, params.w(k, T), params.dw(k, T), params.d2w(k, T))
        n += int(np.sum(g < G_TOL))
    return n


def calendar_violations(params: SSVIParams, k_grid) -> int:
    return _svi_calendar_violations({T: (lambda k, T=T: params.w(k, T)) for T in params.theta}, k_grid)


def fit(slices: list[Slice]) -> SSVIParams:
    sl = sorted(slices, key=lambda s: s.T)
    n = len(sl)
    ts = [float(s.T) for s in sl]
    ks = [np.asarray(s.k, dtype=float) for s in sl]
    ws = [np.asarray(s.w, dtype=float) for s in sl]
    wt = [np.asarray(s.weight, dtype=float) for s in sl]

    def obj(x):
        rho, eta, gam, th = x[0], x[1], x[2], x[3:]
        return float(sum(np.sum(wt[i] * (total_variance(ks[i], th[i], rho, eta, gam) - ws[i]) ** 2) for i in range(n)))

    def tp(x):  # theta * phi, theta * phi^2 per expiry
        th = x[3:]
        ph = _phi(th, x[1], x[2])
        return th * ph, th * ph * ph

    cons = [
        {"type": "ineq", "fun": lambda x: 2.0 - x[1] * (1.0 + x[0])},
        {"type": "ineq", "fun": lambda x: 2.0 - x[1] * (1.0 - x[0])},
        {"type": "ineq", "fun": lambda x: 4.0 - MARGIN - tp(x)[0] * (1.0 + abs(x[0]))},
        {"type": "ineq", "fun": lambda x: 4.0 - tp(x)[1] * (1.0 + abs(x[0]))},
    ]
    if n > 1:
        D = np.zeros((n - 1, 3 + n))
        for i in range(n - 1):
            D[i, 3 + i], D[i, 4 + i] = -1.0, 1.0
        cons.append({"type": "ineq", "fun": lambda x: D @ x, "jac": lambda x: D})

    th0 = np.maximum.accumulate([max(float(np.interp(0.0, k, w)) if np.all(np.diff(k) > 0) else float(w.min()),
                                     THETA_MIN) for k, w in zip(ks, ws, strict=True)])
    bounds = [(-0.999, 0.999), (1e-4, 2.0), (0.01, 0.5)] + [(THETA_MIN, None)] * n
    best = None
    for rho0, eta0, g0 in ((-0.3, 0.8, 0.4), (-0.6, 1.2, 0.3), (0.0, 0.5, 0.45)):
        x0 = np.concatenate([[rho0, eta0, g0], th0])
        r = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=cons,
                     options={"maxiter": 500, "ftol": 1e-14})
        x = r.x
        ok = (2.0 - x[1] * (1 + abs(x[0])) > -1e-7) and np.all(np.diff(x[3:]) > -1e-9)
        if ok and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        raise RuntimeError("SSVI fit failed to find a feasible solution")
    x = best.x
    th = np.maximum.accumulate(x[3:])
    return SSVIParams({t: float(v) for t, v in zip(ts, th, strict=True)}, float(x[0]), float(x[1]), float(x[2]))
