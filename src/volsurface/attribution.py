"""Per-step P&L attribution of a coin-margined position, in USD (identity derived in ``hedge/ledger.md``).

At a fixed position over one step from ``(S0, F0, sigma0, t0)`` to ``(S1, F1, sigma1, t0+dt)``, per option with
``rho0 = S0/F0`` and Black-76 greeks at the start:

- delta = qty*rho0*Delta*dF, gamma = qty*rho0*Gamma*dF^2/2, theta = qty*rho0*Theta*dt, vega = qty*rho0*V*dsigma;
- residual = exact revaluation qty*C1*rho1 minus the second-order Taylor value, computed directly;
- hedge = (coin_balance + perp_contracts/perp_entry)*(S1 - S0): perp P&L plus coin-balance revaluation;
- total = value_usd(end) - value_usd(start).

total == delta + gamma + theta + vega + residual + hedge. For a short, gamma < 0 and theta > 0.
"""

import numpy as np
import pandas as pd

from volsurface import black76
from volsurface.ledger import YEAR_S, Position, _out, option_usd, perp_coin_exposure, value_usd, year_frac

TERMS = ("delta", "gamma", "theta", "vega", "residual", "hedge")


def _at(x, key):
    return x(key) if callable(x) else x


def step(pos: Position, S0, S1, F0, F1, iv0_K, iv1_K, dt: pd.Timedelta, t0: pd.Timestamp) -> dict:
    """Attribute the USD P&L of ``pos`` held from ``t0`` to ``t0 + dt``.

    ``F0``/``F1`` are forwards: a value (used for every option) or a callable ``expiry -> F``. ``iv0_K``/``iv1_K``
    are sticky-strike vols: a value or a callable ``instrument -> sigma``. Inputs may be arrays over paths.
    """
    t1 = t0 + dt
    dt_y = dt.total_seconds() / YEAR_S
    out = dict.fromkeys(TERMS[:-1], 0.0)
    for inst, qty in pos.options:
        f0, f1 = _at(F0, inst.expiry), _at(F1, inst.expiry)
        s0, s1 = _at(iv0_K, inst), _at(iv1_K, inst)
        T0 = year_frac(inst.expiry, t0)
        if T0 <= 0:
            raise ValueError(f"{inst} expired before the step; settle it first")
        g = black76.greeks_usd(f0, inst.strike, T0, s0, inst.kind)
        c0 = option_usd(f0, inst.strike, T0, s0, inst.kind)
        c1 = option_usd(f1, inst.strike, year_frac(inst.expiry, t1), s1, inst.kind)
        rho0, rho1 = S0 / f0, S1 / f1
        dF, ds = f1 - f0, s1 - s0
        d, ga, th, ve = g["delta"] * dF, 0.5 * g["gamma"] * dF**2, g["theta"] * dt_y, g["vega"] * ds
        out["delta"] = out["delta"] + qty * rho0 * d
        out["gamma"] = out["gamma"] + qty * rho0 * ga
        out["theta"] = out["theta"] + qty * rho0 * th
        out["vega"] = out["vega"] + qty * rho0 * ve
        out["residual"] = out["residual"] + qty * (c1 * rho1 - rho0 * (c0 + d + ga + th + ve))
    out["hedge"] = (pos.coin_balance + perp_coin_exposure(pos)) * (np.asarray(S1) - S0)
    v0 = value_usd(pos, S0, lambda e, _S: _at(F0, e), iv0_K if callable(iv0_K) else lambda _i: iv0_K, t0)
    v1 = value_usd(pos, S1, lambda e, _S: _at(F1, e), iv1_K if callable(iv1_K) else lambda _i: iv1_K, t1)
    out["total"] = np.asarray(v1) - v0
    return {k: _out(v) for k, v in out.items()}
