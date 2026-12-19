"""Per-step P&L attribution of a coin-margined position, in USD (identity derived in ``hedge/ledger.md``).

At a fixed position over one step from ``(S0, F0, sigma0, t0)`` to ``(S1, F1, sigma1, t0+dt)``, per option with
``rho = S/F`` (the coin->USD conversion of the option mark), Black-76 greeks at the start, ``dF = F1 - F0`` and
``ds = sigma1 - sigma0``:

- delta = qty*rho0*Delta*dF, gamma = qty*rho0*Gamma*dF^2/2, theta = qty*rho0*Theta*dt, vega = qty*rho0*V*ds,
  vanna = qty*rho0*Vanna*dF*ds, volga = qty*rho0*Volga*ds^2/2 (the full second-order Taylor expansion in F, sigma, t);
- carry = qty*C0*(rho1 - rho0): drift of the conversion factor S/F (second order, ~ b*dt, zero at basis 0);
- residual = qty*(C1*rho1 - rho0*Taylor - C0*(rho1 - rho0)), computed directly: the third-order Taylor remainder
  plus (rho1 - rho0)*(C1 - C0) (also third order), and the jump to intrinsic on a step that reaches expiry;
- hedge = (coin_balance + perp_contracts/perp_entry)*(S1 - S0): perp P&L plus coin-balance revaluation;
- total = value_usd(end) - value_usd(start).

total == delta + gamma + theta + vega + vanna + volga + carry + residual + hedge. The discrete-hedge error is the
sum delta + hedge (zero for a book hedged at the start of the step at basis 0) plus the second-order terms.
For a short, gamma < 0 and theta > 0.
"""

import numpy as np
import pandas as pd

from volsurface import black76
from volsurface.ledger import YEAR_S, Position, _out, option_usd, perp_coin_exposure, value_usd, year_frac

TERMS = ("delta", "gamma", "theta", "vega", "vanna", "volga", "carry", "residual", "hedge")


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
        taylor = {"delta": g["delta"] * dF, "gamma": 0.5 * g["gamma"] * dF**2, "theta": g["theta"] * dt_y,
                  "vega": g["vega"] * ds, "vanna": g["vanna"] * dF * ds, "volga": 0.5 * g["volga"] * ds**2}
        for k, v in taylor.items():
            out[k] = out[k] + qty * rho0 * v
        carry = c0 * (rho1 - rho0)
        out["carry"] = out["carry"] + qty * carry
        out["residual"] = out["residual"] + qty * (c1 * rho1 - rho0 * (c0 + sum(taylor.values())) - carry)
    out["hedge"] = (pos.coin_balance + perp_coin_exposure(pos)) * (np.asarray(S1) - S0)
    v0 = value_usd(pos, S0, lambda e, _S: _at(F0, e), iv0_K if callable(iv0_K) else lambda _i: iv0_K, t0)
    v1 = value_usd(pos, S1, lambda e, _S: _at(F1, e), iv1_K if callable(iv1_K) else lambda _i: iv1_K, t1)
    out["total"] = np.asarray(v1) - v0
    return {k: _out(v) for k, v in out.items()}
