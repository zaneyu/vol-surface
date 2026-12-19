"""Black-76 on the forward with r = 0 (no discounting). T is in years (365-day calendar basis).

USD price is per 1 unit of underlying; the coin premium (Deribit quoting) is ``price_usd / F``.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr  # standard normal CDF; same values as scipy.stats.norm.cdf, far less call overhead

IV_LO, IV_HI = 1e-4, 10.0
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _pdf(x):
    return _INV_SQRT_2PI * np.exp(-0.5 * x * x)


def _d1_d2(F, K, T, sigma):
    sd = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sd**2) / sd
    return d1, d1 - sd


def price_usd(F, K, T, sigma, kind):
    """Black-76 USD price of a call (``"C"``) or put (``"P"``); vectorized."""
    F, K, T, sigma = (np.asarray(x, dtype=float) for x in (F, K, T, sigma))
    d1, d2 = _d1_d2(F, K, T, sigma)
    if kind == "C":
        out = F * ndtr(d1) - K * ndtr(d2)
    elif kind == "P":
        out = K * ndtr(-d2) - F * ndtr(-d1)
    else:
        raise ValueError(f"kind must be 'C' or 'P', got {kind!r}")
    return out if out.ndim else float(out)


def price_coin(F, K, T, sigma, kind):
    """Coin premium = ``price_usd / F``."""
    return price_usd(F, K, T, sigma, kind) / np.asarray(F, dtype=float)


def greeks_usd(F, K, T, sigma, kind):
    """Sticky-strike USD greeks, all per year / per unit:

    - ``delta``: dV/dF
    - ``gamma``: d2V/dF2
    - ``vega``: dV/dsigma per unit sigma (not per vol point)
    - ``theta``: dV/dt of the long option per year, i.e. -dV/dT (negative for a long option)
    - ``vanna``: d2V/dF dsigma = -phi(d1)*d2/sigma
    - ``volga``: d2V/dsigma2 = vega*d1*d2/sigma
    """
    if kind not in ("C", "P"):
        raise ValueError(f"kind must be 'C' or 'P', got {kind!r}")
    F, K, T, sigma = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (F, K, T, sigma)))
    d1, d2 = _d1_d2(F, K, T, sigma)
    pdf = _pdf(d1)
    sqT = np.sqrt(T)
    delta = ndtr(d1) if kind == "C" else ndtr(d1) - 1.0
    vega = F * pdf * sqT
    return {
        "delta": delta,
        "gamma": pdf / (F * sigma * sqT),
        "vega": vega,
        "theta": -F * pdf * sigma / (2.0 * sqT),
        "vanna": -pdf * d2 / sigma,
        "volga": vega * d1 * d2 / sigma,
    }


def implied_vol(price_coin, F, K, T, kind) -> float:
    """Implied vol from a coin premium via Brent on [1e-4, 10].

    NaN (never raises) if the price is non-finite, T <= 0, the price is <= intrinsic
    (max(F-K,0)/F for calls, max(K-F,0)/F for puts) or >= the upper bound (1 for calls, K/F for puts).
    """
    vals = (price_coin, F, K, T)
    if not all(np.isfinite(vals)) or T <= 0 or F <= 0 or K <= 0 or kind not in ("C", "P"):
        return float("nan")
    if kind == "C":
        lo_b, hi_b = max(F - K, 0.0) / F, 1.0
    else:
        lo_b, hi_b = max(K - F, 0.0) / F, K / F
    if price_coin <= lo_b or price_coin >= hi_b:
        return float("nan")
    target = price_coin * F

    def f(s):
        return price_usd(F, K, T, s, kind) - target

    if f(IV_LO) > 0 or f(IV_HI) < 0:
        return float("nan")
    return float(brentq(f, IV_LO, IV_HI, xtol=1e-12, rtol=1e-12))
