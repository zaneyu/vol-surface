"""Coin-margined position ledger: inverse options + inverse USD-sized perp, marked in USD at spot S.

Derivations (value function, hedge delta, perp entry/realized rules) are in ``hedge/ledger.md``.

Signatures used throughout: ``F_of(expiry, S) -> F`` (the forward of an expiry as a function of spot, for the
current time; the closed-form delta assumes a constant basis, ``dF/dS = F/S``), ``iv_of(instrument) -> sigma``
(sticky strike) and ``t`` a UTC ``pd.Timestamp``. Position fields may be numpy arrays (one entry per simulated
path); everything here is elementwise.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from volsurface import black76
from volsurface.instruments import Instrument

YEAR_S = 365 * 86400


@dataclass(frozen=True)
class Position:
    """``options`` holds ``(Instrument, qty)`` with qty in coin (negative = short). ``perp_contracts`` is USD face
    (negative = short) at average entry ``perp_entry``; the entry is irrelevant while flat."""

    coin_balance: float
    options: list[tuple[Instrument, float]] = field(default_factory=list)
    perp_contracts: float = 0.0
    perp_entry: float = float("nan")


def _out(x):
    return float(x) if np.ndim(x) == 0 else x


def year_frac(expiry, t) -> float:
    """Calendar years from ``t`` to ``expiry`` (365-day year)."""
    return (expiry - t).total_seconds() / YEAR_S


def option_usd(F, K, T, sigma, kind):
    """Black-76 USD price per unit; at ``T <= 0`` the intrinsic (settlement) value."""
    if T <= 0:
        return np.maximum(F - K, 0.0) if kind == "C" else np.maximum(K - F, 0.0)
    return black76.price_usd(F, K, T, sigma, kind)


def option_delta(F, K, T, sigma, kind):
    """Black-76 dV/dF; at ``T <= 0`` the intrinsic step."""
    if T <= 0:
        F = np.asarray(F, dtype=float)
        return (F > K).astype(float) if kind == "C" else -(F < K).astype(float)
    return black76.greeks_usd(F, K, T, sigma, kind)["delta"]


def perp_coin_exposure(pos: Position):
    """``perp_contracts / perp_entry`` (0 when flat, whatever the entry)."""
    c = np.asarray(pos.perp_contracts, dtype=float)
    return c / np.where(c != 0, pos.perp_entry, 1.0)


def value_usd(pos: Position, S, F_of, iv_of, t):
    """``S*(coin_balance + sum qty*price_coin + perp_contracts*(1/perp_entry - 1/S))``.

    The perp is marked at spot S (perp/spot basis and funding ignored).
    """
    v = S * pos.coin_balance + S * perp_coin_exposure(pos) - pos.perp_contracts
    for inst, qty in pos.options:
        F = F_of(inst.expiry, S)
        sigma = iv_of(inst)
        v = v + qty * option_usd(F, inst.strike, year_frac(inst.expiry, t), sigma, inst.kind) * S / F
    return _out(v)


def hedge_delta(pos: Position, S, F_of, iv_of, t):
    """d value_usd / dS = coin_balance + sum qty*Delta_B76 + perp_contracts/perp_entry (coin units).

    The option term is the plain Black-76 delta because, with F = S*exp(bT), S/F is constant in S and
    dF/dS = F/S cancels it (``hedge/ledger.md``).
    """
    d = pos.coin_balance + perp_coin_exposure(pos)
    for inst, qty in pos.options:
        F = F_of(inst.expiry, S)
        d = d + qty * option_delta(F, inst.strike, year_frac(inst.expiry, t), iv_of(inst), inst.kind)
    return _out(d)


def contracts_to_neutralize(delta_usd, S):
    """USD perp contracts that, traded at S, bring ``hedge_delta`` to zero: ``-delta*S``.

    Exact for increases, reductions and flips (each changes hedge_delta by ``dcontracts/S``); fees ignored.
    """
    return _out(-np.asarray(delta_usd, dtype=float) * S)


def trade_perp(pos: Position, dcontracts, price, fee_usd) -> Position:
    """Trade ``dcontracts`` USD contracts of the inverse perp at ``price``.

    Same direction: entry becomes the harmonic average ``(c0+dc)/(c0/e0 + dc/price)``. Reduction: realized coin
    P&L ``closed*(1/e0 - 1/price)`` goes to coin_balance and e0 is kept. Flip: the old leg is closed and the rest
    opens at ``price``. The fee is debited in coin as ``fee_usd/price``.
    """
    c0 = np.asarray(pos.perp_contracts, dtype=float)
    dc = np.asarray(dcontracts, dtype=float)
    e0 = np.where(c0 != 0, pos.perp_entry, price)
    closed = np.where(c0 * dc < 0, np.sign(c0) * np.minimum(np.abs(c0), np.abs(dc)), 0.0)
    kept, opened, c1 = c0 - closed, dc + closed, c0 + dc
    den = kept / e0 + opened / price
    e1 = np.where(c1 == 0, pos.perp_entry, np.where(kept == 0, price, c1 / np.where(den != 0, den, 1.0)))
    coin = pos.coin_balance + closed * (1.0 / e0 - 1.0 / price) - fee_usd / price
    return replace(pos, coin_balance=_out(coin), perp_contracts=_out(c1), perp_entry=_out(e1))
