"""Trading costs: Deribit fee schedule, hedge slippage and an empirical option spread proxy.

Fees come from ``configs/fees.yaml`` (one entry per regime; the entry in force on a date is the last whose
``effective_from`` is on or before it). Perp tick / contract sizes come from ``configs/contracts.yaml``.
"""

import datetime as dt
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

YEAR_S = 365 * 86400
_CONFIGS = Path(__file__).resolve().parents[2] / "configs"
FEES_PATH = _CONFIGS / "fees.yaml"
CONTRACTS_PATH = _CONFIGS / "contracts.yaml"

BUCKETS = {"moneyness": [0.0, 0.5, 1.0, 2.0, 3.0], "tenor_days": [2, 7, 21, 35, 90, 400]}
MIN_BUCKET_N = 30


@lru_cache(maxsize=8)
def _read_fees(path: Path, mtime_ns: int) -> tuple[dict, ...]:
    entries = yaml.safe_load(path.read_text())
    return tuple(sorted(entries, key=lambda e: e["effective_from"]))


def load_fees() -> tuple[dict, ...]:
    """The fee regimes, sorted by ``effective_from``."""
    return _read_fees(FEES_PATH, FEES_PATH.stat().st_mtime_ns)


@lru_cache(maxsize=2)
def _read_contracts(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _as_date(d) -> dt.date:
    if isinstance(d, pd.Timestamp):
        return (d.tz_convert("UTC") if d.tzinfo is not None else d).date()
    if isinstance(d, dt.datetime):
        return d.date()
    if isinstance(d, dt.date):
        return d
    return pd.Timestamp(d).date()


def regime(date) -> dict:
    """The fee entry in force on ``date`` (a date, datetime, Timestamp or ISO string, read as UTC)."""
    day = _as_date(date)
    live = [e for e in load_fees() if e["effective_from"] <= day]
    if not live:
        raise ValueError(f"no fee regime in force on {day}")
    return live[-1]


def option_fee_coin(amount: float, price_coin: float, date) -> float:
    """Taker fee in coin: ``min(rate*amount, cap*price_coin*amount)``; amount is in underlying coin."""
    r = regime(date)
    return min(r["option_taker"] * amount, r["option_cap"] * price_coin * amount)


def is_delivery_exempt(expiry) -> bool:
    """True if a BTC/ETH option expiring at ``expiry`` is exempt from the delivery fee.

    Deribit: "BTC/ETH Daily Options 0%", with the footnote "Daily expiry is any option that doesn't expire on a
    Friday". So exempt means the UTC weekday of expiry is not Friday; Friday weekly/monthly/quarterly are charged.
    """
    t = pd.Timestamp(expiry)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.weekday() != 4


def delivery_fee_coin(amount: float, settlement_value_coin: float, date, expiry) -> float:
    """Delivery fee in coin: ``min(rate*amount, cap*settlement_value_coin*amount)``, 0.0 for exempt expiries.

    ``expiry`` (UTC Timestamp) is required so the daily-option exemption is applied here (see
    :func:`is_delivery_exempt`). Raises ValueError if the regime's delivery fee is unconfirmed (null in fees.yaml).
    """
    if is_delivery_exempt(expiry):
        return 0.0
    r = regime(date)
    if r.get("delivery_rate") is None or r.get("delivery_cap") is None:
        raise ValueError(f"delivery fee not confirmed for regime effective {r['effective_from']}")
    return min(r["delivery_rate"] * amount, r["delivery_cap"] * settlement_value_coin * amount)


def perp_fee_usd(notional_usd: float, date) -> float:
    """Perpetual taker fee in USD (the rate is a fraction of notional)."""
    return regime(date)["perp_taker"] * abs(notional_usd)


def hedge_slippage_usd(contracts: float, currency: str, price: float, ticks: float = 1) -> float:
    """``ticks * tick_size * |contracts| * contract_size / price``: half-spread crossing cost in USD.

    ``contracts * contract_size / price`` is the coin exposure, times the tick in USD per coin.
    """
    spec = _read_contracts(CONTRACTS_PATH)[f"{currency.upper()}-PERPETUAL"]
    return ticks * spec["tick_usd"] * abs(contracts) * spec["contract_usd"] / price


def perp_contract_usd(currency: str) -> float:
    """USD face of one inverse perp contract (``configs/contracts.yaml``)."""
    return float(_read_contracts(CONTRACTS_PATH)[f"{currency.upper()}-PERPETUAL"]["contract_usd"])


def _first(x) -> float:
    return float(x[0] if isinstance(x, tuple) else x)


def spread_proxy(trades: pd.DataFrame, forward, buckets=BUCKETS) -> pd.DataFrame:
    """Median signed distance of trade price from mark, per (moneyness bucket, tenor bucket).

    ``forward`` is a callable ``expiry -> F`` returning either a float or a tuple whose first element is F (as
    ``forward.curve_at`` / ``forward_curve`` do, returning ``(F, source)``). Moneyness is ``|k|/(sigma*sqrt(T))``
    with ``k = ln(K/F)`` and ``sigma`` the trade's own ``iv/100`` (Deribit ``iv`` is in percent). ``T`` is years on a
    365-day calendar from the trade timestamp to expiry; tenor buckets use ``T*365`` days. Block and combo prints
    are excluded, as are trades with ``iv <= 0``, ``T <= 0`` or outside the bucket edges.

    The edge is ``(price - mark_price) * side`` with side +1 for taker buys, -1 for taker sells, in coin
    (``median_coin``) and as a fraction of mark (``median_frac``). Columns: m_bucket, t_bucket, m_lo, m_hi, t_lo,
    t_hi, median_coin, median_frac, n. ``attrs["pooled_median_coin"]`` holds the median over all kept trades, used
    by :func:`proxy_lookup` for sparse buckets.
    """
    cols = ["m_bucket", "t_bucket", "m_lo", "m_hi", "t_lo", "t_hi", "median_coin", "median_frac", "n"]
    me, te = np.asarray(buckets["moneyness"], float), np.asarray(buckets["tenor_days"], float)
    t = trades[trades["block_trade_id"].isna() & trades["combo_id"].isna()]
    t = t[(t["iv"] > 0) & (t["mark_price"] > 0)]
    out = pd.DataFrame(columns=cols)
    out.attrs["pooled_median_coin"] = float("nan")
    if t.empty:
        return out
    F = {e: _first(forward(e)) for e in t["expiry"].unique()}
    now = pd.to_datetime(t["timestamp"], unit="ms", utc=True)
    T = (t["expiry"] - now).dt.total_seconds() / YEAR_S
    sigma = t["iv"] / 100.0
    k = np.log(t["strike"] / t["expiry"].map(F))
    with np.errstate(divide="ignore", invalid="ignore"):
        m = k.abs() / (sigma * np.sqrt(T))
    days = T * 365
    side = np.where(t["direction"] == "buy", 1.0, -1.0)
    d = pd.DataFrame({
        "m_bucket": np.digitize(m, me) - 1, "t_bucket": np.digitize(days, te) - 1,
        "edge": (t["price"] - t["mark_price"]) * side,
        "frac": (t["price"] - t["mark_price"]) * side / t["mark_price"],
    })
    ok = (T > 0) & (m >= me[0]) & (m < me[-1]) & (days >= te[0]) & (days < te[-1]) & np.isfinite(m)
    d = d[ok.to_numpy()]
    if d.empty:
        return out
    g = d.groupby(["m_bucket", "t_bucket"]).agg(median_coin=("edge", "median"), median_frac=("frac", "median"),
                                                n=("edge", "size")).reset_index()
    g["m_lo"], g["m_hi"] = me[g["m_bucket"]], me[g["m_bucket"] + 1]
    g["t_lo"], g["t_hi"] = te[g["t_bucket"]], te[g["t_bucket"] + 1]
    g = g[cols]
    g.attrs["pooled_median_coin"] = float(d["edge"].median())
    return g


def proxy_lookup(proxy_df: pd.DataFrame, k: float, sigma_atm: float, T: float, buckets=BUCKETS) -> float:
    """Coin spread proxy for a (log-moneyness k, ATM vol sigma_atm, T in years) point.

    Uses the bucket's ``median_coin`` when it holds at least 30 trades, else the pooled median over all trades
    (also when the point lies outside the bucket edges). Moneyness here uses the caller's ATM vol, whereas
    :func:`spread_proxy` bucketed each trade by its own iv.
    """
    pooled = proxy_df.attrs.get("pooled_median_coin")
    if pooled is None or (isinstance(pooled, float) and math.isnan(pooled)):
        if proxy_df.empty:
            raise ValueError("empty proxy table")
        pooled = float(proxy_df["median_coin"].median())
    me, te = np.asarray(buckets["moneyness"], float), np.asarray(buckets["tenor_days"], float)
    m, days = abs(k) / (sigma_atm * math.sqrt(T)), T * 365
    if not (me[0] <= m < me[-1] and te[0] <= days < te[-1]):
        return pooled
    mb, tb = int(np.digitize(m, me) - 1), int(np.digitize(days, te) - 1)
    row = proxy_df[(proxy_df["m_bucket"] == mb) & (proxy_df["t_bucket"] == tb)]
    if row.empty or row["n"].iloc[0] < MIN_BUCKET_N:
        return pooled
    return float(row["median_coin"].iloc[0])
