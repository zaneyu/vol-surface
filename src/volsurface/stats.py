"""Inference for the VRP decision rule: stationary bootstrap, Newey-West HAC, MDE, coverage simulation.

All functions drop NaN observations first (real series have missing days); they do not interpolate.
"""

from typing import Literal

import numpy as np
from scipy import stats as sps


def _clean(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    return a[~np.isnan(a)]


def _boot_means(x: np.ndarray, mean_block: float, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Means of `n_boot` Politis-Romano (1994) stationary-bootstrap resamples of x (circular, geometric blocks)."""
    n = len(x)
    p = 1.0 / mean_block
    new_block = rng.random((n_boot, n)) < p
    new_block[:, 0] = True
    starts = rng.integers(0, n, size=(n_boot, n))
    # Each position continues the previous index (+1, wrapped) unless a new block starts: carry the latest start forward.
    pos = np.arange(n)
    last_start_pos = np.maximum.accumulate(np.where(new_block, pos, 0), axis=1)
    base = np.take_along_axis(starts, last_start_pos, axis=1)
    idx = (base + (pos - last_start_pos)) % n
    return x[idx].mean(axis=1)


def stationary_bootstrap_lower(
    x: np.ndarray, mean_block: float = 30, alpha: float = 0.05, n_boot: int = 10000, seed: int = 0
) -> float:
    """One-sided percentile lower bound for the mean: the alpha-quantile of stationary-bootstrap means."""
    a = _clean(x)
    rng = np.random.default_rng(seed)
    return float(np.quantile(_boot_means(a, mean_block, n_boot, rng), alpha))


def _lrv(x, lags: int) -> float:
    """Newey-West long-run variance of the mean's summand with Bartlett weights.

    Scaled by n/(n-1) so that at lags=0 it is the ddof=1 sample variance, making hac_t(x, 0) the OLS t-statistic.
    """
    a = _clean(x)
    n = len(a)
    d = a - a.mean()
    lrv = d @ d / n
    for k in range(1, min(lags, n - 1) + 1):
        lrv += 2.0 * (1.0 - k / (lags + 1.0)) * (d[k:] @ d[:-k]) / n
    return float(lrv * n / (n - 1))


def hac_t(x, lags: int = 30) -> float:
    """t-statistic of the mean against 0 with a Newey-West (Bartlett) long-run variance."""
    a = _clean(x)
    return float(a.mean() / np.sqrt(_lrv(a, lags) / len(a)))


def mde(x_design, n_holdout: int, mean_block: float = 30, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable effect: (z_{1-alpha} + z_power) * sqrt(LRV / n_holdout), LRV from the design series.

    `mean_block` is accepted for signature compatibility and is unused; the LRV is Newey-West with 30 lags.
    """
    z = sps.norm.ppf(1 - alpha) + sps.norm.ppf(power)
    return float(z * np.sqrt(_lrv(x_design, 30) / n_holdout))


def coverage_sim(
    phi: float,
    n: int = 330,
    true_mean: float = 1.0,
    n_sims: int = 2000,
    seed: int = 0,
    overlap: int | None = None,
    n_boot: int = 2000,
) -> float:
    """Share of simulated series whose bootstrap lower bound is at or below `true_mean`.

    Series are AR(1) with coefficient phi and unit innovations, centred on true_mean. With `overlap=k`, a daily
    AR(1) of length n+k-1 is simulated and the k-day rolling mean taken, giving n overlapping observations like
    the real 30-day windows. `n_boot` (default 2000, for speed) is the bootstrap size inside each simulation.
    """
    rng = np.random.default_rng(seed)
    m = n if overlap is None else n + overlap - 1
    e = rng.standard_normal((n_sims, m))
    z = np.empty_like(e)
    z[:, 0] = e[:, 0] / np.sqrt(1 - phi**2)  # stationary start
    for t in range(1, m):
        z[:, t] = phi * z[:, t - 1] + e[:, t]
    if overlap is not None:
        c = np.cumsum(np.pad(z, ((0, 0), (1, 0))), axis=1)
        z = (c[:, overlap:] - c[:, :-overlap]) / overlap
    z = z + true_mean
    hits = 0
    for i in range(n_sims):
        lo = float(np.quantile(_boot_means(z[i], 30, n_boot, rng), 0.05))
        hits += lo <= true_mean
    return hits / n_sims


def nonoverlap_t_lower(x_daily, window: int = 30) -> float:
    """Fallback: one-sided 95% Student-t lower bound on every `window`-th calendar day (from index 0); NaN if m < 3.

    `x_daily` is the calendar-aligned daily series (NaN on missing days). It is subsampled first and NaN dropped
    after, so the kept observations stay `window` calendar days apart (non-overlapping 30-day windows) and a missing
    day only drops its own window instead of shifting every later one.
    """
    a = _clean(np.asarray(x_daily, dtype=float)[::window])
    m = len(a)
    if m < 3:
        return float("nan")
    return float(a.mean() - sps.t.ppf(0.95, m - 1) * a.std(ddof=1) / np.sqrt(m))


def decide(lower: float, mde: float, delta: float) -> Literal["premium", "no_evidence", "underpowered"]:
    """Pre-registered rule: premium if lower > 0; else no_evidence if mde <= delta; else underpowered.

    Raises ValueError if any argument is non-finite (e.g. a failed or too-short series): the caller must handle it.
    """
    if not (np.isfinite(lower) and np.isfinite(mde) and np.isfinite(delta)):
        raise ValueError(f"decide needs finite inputs, got lower={lower}, mde={mde}, delta={delta}")
    if lower > 0:
        return "premium"
    return "no_evidence" if mde <= delta else "underpowered"
