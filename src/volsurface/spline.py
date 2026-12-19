"""Smoothing-spline baseline in total variance against k, per expiry. Not arbitrage-checked by construction."""

from collections.abc import Callable

import numpy as np
from scipy.interpolate import make_smoothing_spline

MIN_DISTINCT_K = 5


def fit(k, w, weights) -> Callable:
    k = np.asarray(k, dtype=float)
    w = np.asarray(w, dtype=float)
    weights = np.asarray(weights, dtype=float)
    uk, inv = np.unique(k, return_inverse=True)
    if uk.size < MIN_DISTINCT_K:
        raise ValueError(f"need at least {MIN_DISTINCT_K} distinct k, got {uk.size}")
    wsum = np.bincount(inv, weights=weights)
    wmean = np.bincount(inv, weights=weights * w) / wsum
    return make_smoothing_spline(uk, wmean, w=wsum, lam=None)
