import time

import numpy as np
import pytest
from scipy import stats as sps

from volsurface import stats


def test_bootstrap_lower_below_mean_iid():
    x = np.random.default_rng(1).normal(1.0, 1.0, 300)
    lo = stats.stationary_bootstrap_lower(x, mean_block=30, n_boot=2000, seed=3)
    assert lo < x.mean()
    assert lo > x.mean() - 0.5


def test_bootstrap_drops_nan_and_is_deterministic():
    x = np.random.default_rng(1).normal(1.0, 1.0, 200)
    xn = np.concatenate([x, [np.nan, np.nan]])
    a = stats.stationary_bootstrap_lower(xn, n_boot=500, seed=5)
    b = stats.stationary_bootstrap_lower(x, n_boot=500, seed=5)
    assert a == b


def test_bootstrap_speed():
    x = np.random.default_rng(1).normal(size=350)
    t0 = time.perf_counter()
    stats.stationary_bootstrap_lower(x, n_boot=10000)
    assert time.perf_counter() - t0 < 1.0


def test_hac_equals_ols_t_when_lags_0():
    x = np.random.default_rng(2).normal(0.3, 2.0, 120)
    expected = sps.ttest_1samp(x, 0.0).statistic
    assert stats.hac_t(x, lags=0) == pytest.approx(expected, rel=1e-12)


def test_hac_t_shrinks_with_positive_autocorrelation():
    rng = np.random.default_rng(3)
    e = rng.normal(size=400)
    x = 0.2 + np.convolve(e, np.ones(30) / 30, mode="valid")
    assert abs(stats.hac_t(x, lags=30)) < abs(stats.hac_t(x, lags=0))


def test_mde_formula():
    x = np.random.default_rng(4).normal(0.0, 2.0, 300)
    m = stats.mde(x, n_holdout=350)
    z = sps.norm.ppf(0.95) + sps.norm.ppf(0.8)
    lrv = stats._lrv(x, 30)
    assert m == pytest.approx(z * np.sqrt(lrv / 350))
    assert stats.mde(x, n_holdout=700) < m


def test_coverage_iid_near_95():
    t0 = time.perf_counter()
    cov = stats.coverage_sim(0.0, n=330, n_sims=2000, seed=0, n_boot=1000)
    print(f"coverage phi=0: {cov:.4f} in {time.perf_counter() - t0:.1f}s")
    assert 0.90 <= cov <= 0.98


def test_coverage_overlap_runs():
    cov = stats.coverage_sim(0.5, n=330, n_sims=100, seed=1, overlap=30, n_boot=500)
    assert 0.0 <= cov < 0.95  # block bootstrap undercovers on overlapping windows (about 0.87)


def test_nonoverlap_t_lower_planted():
    x = np.full(330, 2.0) + np.random.default_rng(5).normal(0, 0.1, 330)
    lo = stats.nonoverlap_t_lower(x, window=30)
    sub = x[::30]
    m = len(sub)
    assert m == 11
    assert lo == pytest.approx(sub.mean() - sps.t.ppf(0.95, m - 1) * sub.std(ddof=1) / np.sqrt(m))
    assert np.isnan(stats.nonoverlap_t_lower(x[:40], window=30))


def test_nonoverlap_t_lower_subsamples_calendar_before_dropping_nan():
    x = np.arange(330, dtype=float)
    x[[0, 45, 61]] = np.nan  # day 0 is a sampled day; 45 and 61 are not
    sub = np.arange(30, 330, 30, dtype=float)  # days 30, 60, ..., 300: still 30 calendar days apart
    m = len(sub)
    expect = sub.mean() - sps.t.ppf(0.95, m - 1) * sub.std(ddof=1) / np.sqrt(m)
    assert stats.nonoverlap_t_lower(x, window=30) == pytest.approx(expect)


def test_decide_table():
    assert stats.decide(0.1, 99.0, 0.0) == "premium"
    assert stats.decide(0.1, 0.0, 99.0) == "premium"
    assert stats.decide(-0.1, 0.5, 1.0) == "no_evidence"
    assert stats.decide(-0.1, 1.0, 1.0) == "no_evidence"
    assert stats.decide(-0.1, 2.0, 1.0) == "underpowered"
    assert stats.decide(0.0, 2.0, 1.0) == "underpowered"


@pytest.mark.parametrize("args", [(np.nan, 1.0, 1.0), (-0.1, np.nan, 1.0), (-0.1, 1.0, np.nan), (np.inf, 1.0, 1.0)])
def test_decide_rejects_non_finite(args):
    with pytest.raises(ValueError, match="finite"):
        stats.decide(*args)
