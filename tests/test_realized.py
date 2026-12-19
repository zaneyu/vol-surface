import logging

import numpy as np
import pandas as pd
import pytest

from volsurface import realized

T0 = pd.Timestamp("2025-03-01", tz="UTC")


def _candles(closes, start=T0):
    ts = pd.date_range(start, periods=len(closes), freq="1min")
    return pd.DataFrame({"timestamp": ((ts - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(), "close": np.asarray(closes), "ts": ts})


def _gbm(sigma, days, seed, s0=50_000.0, start=T0 - pd.Timedelta(minutes=5)):
    """Candles from 5 minutes before T0 (the first grid point needs a close at or before start)."""
    n = int(days * 1440) + 5
    rng = np.random.default_rng(seed)
    r = rng.normal(-0.5 * sigma**2 / (365 * 1440), sigma / np.sqrt(365 * 1440), n)
    return _candles(s0 * np.exp(np.cumsum(r)), start)


def test_rv_of_planted_gbm():
    c = _gbm(0.5, 30, seed=1)
    end = T0 + pd.Timedelta(days=30)
    rv = realized._rv_from_frame(c, T0, end)
    assert rv == pytest.approx(0.25, rel=0.05)


def test_rv_nan_on_long_gap(caplog):
    c = _gbm(0.5, 1, seed=2)
    c = c[~((c["ts"] >= T0 + pd.Timedelta(hours=6)) & (c["ts"] < T0 + pd.Timedelta(hours=7)))]
    with caplog.at_level(logging.WARNING, logger="volsurface.realized"):
        rv = realized._rv_from_frame(c, T0, T0 + pd.Timedelta(days=1), instrument="BTC_USDC")
    assert np.isnan(rv)
    assert "BTC_USDC" in caplog.text and "gap" in caplog.text.lower()


def test_short_gap_is_forward_filled():
    c = _gbm(0.5, 1, seed=3)
    full = realized._rv_from_frame(c, T0, T0 + pd.Timedelta(days=1))
    # drop 3 consecutive 5-minute bars (15 minutes): still computable
    gapped = c[~((c["ts"] >= T0 + pd.Timedelta(hours=6)) & (c["ts"] < T0 + pd.Timedelta(hours=6, minutes=15)))]
    assert np.isfinite(realized._rv_from_frame(gapped, T0, T0 + pd.Timedelta(days=1)))
    # 4 missing bars -> NaN
    gapped4 = c[~((c["ts"] >= T0 + pd.Timedelta(hours=6)) & (c["ts"] < T0 + pd.Timedelta(hours=6, minutes=20)))]
    assert np.isnan(realized._rv_from_frame(gapped4, T0, T0 + pd.Timedelta(days=1)))
    assert np.isfinite(full)


def test_rv_no_lookahead_past_end():
    c = _gbm(0.5, 2, seed=4)
    end = T0 + pd.Timedelta(days=1)
    a = realized._rv_from_frame(c, T0, end)
    b = realized._rv_from_frame(c[c["ts"] < end], T0, end)
    assert a == b


def test_daily_rv_matches_window_rv():
    c = _gbm(0.5, 3, seed=5)
    s = realized.daily_rv(c, [T0.date(), (T0 + pd.Timedelta(days=1)).date()])
    assert list(s.index) == [T0.date(), (T0 + pd.Timedelta(days=1)).date()]
    assert s.iloc[0] == pytest.approx(realized._rv_from_frame(c, T0, T0 + pd.Timedelta(days=1)))
    assert 0.1 < s.iloc[1] < 0.5


def test_qlike_zero_at_equality():
    assert realized.qlike(0.3, 0.3) == pytest.approx(0.0)
    v = realized.qlike(np.array([0.2, 0.4, 0.3]), np.array([0.3, 0.3, 0.3]))
    assert (v > 0).sum() == 2 and v[2] == pytest.approx(0.0) and (v >= 0).all()


def _simulate_har(seed, n=3000, b0=0.02, bd=0.3, bw=0.4, bm=0.2, noise=0.01):
    rng = np.random.default_rng(seed)
    x = list(np.full(22, b0 / (1 - bd - bw - bm)))
    for _ in range(n):
        h = np.array(x)
        mu = b0 + bd * h[-1] + bw * h[-5:].mean() + bm * h[-22:].mean()
        x.append(max(mu + rng.normal(0, noise), 1e-4))
    return pd.Series(x)


@pytest.mark.parametrize("seed", range(10))
def test_har_recovers_ar_coefficients(seed):
    p = realized.har_fit(_simulate_har(seed))
    assert p.b0 == pytest.approx(0.02, abs=0.02)
    assert p.bd == pytest.approx(0.3, abs=0.1)
    assert p.bw == pytest.approx(0.4, abs=0.13)
    assert p.bm == pytest.approx(0.2, abs=0.11)


def test_har_forecast_constant_series_is_fixed_point():
    p = realized.HarParams(b0=0.02, bd=0.3, bw=0.4, bm=0.2)
    f = realized.har_forecast(p, [0.2] * 30, horizon=30)
    assert f == pytest.approx(0.2)
    assert realized.har_forecast(p, [0.5] * 30, horizon=1) == pytest.approx(0.02 + 0.9 * 0.5)


def test_rv_loads_through_store_with_lock(locked):
    from volsurface.periods import HoldoutLocked

    with pytest.raises(HoldoutLocked):
        realized.rv("BTC_USDC", pd.Timestamp("2025-12-02", tz="UTC"), pd.Timestamp("2025-12-20", tz="UTC"))
