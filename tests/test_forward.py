import numpy as np
import pandas as pd
import pytest

from volsurface import black76, forward

AT = pd.Timestamp("2025-03-03 08:00", tz="UTC")
YEAR = 365 * 86400


def _T(expiry, at=AT):
    return (expiry - at).total_seconds() / YEAR


def _prints(F, expiry, strikes, sigma=0.6, dir_c="buy", dir_p="buy", dt_ms=2000, at=AT):
    T = _T(expiry, at)
    rows = []
    base = int(at.timestamp() * 1000) - 600_000
    for i, K in enumerate(strikes):
        for kind, d, off in (("C", dir_c, 0), ("P", dir_p, dt_ms)):
            rows.append({"expiry": expiry, "strike": K, "opt_kind": kind, "direction": d,
                         "timestamp": base + i * 1000 + off, "price": black76.price_coin(F, K, T, sigma, kind),
                         "block_trade_id": None, "combo_id": None})
    return pd.DataFrame(rows)


EXP = pd.Timestamp("2025-03-28 08:00", tz="UTC")


def test_parity_recovers_planted_forward():
    tr = _prints(97000.0, EXP, [90000, 95000, 97000, 100000, 105000])
    assert abs(forward.parity_forward(tr, EXP, AT) / 97000 - 1) < 1e-6


def test_parity_ignores_mixed_side_pairs():
    tr = _prints(97000.0, EXP, [90000, 95000, 97000, 100000], dir_c="buy", dir_p="sell")
    assert forward.parity_forward(tr, EXP, AT) is None


def test_parity_needs_three_pairs():
    assert forward.parity_forward(_prints(97000.0, EXP, [95000, 100000]), EXP, AT) is None
    assert forward.parity_forward(_prints(97000.0, EXP, [95000, 97000, 100000]), EXP, AT) is not None


def test_parity_excludes_block_and_combo_and_far_pairs():
    tr = _prints(97000.0, EXP, [95000, 97000, 100000])
    tr.loc[0, "block_trade_id"] = "x"
    assert forward.parity_forward(tr, EXP, AT) is None
    tr = _prints(97000.0, EXP, [95000, 97000, 100000], dt_ms=61_000)
    assert forward.parity_forward(tr, EXP, AT) is None


def test_parity_nonpositive_denominator_none():
    tr = _prints(97000.0, EXP, [95000, 97000, 100000])
    tr.loc[tr.opt_kind == "C", "price"] = 2.0  # 1 - c + p <= 0
    assert forward.parity_forward(tr, EXP, AT) is None


E1 = pd.Timestamp("2025-03-28 08:00", tz="UTC")
E2 = pd.Timestamp("2025-06-27 08:00", tz="UTC")
E3 = pd.Timestamp("2025-05-02 08:00", tz="UTC")
S = 100000.0


def test_curve_prefers_future():
    c = forward.forward_curve(AT, {E1: 100500.0}, S, {E1: 100900.0})
    assert c(E1) == (100500.0, "future")
    c = forward.forward_curve(AT, {}, S, {E1: 100900.0})
    assert c(E1) == (100900.0, "parity")
    # a future with the same date but a different time of day still matches
    c = forward.forward_curve(AT, {E1.replace(hour=0): 100500.0}, S, {})
    assert c(E1)[1] == "future"


def test_curve_interp_linear_in_T():
    f1, f2 = 100500.0, 102000.0
    c = forward.forward_curve(AT, {E1: f1, E2: f2}, S, {})
    b1, b2 = np.log(f1 / S) / _T(E1), np.log(f2 / S) / _T(E2)
    F, src = c(E3)
    assert src == "interp"
    w = (_T(E3) - _T(E1)) / (_T(E2) - _T(E1))
    assert F == pytest.approx(S * np.exp((b1 + w * (b2 - b1)) * _T(E3)), rel=1e-12)
    # before the first node, the basis is the first node's basis (b(0) := b(T1))
    e0 = pd.Timestamp("2025-03-10 08:00", tz="UTC")
    assert c(e0)[0] == pytest.approx(S * np.exp(b1 * _T(e0)), rel=1e-12)


def test_curve_flat_beyond_last_node():
    f1, f2 = 100500.0, 102000.0
    c = forward.forward_curve(AT, {E1: f1, E2: f2}, S, {})
    far = E2 + (E2 - AT)  # ~2x the last T
    F, src = c(far)
    assert src == "interp"
    assert np.log(F / S) / _T(far) == pytest.approx(np.log(f2 / S) / _T(E2), rel=1e-12)


def test_curve_no_nodes_is_spot():
    assert forward.forward_curve(AT, {}, S, {})(E1) == (S, "interp")


def test_iv_field_discrepancy_zero_on_consistent_data():
    F, sigma = 97000.0, 0.55
    rows = []
    for K, kind in [(90000, "P"), (97000, "C"), (105000, "C"), (95000, "P")]:
        ts = AT - pd.Timedelta(minutes=5)
        rows.append({"expiry": EXP, "strike": K, "opt_kind": kind, "timestamp": int(ts.timestamp() * 1000),
                     "price": black76.price_coin(F, K, _T(EXP, ts), sigma, kind), "iv": sigma * 100})
    d = forward.iv_field_discrepancy(pd.DataFrame(rows), lambda e: (F, "future"))
    assert np.allclose(d.to_numpy(), 0, atol=1e-8)
    d2 = forward.iv_field_discrepancy(pd.DataFrame(rows), lambda e: (F * 1.01, "future"))
    assert np.allclose(d2.to_numpy(), 1 / 1.01 - 1, atol=1e-6)


def _write_candles(root, split, inst, day, rows):
    d = root / split / "candles" / inst
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["timestamp", "close"])
    for c in ("open", "high", "low"):
        df[c] = df["close"]
    df["volume"] = 1.0
    df["cost"] = 1.0
    df.to_parquet(d / f"{day}.parquet")


@pytest.fixture
def data(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("data")
    monkeypatch.setenv("VOLSURFACE_DATA", str(root))
    return root


def test_curve_at_builds_from_store_without_lookahead(data):
    at = pd.Timestamp("2025-03-03 08:00", tz="UTC")
    ms = int(at.timestamp() * 1000)
    # candle starting exactly at `at` (and a later one) must never be used
    _write_candles(data, "design", "BTC-PERPETUAL", "2025-03-03",
                   [(ms - 120_000, 99_000.0), (ms - 60_000, 100_000.0), (ms, 555.0), (ms + 60_000, 777.0)])
    _write_candles(data, "design", "BTC-28MAR25", "2025-03-03", [(ms - 60_000, 100_700.0), (ms, 1.0)])
    _write_candles(data, "design", "BTC-PERPETUAL", "2025-03-02", [])
    trades = _prints(100_900.0, E2, [90000, 100000, 110000], at=at)
    trades["instrument_name"] = [f"BTC-27JUN25-{int(k)}-{c}" for k, c in zip(trades.strike, trades.opt_kind)]
    trades = trades.drop(columns=["expiry", "strike", "opt_kind"])
    d = data / "design" / "trades" / "BTC" / "option"
    d.mkdir(parents=True)
    trades.to_parquet(d / "2025-03-03.parquet")
    c = forward.curve_at(at, "BTC")
    assert c(E1) == (100_700.0, "future")
    F, src = c(E2)
    assert src == "parity" and abs(F / 100_900.0 - 1) < 1e-6
    assert c(E3)[1] == "interp"


def test_curve_at_locked(locked):
    with pytest.raises(Exception, match="holdout"):
        forward.curve_at(pd.Timestamp("2026-01-05 08:00", tz="UTC"), "BTC")


def test_curve_min_node_T_excludes_near_expiry_basis():
    at = AT + pd.Timedelta(hours=12)
    near = pd.Timestamp("2025-03-04 08:00", tz="UTC")  # T = 0.5 day; its basis ln(F/S)/T is huge
    f_near, f2 = 100_500.0, 102_000.0
    default = forward.forward_curve(at, {near: f_near, E2: f2}, S, {})
    clipped = forward.forward_curve(at, {near: f_near, E2: f2}, S, {}, min_node_T=1 / 365)
    b_near, b2 = np.log(f_near / S) / _T(near, at), np.log(f2 / S) / _T(E2, at)
    # default behaviour unchanged: the near node is used, so the basis at E3 lies between b2 and b_near
    assert b2 < np.log(default(E3)[0] / S) / _T(E3, at) < b_near
    # with the near node excluded, interpolation uses only E2: flat at E2's basis
    assert np.log(clipped(E3)[0] / S) / _T(E3, at) == pytest.approx(b2, rel=1e-12)
    # the excluded expiry's own future is still returned directly
    assert clipped(near) == (f_near, "future")


def test_curve_at_passes_min_node_T(data, monkeypatch):
    at = pd.Timestamp("2025-03-03 08:00", tz="UTC")
    ms = int(at.timestamp() * 1000)
    _write_candles(data, "design", "BTC-PERPETUAL", "2025-03-03", [(ms - 60_000, 100_000.0)])
    _write_candles(data, "design", "BTC-4MAR25", "2025-03-03", [(ms - 60_000, 100_400.0)])  # T = 1 day
    _write_candles(data, "design", "BTC-28MAR25", "2025-03-03", [(ms - 60_000, 100_700.0)])
    keep = forward.curve_at(at, "BTC")
    drop = forward.curve_at(at, "BTC", min_node_T=1.5 / 365)
    mid = pd.Timestamp("2025-03-14 08:00", tz="UTC")
    b1 = np.log(100_700.0 / 100_000.0) / _T(E1)
    assert np.log(keep(mid)[0] / 100_000.0) / _T(mid) > b1 * 1.5  # pulled up by the 1-day node
    assert np.log(drop(mid)[0] / 100_000.0) / _T(mid) == pytest.approx(b1, rel=1e-12)


def test_curve_inputs_skips_zero_filled_candles_of_an_untraded_future(data):
    """Deribit reports close = 0 for a newly listed future until its first print; 0 is not a price."""
    at = pd.Timestamp("2025-03-03 08:00", tz="UTC")
    ms = int(at.timestamp() * 1000)
    _write_candles(data, "design", "BTC-PERPETUAL", "2025-03-03", [(ms - 60_000, 100_000.0)])
    _write_candles(data, "design", "BTC-28MAR25", "2025-03-03", [(ms - 120_000, 0.0), (ms - 60_000, 0.0)])
    _write_candles(data, "design", "BTC-27JUN25", "2025-03-03", [(ms - 60_000, 102_000.0)])
    fut, perp, parity = forward.curve_inputs(at, "BTC")
    assert fut == {E2: 102_000.0} and perp == 100_000.0 and parity == {}
    F, src = forward.curve_at(at, "BTC")(E1)
    assert src == "interp" and 100_000.0 < F < 102_000.0


def test_curve_inputs_zero_perp_is_no_perp(data):
    at = pd.Timestamp("2025-03-03 08:00", tz="UTC")
    ms = int(at.timestamp() * 1000)
    _write_candles(data, "design", "BTC-PERPETUAL", "2025-03-03", [(ms - 60_000, 0.0)])
    with pytest.raises(ValueError, match="no BTC-PERPETUAL candle"):
        forward.curve_inputs(at, "BTC")
