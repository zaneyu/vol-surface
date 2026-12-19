import numpy as np
import pandas as pd
import pytest

from volsurface import black76, costs, snapshot, ssvi

AT = pd.Timestamp("2025-03-03 12:00", tz="UTC")
E30 = pd.Timestamp("2025-04-02 08:00", tz="UTC")
E60 = pd.Timestamp("2025-05-02 08:00", tz="UTC")
ES = pd.Timestamp("2025-03-05 08:00", tz="UTC")  # T(AT) = 1.83 days
F0 = 100_000.0
YEAR = 365 * 86400
STRIKES = [80_000, 85_000, 90_000, 95_000, 100_000, 105_000, 110_000, 118_000, 125_000]
CFG = snapshot.SnapshotCfg(window_h=1, weight_cap=20.0, direction_aware=True)


def _T(expiry, ts):
    return (expiry - ts).total_seconds() / YEAR


def _flat(k):
    return 0.6


def _rows(expiry, strikes, F=F0, sigma=_flat, at=AT, minutes_ago=(10,), dirs=("buy", "sell"), kind=None, **extra):
    rows = []
    for K in strikes:
        for m in minutes_ago:
            for d in dirs:
                ts = at - pd.Timedelta(minutes=m)
                kd = kind or ("C" if K >= F else "P")
                px = black76.price_coin(F, K, _T(expiry, ts), sigma(np.log(K / F)), kd)
                name = f"BTC-{expiry.day}{expiry.strftime('%b').upper()}{expiry.strftime('%y')}-{int(K)}-{kd}"
                rows.append({"instrument_name": name, "expiry": expiry, "strike": float(K), "opt_kind": kd,
                             "direction": d, "timestamp": int(ts.timestamp() * 1000), "price": px,
                             "mark_price": px, "iv": 100 * sigma(np.log(K / F)), "amount": 1.0,
                             "block_trade_id": None, "combo_id": None, **extra})
    return pd.DataFrame(rows)


def _curve(F=F0):
    return lambda e: (F, "future")


def _proxy(edge=0.0005):
    tr = _rows(E30, STRIKES)
    side = np.where(tr["direction"] == "buy", 1.0, -1.0)
    tr["mark_price"] = tr["price"] - side * edge
    return costs.spread_proxy(tr, _curve())


PROXY = _proxy()


def test_clean_counts_reasons():  # RF4
    good = _rows(E30, [105_000], dirs=("buy",))
    block = _rows(E30, [110_000], dirs=("buy",), block_trade_id="B1")
    combo = _rows(E30, [110_000], dirs=("buy",), combo_id="C1")
    at_intrinsic = _rows(E30, [90_000], dirs=("buy",), kind="C")  # ITM call
    at_intrinsic["price"] = (F0 - 90_000) / F0  # iv = 0
    at_intrinsic["iv"] = 0.0
    below = _rows(E30, [110_000], dirs=("buy",), kind="P")  # ITM put
    below["price"] = (110_000 - F0) / F0 - 0.001  # below intrinsic
    short = _rows(ES, [105_000], dirs=("buy",))
    kept, dropped = snapshot.clean(pd.concat([good, block, combo, at_intrinsic, below, short], ignore_index=True),
                                   _curve())
    assert len(kept) == 1
    assert dropped == {"block": 1, "combo": 1, "iv_nan": 2, "T_lt_2d": 1}
    # a valid price carrying Deribit iv = 0 is also excluded as iv_nan
    q = _rows(E30, [105_000], dirs=("buy",))
    q["iv"] = 0.0
    assert snapshot.clean(q, _curve())[1] == {"iv_nan": 1}


def test_itm_prints_inverted_via_otm_leg():
    tr = pd.concat([_rows(E30, [90_000], kind="C"), _rows(E30, [110_000], kind="P")], ignore_index=True)
    kept, dropped = snapshot.clean(tr, _curve())
    assert not dropped
    assert list(kept["otm_kind"]) == ["P", "P", "C", "C"]
    assert np.allclose(kept["sigma"], 0.6, atol=1e-8)


def test_clean_moves_forward_with_index_price():
    rows = []
    for i, S in enumerate([99_000.0, 100_000.0, 101_000.0]):  # last print's index is the reference
        F = F0 * S / 101_000.0
        r = _rows(E30, [95_000, 105_000], F=F, minutes_ago=(30 - 10 * i,), index_price=S)
        rows.append(r)
    kept, _ = snapshot.clean(pd.concat(rows, ignore_index=True), _curve())
    assert np.allclose(kept["sigma"], 0.6, atol=1e-8)
    assert np.allclose(kept["F"], F0 * kept["index_price"] / 101_000.0, rtol=1e-12)


def test_filters_drop_wide_k_and_short_T():
    good = _rows(E30, STRIKES)
    wide = _rows(E30, [200_000])  # k = 0.69 > 3 * 0.6 * sqrt(30/365) = 0.52
    short_now = _rows(ES, STRIKES)  # T at trade < 2 days: dropped in clean
    short_old = _rows(ES, STRIKES, minutes_ago=(330,))  # T at trade > 2 days, T(at) < 2 days: expiry-level
    tr = pd.concat([good, wide, short_now, short_old], ignore_index=True)
    snap = snapshot.build(AT, tr, _curve(), snapshot.SnapshotCfg(6, 20.0, True), PROXY)
    assert snap.coverage["dropped"]["wide_k"] == 2
    assert snap.coverage["dropped"]["T_lt_2d"] == len(short_now)
    assert snap.coverage["expiry_reasons"] == {ES: "T_lt_2d"}
    assert list(snap.T) == [E30]
    lim = 3 * snap.atm_vol[E30] * np.sqrt(snap.T[E30])
    assert np.max(np.abs(snap.slices[0].k)) <= lim
    assert snap.coverage["usable"] and set(snap.fits) == {"svi", "ssvi", "sabr", "spline"}


def test_expiry_with_4_strikes_is_skipped_and_counted():  # RF1
    tr = pd.concat([_rows(E30, STRIKES), _rows(E60, [90_000, 95_000, 105_000, 110_000])], ignore_index=True)
    snap = snapshot.build(AT, tr, _curve(), CFG, PROXY)
    assert snap.coverage["expiry_reasons"] == {E60: "lt_5_strikes"}
    assert snap.coverage["expiries_seen"] == 2 and snap.coverage["expiries_kept"] == 1
    assert list(snap.fits["svi"]) == [E30] and list(snap.fits["spline"]) == [E30]
    assert list(snap.fits["ssvi"].theta) == [pytest.approx(snap.T[E30])]


def test_no_usable_expiry_gives_empty_fits_not_nan():  # RF1
    tr = _rows(E60, [90_000, 95_000, 105_000, 110_000])
    for t in (tr, tr.iloc[:0], _rows(E60, [105_000, 110_000, 115_000, 120_000, 125_000])):
        snap = snapshot.build(AT, t, _curve(), CFG, PROXY)
        assert snap.fits == {} and snap.slices == [] and snap.coverage["usable"] is False
        assert snapshot.score_oos(snap, tr, _curve()) == {}
        assert snapshot.mark_iv_rmse(snap, tr) == {}
    assert snap.coverage["expiry_reasons"] == {E60: "one_side_of_F"}


def test_failed_model_is_recorded_not_raised(monkeypatch):  # RF1
    def boom(slices):
        raise RuntimeError("SSVI fit failed to find a feasible solution")

    monkeypatch.setattr(ssvi, "fit", boom)
    snap = snapshot.build(AT, _rows(E30, STRIKES), _curve(), CFG, PROXY)
    assert "ssvi" not in snap.fits and set(snap.fits) == {"svi", "sabr", "spline"}
    assert "feasible" in snap.coverage["fit_failures"]["ssvi"]["all"]
    assert snap.coverage["usable"]


def _side_weights(snap, K):
    p = snap.prints[snap.prints["strike"] == K]
    return p.loc[p["side"] > 0, "weight"].sum(), p.loc[p["side"] < 0, "weight"].sum()


def test_direction_aware_equalizes_side_weight():
    tr = pd.concat([_rows(E30, STRIKES), _rows(E30, [105_000], dirs=("buy", "buy"))], ignore_index=True)
    buy, sell = _side_weights(snapshot.build(AT, tr, _curve(), CFG, PROXY), 105_000)
    assert buy == pytest.approx(sell, rel=1e-12)
    cfg = snapshot.SnapshotCfg(1, 20.0, False)
    buy, sell = _side_weights(snapshot.build(AT, tr, _curve(), cfg, PROXY), 105_000)
    assert buy == pytest.approx(3 * sell, rel=1e-9)


def test_one_sided_strike_shifted_by_proxy():
    both = [K for K in STRIKES if K not in (90_000, 110_000)]
    tr = pd.concat([_rows(E30, both), _rows(E30, [110_000], dirs=("buy",) * 2), _rows(E30, [90_000], dirs=("sell",))],
                   ignore_index=True)
    snap = snapshot.build(AT, tr, _curve(), CFG, PROXY)
    assert snap.coverage["one_sided_adjusted"] == 3
    edge = costs.proxy_lookup(PROXY, 0.0, 0.6, snap.T[E30])
    assert edge == pytest.approx(0.0005)
    T = _T(E30, AT - pd.Timedelta(minutes=10))
    for K, kind, side in ((110_000, "C", 1), (90_000, "P", -1)):
        p = snap.prints[snap.prints["strike"] == K]
        px = black76.price_coin(F0, K, T, 0.6, kind) - side * edge  # shifted toward mid
        assert np.allclose(p["sigma"], black76.implied_vol(px, F0, K, T, kind), atol=1e-9)
    assert np.allclose(snap.prints.loc[snap.prints["strike"] == 100_000, "sigma"], 0.6, atol=1e-8)
    off = snapshot.build(AT, tr, _curve(), snapshot.SnapshotCfg(1, 20.0, False), PROXY)
    assert off.coverage["one_sided_adjusted"] == 0
    assert np.allclose(off.prints["sigma"], 0.6, atol=1e-8)


def test_missing_proxy_leaves_one_sided_unshifted_and_counted():  # RF1
    tr = pd.concat([_rows(E30, STRIKES), _rows(E30, [140_000], dirs=("buy",))], ignore_index=True)
    empty = costs.spread_proxy(tr.iloc[:0], _curve())
    for proxy in (None, empty):
        snap = snapshot.build(AT, tr, _curve(), CFG, proxy)
        assert snap.coverage["one_sided_adjusted"] == 0 and snap.coverage["one_sided_unadjusted"] == 1
        assert snap.coverage["usable"]


def test_weight_cap_binds():
    snap = snapshot.build(AT, _rows(E30, STRIKES), _curve(), snapshot.SnapshotCfg(1, 1.1, False), PROXY)
    w = snap.prints["weight"]
    assert w.max() == pytest.approx(1.1) and w.min() < 1.0


# planted static SSVI smile in k (rho = -0.5 gives enough skew that a stale forward is visible)
T_REF = _T(E30, AT)
PLANT = ssvi.SSVIParams({T_REF: 0.36 * T_REF}, rho=-0.5, eta=1.0, gamma=0.5)
GRID = np.round(F0 * np.exp(np.linspace(-0.4, 0.4, 17)), -2)


def _smile(k):
    return float(np.sqrt(PLANT.w(k, T_REF) / T_REF))


def test_oos_uses_new_forward():
    tr_t = _rows(E30, GRID, sigma=_smile, minutes_ago=(30,))
    F1 = F0 * 1.02
    tr_next = _rows(E30, GRID, F=F1, sigma=_smile, at=AT + pd.Timedelta(hours=1), minutes_ago=(30,))
    snap = snapshot.build(AT, tr_t, _curve(), CFG, PROXY)
    assert snap.forwards == {E30: F0} and snap.forward_source == {E30: "future"}
    oos = snapshot.score_oos(snap, tr_next, _curve(F1))
    assert set(oos) == {"svi", "ssvi", "sabr", "spline"}
    assert oos["ssvi"] < 1e-3 and oos["svi"] < 1e-3
    assert all(np.isfinite(v) for v in oos.values())
    stale = snapshot.score_oos(snap, tr_next, _curve())
    assert stale["ssvi"] > 5e-3


def test_mark_iv_rmse_on_consistent_marks():
    tr = _rows(E30, GRID, sigma=_smile)
    snap = snapshot.build(AT, tr, _curve(), CFG, PROXY)
    r = snapshot.mark_iv_rmse(snap, tr)
    assert r["ssvi"] < 1e-3 and r["svi"] < 1e-3
    tr["mark_price"] = tr["price"] * 1.05
    assert snapshot.mark_iv_rmse(snap, tr)["ssvi"] > 1e-3


def test_forward_sensitivity_planted():
    tr = _rows(E30, STRIKES)
    bump = 0.01
    tab = snapshot.forward_sensitivity(AT, tr, CFG, bump=bump, curve=_curve(), proxy=PROXY)
    assert set(tab["expiry"]) == {E30}
    assert (tab.loc[tab["m_hi"] <= 0, "iv_per_pct"] > 0).all()  # puts: higher F, higher IV
    assert (tab.loc[tab["m_lo"] >= 0, "iv_per_pct"] < 0).all()  # calls: higher F, lower IV
    assert tab["n"].sum() == len(tr)
    T = _T(E30, AT - pd.Timedelta(minutes=10))
    row = tab[(tab["m_lo"] == 0.0) & (tab["m_hi"] == 0.5)].iloc[0]  # k in [0, 0.5 sigma sqrt T): 100k and 105k
    exp = []
    for K in (100_000, 105_000):
        c = black76.price_coin(F0, K, T, 0.6, "C")
        up, dn = (black76.implied_vol(c, F0 * f, K, T, "C") for f in (1 + bump, 1 - bump))
        exp.append((up - dn) / (2 * bump * 100))
    assert row["n"] == 4
    assert row["iv_per_pct"] == pytest.approx(np.mean(exp), rel=1e-6)
    assert np.isfinite(tab["ssvi_per_pct"]).all()


def test_candidates_yaml():
    c = snapshot.candidates()
    assert len(c) == 12
    assert {x.window_h for x in c} == {1, 3, 6} and {x.weight_cap for x in c} == {5.0, 20.0}
    assert {x.direction_aware for x in c} == {True, False}
