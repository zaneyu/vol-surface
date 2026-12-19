import datetime as dt

import numpy as np
import pandas as pd
import pytest
import yaml

from volsurface import costs

D = dt.date(2025, 6, 1)
EXP = pd.Timestamp("2025-07-01 08:00", tz="UTC")
FRI = pd.Timestamp("2025-06-27 08:00", tz="UTC")  # Friday
TS = int(pd.Timestamp("2025-06-01 08:00", tz="UTC").timestamp() * 1000)  # 30 days to expiry


def test_option_fee_capped():
    assert costs.option_fee_coin(1, 0.001, D) == pytest.approx(0.000125)


def test_option_fee_uncapped():
    assert costs.option_fee_coin(2, 0.05, D) == pytest.approx(2 * 0.0003)


def test_fee_regime_by_date(tmp_path, monkeypatch):
    p = tmp_path / "fees.yaml"
    base = {"option_cap": 0.125, "delivery_rate": 0.00015, "delivery_cap": 0.125, "source_url": "x",
            "checked": dt.date(2026, 12, 18)}
    p.write_text(yaml.safe_dump([
        {**base, "effective_from": dt.date(2025, 1, 1), "option_taker": 0.0003, "perp_taker": 0.0005},
        {**base, "effective_from": dt.date(2026, 1, 1), "option_taker": 0.0004, "perp_taker": 0.0002},
    ]))
    monkeypatch.setattr(costs, "FEES_PATH", p)
    assert costs.option_fee_coin(1, 0.5, dt.date(2025, 12, 31)) == pytest.approx(0.0003)
    assert costs.option_fee_coin(1, 0.5, dt.date(2026, 1, 1)) == pytest.approx(0.0004)
    assert costs.perp_fee_usd(1e6, pd.Timestamp("2026-06-01", tz="UTC")) == pytest.approx(200.0)
    with pytest.raises(ValueError):
        costs.option_fee_coin(1, 0.5, dt.date(2024, 1, 1))


def test_shipped_schedule_matches_contracts_yaml():
    c = yaml.safe_load((costs.FEES_PATH.parent / "contracts.yaml").read_text())
    last = costs.load_fees()[-1]
    assert last["perp_taker"] == c["BTC-PERPETUAL"]["taker_fee"] == c["ETH-PERPETUAL"]["taker_fee"]
    assert last["option_taker"] == c["options"]["taker_fee_underlying"]


def test_perp_fee_and_delivery():
    assert costs.perp_fee_usd(1e6, D) == pytest.approx(500.0)
    assert costs.perp_fee_usd(1e6, dt.date(2026, 12, 1)) == pytest.approx(350.0)
    assert costs.delivery_fee_coin(2, 0.1, D, FRI) == pytest.approx(2 * 0.00015)
    assert costs.delivery_fee_coin(2, 0.0005, D, FRI) == pytest.approx(2 * 0.125 * 0.0005)
    assert costs.delivery_fee_coin(2, 0.0, D, FRI) == 0.0


def test_delivery_fee_raises_when_unconfirmed(tmp_path, monkeypatch):
    p = tmp_path / "fees.yaml"
    p.write_text(yaml.safe_dump([{"effective_from": dt.date(2025, 1, 1), "option_taker": 0.0003, "option_cap": 0.125,
                                  "delivery_rate": None, "delivery_cap": None, "perp_taker": 0.0005,
                                  "source_url": "x", "checked": dt.date(2026, 12, 18)}]))
    monkeypatch.setattr(costs, "FEES_PATH", p)
    with pytest.raises(ValueError, match="delivery"):
        costs.delivery_fee_coin(1, 0.1, D, FRI)


def test_hedge_slippage_usd():
    # 1 tick 0.5 USD * 100 contracts * 10 USD / 50_000 USD per BTC
    assert costs.hedge_slippage_usd(-100, "BTC", 50_000.0) == pytest.approx(0.5 * 100 * 10 / 50_000)
    assert costs.hedge_slippage_usd(40, "ETH", 2_000.0, ticks=5) == pytest.approx(5 * 0.05 * 40 * 1 / 2_000)


def _trades(rows):
    df = pd.DataFrame(rows)
    for c, v in {"expiry": EXP, "strike": 100.0, "opt_kind": "C", "timestamp": TS, "iv": 50.0, "mark_price": 0.01,
                 "block_trade_id": None, "combo_id": None}.items():
        df[c] = df[c].where(df[c].notna(), v) if c in df else v
    return df


def test_spread_proxy_sign():
    t = _trades([{"direction": "buy", "price": 0.0105}, {"direction": "sell", "price": 0.0095}])
    out = costs.spread_proxy(t, lambda e: 100.0, costs.BUCKETS)
    assert len(out) == 1
    r = out.iloc[0]
    assert r["median_coin"] == pytest.approx(0.0005)
    assert r["median_frac"] == pytest.approx(0.05)
    assert r["n"] == 2 and r["m_bucket"] == 0 and r["t_bucket"] == 2


def test_spread_proxy_accepts_tuple_forward():
    t = _trades([{"direction": "buy", "price": 0.0105}])
    out = costs.spread_proxy(t, lambda e: (100.0, "future"), costs.BUCKETS)
    assert out.iloc[0]["n"] == 1


def test_spread_proxy_excludes_block_and_combo():
    t = _trades([
        {"direction": "buy", "price": 0.0105},
        {"direction": "buy", "price": 0.5, "block_trade_id": "b1"},
        {"direction": "buy", "price": 0.5, "combo_id": "c1"},
    ])
    out = costs.spread_proxy(t, lambda e: 100.0, costs.BUCKETS)
    assert out["n"].sum() == 1
    assert out.iloc[0]["median_coin"] == pytest.approx(0.0005)


def test_spread_proxy_drops_unbucketable():
    t = _trades([{"direction": "buy", "price": 0.0105},
                 {"direction": "buy", "price": 0.0105, "iv": 0.0},
                 {"direction": "buy", "price": 0.0105, "strike": 1000.0},   # far wing, |k|/(sigma sqrt T) > 3
                 {"direction": "buy", "price": 0.0105, "timestamp": TS + 29 * 86_400_000}])  # 1 day to expiry
    out = costs.spread_proxy(t, lambda e: 100.0, costs.BUCKETS)
    assert out["n"].sum() == 1


def test_proxy_lookup_bucket_and_pooled_fallback():
    big = [{"direction": "buy", "price": 0.0110}] * 30  # edge +0.001, n = 30 in bucket (0, 2)
    small = [{"direction": "buy", "price": 0.0130}] * 3  # edge +0.003, ATM strike, 8 days -> bucket (0, 1)
    t = _trades(big + small)
    t.loc[t.index[30:], "timestamp"] = TS + 22 * 86_400_000
    df = costs.spread_proxy(t, lambda e: 100.0, costs.BUCKETS)
    sig, T = 0.5, 30 / 365
    assert costs.proxy_lookup(df, 0.0, sig, T) == pytest.approx(0.001)
    pooled = float(np.median([0.001] * 30 + [0.003] * 3))
    assert costs.proxy_lookup(df, 0.0, sig, 8 / 365) == pytest.approx(pooled)  # n = 3 < 30
    assert costs.proxy_lookup(df, 5.0, sig, T) == pytest.approx(pooled)  # outside the moneyness range


def test_delivery_exemption_daily_vs_friday():
    for d in ("2025-06-23", "2025-06-24", "2025-06-25", "2025-06-26", "2025-06-28", "2025-06-29"):  # not Friday
        e = pd.Timestamp(d + " 08:00", tz="UTC")
        assert costs.is_delivery_exempt(e)
        assert costs.delivery_fee_coin(2, 0.1, D, e) == 0.0
    for d in ("2025-06-27", "2025-06-13", "2025-09-26"):  # Friday weekly, monthly (last Fri), quarterly
        e = pd.Timestamp(d + " 08:00", tz="UTC")
        assert not costs.is_delivery_exempt(e)
        assert costs.delivery_fee_coin(2, 0.1, D, e) == pytest.approx(2 * 0.00015)
    assert not costs.is_delivery_exempt(pd.Timestamp("2025-06-27 08:00"))  # naive read as UTC
