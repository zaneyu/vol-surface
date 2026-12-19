import time

import pandas as pd
import pytest

from volsurface import deribit, download


def _trade(i, ts, inst="BTC-27DEC24-100000-C", seq=None):
    return {"trade_id": f"t{i}", "timestamp": ts, "instrument_name": inst, "trade_seq": seq if seq is not None else i,
            "price": 0.01, "amount": 1.0, "direction": "buy", "iv": 50.0, "index_price": 1.0, "mark_price": 0.01,
            "contracts": 1.0, "tick_direction": 0}


class FakeFetch:
    """Serves trades >= start sorted by (timestamp, id), capped at 1000, like the history API."""

    def __init__(self, trades, count=1000):
        self.trades, self.count, self.calls = sorted(trades, key=lambda t: t["timestamp"]), count, 0

    def __call__(self, start, end):
        self.calls += 1
        sel = [t for t in self.trades if start <= t["timestamp"] <= end]
        return {"trades": sel[: self.count], "has_more": len(sel) > self.count}


def test_paginate_dedupes_boundary_trade():
    trades = [_trade(i, 1000 + i) for i in range(5)]
    f = FakeFetch(trades, count=3)
    out = list(download.paginate_trades(f, 1000, 2000, count=3))
    assert [t["trade_id"] for t in out] == [f"t{i}" for i in range(5)]


def test_paginate_handles_same_ms_full_page():
    same = [_trade(i, 5000, inst=f"BTC-27DEC24-{100000 + i % 20}-C") for i in range(1000)]
    more = [_trade(1000 + i, 5001 + i) for i in range(10)]
    f = FakeFetch(same + more)
    def by_inst(inst, s, e):
        return {"trades": [t for t in same if t["instrument_name"] == inst and s <= t["timestamp"] <= e], "has_more": False}

    out = list(download.paginate_trades(f, 5000, 6000, fetch_instrument=by_inst))
    assert len({t["trade_id"] for t in out}) == 1010 == len(out)
    assert f.calls < 10


def test_paginate_same_ms_without_fallback_raises():
    f = FakeFetch([_trade(i, 5000) for i in range(1000)] + [_trade(2000, 5001)])
    with pytest.raises(RuntimeError):
        list(download.paginate_trades(f, 5000, 6000))


def test_find_seq_gaps():
    df = pd.DataFrame({"instrument_name": ["A"] * 5 + ["B"] * 2, "trade_seq": [1, 2, 3, 5, 6, 1, 2]})
    g = download.find_seq_gaps(df)
    assert len(g) == 1
    row = g.iloc[0]
    assert (row["instrument_name"], row["seq_from"], row["seq_to"], row["missing"]) == ("A", 4, 4, 1)


def test_get_retries_then_raises(monkeypatch):
    calls = []
    sleeps = []

    class R:
        status_code = 429

        def json(self):
            return {}

    monkeypatch.setattr(deribit.requests, "get", lambda *a, **k: calls.append(1) or R())
    monkeypatch.setattr(deribit, "_throttle", lambda: None)
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    with pytest.raises(RuntimeError):
        deribit.get("https://x", "m")
    assert len(calls) == 8
    assert sleeps == [1, 2, 4, 8, 16, 32, 32]


def test_manifest_detects_change(tmp_path):
    p = tmp_path / "design" / "trades" / "BTC" / "option"
    p.mkdir(parents=True)
    f = p / "2025-01-01.parquet"
    f.write_bytes(b"abcdef")
    m1 = download.write_manifest(tmp_path, "design")
    h1 = m1.read_text()
    f.write_bytes(b"abcdeg")
    h2 = download.write_manifest(tmp_path, "design").read_text()
    assert h1 != h2 and "design/trades/BTC/option/2025-01-01.parquet" in h1


def test_run_writes_trade_parquet(tmp_path, monkeypatch):
    day = pd.Timestamp("2025-01-15", tz="UTC")
    t0 = int(day.timestamp() * 1000)
    trades = [_trade(i, t0 + i * 1000) for i in range(3)]
    monkeypatch.setattr(download, "_fetch_trades", lambda cur, kind, s, e: {"trades": [
        t for t in trades if s <= t["timestamp"] <= e], "has_more": False})
    out = download.run("BTC", "option", day.date(), tmp_path)
    df = pd.read_parquet(out)
    assert out == tmp_path / "design/trades/BTC/option/2025-01-15.parquet"
    assert len(df) == 3 and {"block_trade_id", "combo_id", "expiry", "strike", "opt_kind"} <= set(df.columns)
    assert df["opt_kind"].iloc[0] == "C" and df["strike"].iloc[0] == 100000
