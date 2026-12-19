import pandas as pd
import pytest

from volsurface import store
from volsurface.periods import HoldoutLocked


@pytest.fixture(autouse=True)
def data_root(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("data")
    monkeypatch.setenv("VOLSURFACE_DATA", str(root))
    return root


def _write_trades(root, split, day, ts):
    d = root / split / "trades" / "BTC" / "option"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"timestamp": [int(pd.Timestamp(ts, tz="UTC").timestamp() * 1000)], "price": [1.0]}).to_parquet(
        d / f"{day}.parquet")


def test_store_refuses_holdout_path_when_locked(locked):
    with pytest.raises(HoldoutLocked):
        store.load_trades("BTC", pd.Timestamp("2025-12-02", tz="UTC"), pd.Timestamp("2025-12-03", tz="UTC"))


def test_store_allows_design_outcome_read_to_nov30(locked, data_root):
    _write_trades(data_root, "gap", "2025-11-30", "2025-11-30 12:00")
    df = store.load_trades("BTC", pd.Timestamp("2025-11-01", tz="UTC"), pd.Timestamp("2025-11-01", tz="UTC"),
                           outcome_end=pd.Timestamp("2025-11-30 23:59:59", tz="UTC"))
    assert df.empty  # nothing on Nov 1, but no lock error
    df = store.load_trades("BTC", pd.Timestamp("2025-11-30", tz="UTC"), pd.Timestamp("2025-11-30 23:59:59", tz="UTC"))
    assert len(df) == 1


def test_load_delivery_refuses_holdout_dates_when_locked(locked):
    with pytest.raises(HoldoutLocked):
        store.load_delivery("BTC", pd.Timestamp("2025-12-05", tz="UTC"), pd.Timestamp("2025-12-06", tz="UTC"))


@pytest.mark.parametrize("fn", ["load_dvol", "load_funding"])
def test_other_loaders_locked(locked, fn):
    with pytest.raises(HoldoutLocked):
        getattr(store, fn)("BTC", pd.Timestamp("2026-01-05", tz="UTC"), pd.Timestamp("2026-01-06", tz="UTC"))


def test_load_candles_locked(locked):
    with pytest.raises(HoldoutLocked):
        store.load_candles("BTC-PERPETUAL", pd.Timestamp("2026-01-05", tz="UTC"), pd.Timestamp("2026-01-06", tz="UTC"))


def test_unlocked_reads_holdout(unlocked, data_root):
    _write_trades(data_root, "holdout", "2025-12-02", "2025-12-02 09:00")
    df = store.load_trades("BTC", pd.Timestamp("2025-12-02", tz="UTC"), pd.Timestamp("2025-12-03", tz="UTC"))
    assert len(df) == 1


def test_candle_instruments_lists_dated_futures_only(data_root):
    for name in ["BTC-27DEC24", "BTC-PERPETUAL", "BTC_USDC-27DEC24", "BTC_USDC-PERPETUAL", "ETH-27DEC24", "BTC-28MAR25"]:
        d = data_root / "design" / "candles" / name
        d.mkdir(parents=True)
        if name != "BTC-28MAR25":
            (d / "2024-12-10.parquet").write_bytes(b"")
    assert store.candle_instruments("BTC", "2024-12-10") == ["BTC-27DEC24"]
    assert store.candle_instruments("BTC", "2024-12-11") == []


def test_candle_instruments_locked(locked):
    with pytest.raises(HoldoutLocked):
        store.candle_instruments("BTC", "2026-01-05")
