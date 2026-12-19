"""The only reader of downloaded data. Every loader enforces the holdout lock first."""

import os
import re
from pathlib import Path

import pandas as pd

from volsurface import periods

DAY_MS = 86_400_000


def data_root() -> Path:
    return Path(os.environ.get("VOLSURFACE_DATA") or periods.REPO_ROOT / "data")


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _read(subdir: str, start, end, outcome_end=None, root: Path | None = None) -> pd.DataFrame:
    start, end = _utc(start), _utc(end)
    periods.check_access(start, _utc(outcome_end) if outcome_end is not None else end)
    root = root or data_root()
    frames = []
    for day in pd.date_range(start.normalize(), end.normalize(), freq="D"):
        f = root / periods.split_of(day) / subdir / f"{day.date()}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            if len(df):
                frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    if "timestamp" in out.columns:
        s, e = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
        out = out[(out["timestamp"] >= s) & (out["timestamp"] <= e)].reset_index(drop=True)
        out["ts"] = pd.to_datetime(out["timestamp"], unit="ms", utc=True)
    return out


def load_trades(currency: str, start, end, outcome_end=None, kind: str = "option") -> pd.DataFrame:
    return _read(f"trades/{currency}/{kind}", start, end, outcome_end)


def load_candles(instrument: str, start, end, outcome_end=None) -> pd.DataFrame:
    return _read(f"candles/{instrument}", start, end, outcome_end)


def load_dvol(currency: str, start, end, outcome_end=None) -> pd.DataFrame:
    return _read(f"dvol/{currency}", start, end, outcome_end)


def load_funding(currency: str, start, end, outcome_end=None) -> pd.DataFrame:
    return _read(f"funding/{currency}", start, end, outcome_end)


def load_delivery(currency: str, start, end, outcome_end=None) -> pd.DataFrame:
    """Delivery prices whose delivery date lies in [start, end] (files are keyed by delivery date)."""
    df = _read(f"delivery/{currency}", start, end, outcome_end)
    if df.empty:
        return df
    d = pd.to_datetime(df["date"], utc=True)
    return df[(d >= _utc(start).normalize()) & (d <= _utc(end).normalize())].reset_index(drop=True)


def candle_instruments(currency: str, day) -> list[str]:
    """Dated-future instruments (no perpetual, no ``_USDC``) that have a candle file for ``day``; lock-checked."""
    d = _utc(day).normalize()
    periods.check_access(d, d + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))
    base = data_root() / periods.split_of(d) / "candles"
    if not base.is_dir():
        return []
    pat = re.compile(rf"^{re.escape(currency)}-\d{{1,2}}[A-Z]{{3}}\d{{2}}$")
    return sorted(p.name for p in base.iterdir() if pat.match(p.name) and (p / f"{d.date()}.parquet").exists())
