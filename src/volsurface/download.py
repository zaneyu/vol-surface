"""Resumable Deribit downloader. Layout: ``{root}/{split}/{dataset}/.../{day}.parquet``.

Commands: ``python -m volsurface.download run|finalize``. Data root is ``$VOLSURFACE_DATA`` (default <repo>/data).
"""

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable, Iterator
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import pandas as pd

from volsurface import deribit, instruments, periods, store

PAGE = 1000
DAY_MS = 86_400_000
SPLITS = ("design", "gap", "holdout", "forward")
TRADE_COLS = ["amount", "contracts", "direction", "index_price", "instrument_name", "iv", "mark_price", "price",
              "tick_direction", "timestamp", "trade_id", "trade_seq", "block_trade_id", "combo_id"]
DATASETS = ("trades", "candles", "dvol", "delivery", "funding")  # not forward/books, which the recorder owns
QA_COLUMNS = ("instrument_name", "trade_seq")
NULLABLE_STR = ["block_trade_id", "combo_id"]


def log(msg: str) -> None:
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} {msg}", flush=True)


# ---------------------------------------------------------------- pagination

def _same_ms(fetch_ms: Callable[[int, str], dict], ms: int, count: int) -> list[dict]:
    """All trades of one millisecond, or raise if completeness cannot be shown.

    The ms is read sorted asc and desc. Complete only if neither response reports has_more and both hold the identical
    set (has_more guards against a desc order that keeps the same fixed tie-break and returns the same first page).
    Any other outcome means trades may be unreachable: raise.
    """
    ra, rd = fetch_ms(ms, "asc"), fetch_ms(ms, "desc")
    asc = ra["trades"]
    a, d = {t["trade_id"] for t in asc}, {t["trade_id"] for t in rd["trades"]}
    if ra.get("has_more") or rd.get("has_more") or a != d:
        raise RuntimeError(f"ms {ms} has more than {count} trades (asc/desc union {len(a | d)}); cannot prove complete")
    return asc


def paginate_trades(fetch: Callable[[int, int], dict], start_ms: int, end_ms: int, count: int = PAGE,
                    fetch_ms: Callable[[int, str], dict] | None = None) -> Iterator[dict]:
    """Yield every trade in [start_ms, end_ms] once.

    The cursor moves to the last trade's timestamp (not +1) so same-ms trades split across pages are not lost;
    duplicates are dropped by trade_id. A full page that sits in a single millisecond cannot advance the cursor, so
    that millisecond is read asc and desc via ``fetch_ms`` and accepted only if provably complete (see ``_same_ms``);
    without ``fetch_ms``, or if completeness cannot be shown, we raise rather than skip or loop.
    """
    seen: set[str] = set()
    cursor = start_ms
    while cursor <= end_ms:
        page = fetch(cursor, end_ms)
        trades = page["trades"]
        full = len(trades) >= count
        if full and trades[0]["timestamp"] == trades[-1]["timestamp"]:
            ms = trades[-1]["timestamp"]
            if fetch_ms is None:
                raise RuntimeError(f"{count} trades share ms {ms} and no same-ms fallback was given")
            for t in _same_ms(fetch_ms, ms, count):
                if t["trade_id"] not in seen:
                    seen.add(t["trade_id"])
                    yield t
            cursor = ms + 1
            continue
        new = 0
        for t in trades:
            if t["trade_id"] not in seen and start_ms <= t["timestamp"] <= end_ms:
                seen.add(t["trade_id"])
                new += 1
                yield t
        if not (full or page.get("has_more")):
            return
        if not trades:
            raise RuntimeError(f"empty page with has_more at cursor {cursor}")
        last = trades[-1]["timestamp"]
        if last <= cursor and new == 0:
            raise RuntimeError(f"no progress at cursor {cursor}")
        cursor = last


# Option trades on Deribit (BTC and ETH) print every few seconds to minutes around the clock. A completed past day
# whose first or last trade is more than this far from the day edge, or that has no trades at all after history
# begins, was truncated by the API and must be retried, never stored as done.
EDGE_TOLERANCE_MS = 60 * 60 * 1000
HISTORY_START = date(2024, 11, 21)


class IncompleteDay(RuntimeError):
    pass


def check_day_plausible(timestamps, day: date, start_ms: int, end_ms: int) -> None:
    if len(timestamps) == 0:
        if day >= HISTORY_START:
            raise IncompleteDay(f"{day}: zero option trades")
        return
    if min(timestamps) > start_ms + EDGE_TOLERANCE_MS or max(timestamps) < end_ms - EDGE_TOLERANCE_MS:
        raise IncompleteDay(f"{day}: trades span {min(timestamps)}..{max(timestamps)} of {start_ms}..{end_ms}")


def find_seq_gaps(trades: pd.DataFrame) -> pd.DataFrame:
    """Missing trade_seq ranges per instrument: instrument_name, seq_from, seq_to, missing."""
    rows = []
    for inst, g in trades.groupby("instrument_name"):
        seq = g["trade_seq"].drop_duplicates().sort_values().to_numpy()
        for a, b in zip(seq[:-1], seq[1:]):
            if b - a > 1:
                rows.append((inst, int(a) + 1, int(b) - 1, int(b - a - 1)))
    return pd.DataFrame(rows, columns=["instrument_name", "seq_from", "seq_to", "missing"])


# ---------------------------------------------------------------- fetchers (patched in tests)

def _fetch_trades(currency: str, kind: str, start_ms: int, end_ms: int) -> dict:
    return deribit.get(deribit.HISTORY, "get_last_trades_by_currency_and_time", currency=currency, kind=kind,
                       start_timestamp=start_ms, end_timestamp=end_ms, count=PAGE, sorting="asc")


def _fetch_ms_trades(currency: str, kind: str, ms: int, sorting: str) -> dict:
    return deribit.get(deribit.HISTORY, "get_last_trades_by_currency_and_time", currency=currency, kind=kind,
                       start_timestamp=ms, end_timestamp=ms, count=PAGE, sorting=sorting)


# ---------------------------------------------------------------- paths / io

def _day_bounds(day: date) -> tuple[int, int]:
    start = int(pd.Timestamp(day, tz="UTC").timestamp() * 1000)
    return start, start + DAY_MS - 1


def _path(root: Path, day: date, subdir: str) -> Path:
    return Path(root) / periods.split_of(pd.Timestamp(day, tz="UTC")) / subdir / f"{day}.parquet"


def _write(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return path


def _trades_frame(trades: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(trades, columns=TRADE_COLS) if trades else pd.DataFrame({c: [] for c in TRADE_COLS})
    for c in NULLABLE_STR:
        df[c] = df[c].astype("string")
    for c in ("trade_seq", "timestamp"):
        df[c] = df[c].astype("int64")
    parsed = {}
    for name in df["instrument_name"].unique():
        try:
            i = instruments.parse(name)
            parsed[name] = (i.expiry, i.strike, i.kind)
        except ValueError:
            parsed[name] = (pd.NaT, float("nan"), None)
    df["expiry"] = df["instrument_name"].map(lambda n: parsed[n][0]).astype("datetime64[ns, UTC]")
    df["strike"] = df["instrument_name"].map(lambda n: parsed[n][1]).astype("float64")
    df["opt_kind"] = df["instrument_name"].map(lambda n: parsed[n][2]).astype("string")
    return df.sort_values(["timestamp", "trade_seq"], kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------- datasets

def run(currency: str, kind: str, day: date, out_root: Path, force: bool = False) -> Path:
    """Download one day of ``kind`` trades for ``currency`` to ``{out_root}/{split}/trades/{currency}/{kind}/``."""
    path = _path(out_root, day, f"trades/{currency}/{kind}")
    if path.exists() and not force:
        return path
    s, e = _day_bounds(day)
    trades = list(paginate_trades(lambda a, b: _fetch_trades(currency, kind, a, b), s, e,
                                  fetch_ms=lambda ms, srt: _fetch_ms_trades(currency, kind, ms, srt)))
    check_day_plausible([t["timestamp"] for t in trades], day, s, e)
    return _write(_trades_frame(trades), path)


def _empty_ok(exc: deribit.DeribitError) -> bool:
    return "instrument not found" in json.dumps(exc.error)


def run_candles(instrument: str, day: date, out_root: Path) -> Path:
    path = _path(out_root, day, f"candles/{instrument}")
    if path.exists():
        return path
    s, e = _day_bounds(day)
    cols = ["timestamp", "open", "high", "low", "close", "volume", "cost"]
    try:
        r = deribit.get(deribit.MAIN, "get_tradingview_chart_data", instrument_name=instrument,
                        start_timestamp=s, end_timestamp=e, resolution=1)
        df = pd.DataFrame({"timestamp": r["ticks"], "open": r["open"], "high": r["high"], "low": r["low"],
                           "close": r["close"], "volume": r["volume"], "cost": r["cost"]})
    except deribit.DeribitError as exc:
        if not _empty_ok(exc):
            raise
        df = pd.DataFrame({c: [] for c in cols})
    df["timestamp"] = df["timestamp"].astype("int64")
    return _write(df[cols], path)


def run_dvol(currency: str, day: date, out_root: Path) -> Path:
    path = _path(out_root, day, f"dvol/{currency}")
    if path.exists():
        return path
    s, e = _day_bounds(day)
    r = deribit.get(deribit.MAIN, "get_volatility_index_data", currency=currency, start_timestamp=s,
                    end_timestamp=e, resolution=3600)
    df = pd.DataFrame(r["data"], columns=["timestamp", "open", "high", "low", "close"])
    df["timestamp"] = df["timestamp"].astype("int64")
    return _write(df[(df["timestamp"] >= s) & (df["timestamp"] <= e)], path)


def run_funding(currency: str, day: date, out_root: Path) -> Path:
    path = _path(out_root, day, f"funding/{currency}")
    if path.exists():
        return path
    s, e = _day_bounds(day)
    r = deribit.get(deribit.MAIN, "get_funding_rate_history", instrument_name=f"{currency}-PERPETUAL",
                    start_timestamp=s, end_timestamp=e)
    cols = ["timestamp", "index_price", "prev_index_price", "interest_8h", "interest_1h"]
    df = pd.DataFrame(r, columns=cols) if r else pd.DataFrame({c: [] for c in cols})
    df["timestamp"] = df["timestamp"].astype("int64")
    return _write(df, path)


@lru_cache(maxsize=4)
def _delivery_records(currency: str) -> pd.DataFrame:
    rows, offset = [], 0
    while True:
        r = deribit.get(deribit.MAIN, "get_delivery_prices", index_name=f"{currency.lower()}_usd", offset=offset,
                        count=100)  # the server caps pages at 100 whatever count says
        rows.extend(r["data"])
        offset += len(r["data"])
        if offset >= r["records_total"] or not r["data"]:
            return pd.DataFrame(rows, columns=["date", "delivery_price"])


def run_delivery(currency: str, day: date, out_root: Path) -> Path:
    path = _path(out_root, day, f"delivery/{currency}")
    if path.exists():
        return path
    rec = _delivery_records(currency)
    df = rec[rec["date"] == str(day)].reset_index(drop=True)
    return _write(df.assign(currency=currency), path)


@lru_cache(maxsize=4)
def _future_meta(currency: str) -> tuple[dict, ...]:
    """Dated futures (live from the main host, expired from the history host: the main host lists ~1)."""
    by_name: dict[str, dict] = {}
    for base, expired in ((deribit.HISTORY, True), (deribit.MAIN, False)):
        for i in deribit.get(base, "get_instruments", currency=currency, kind="future", expired=str(expired).lower()):
            if i["settlement_period"] != "perpetual":
                by_name[i["instrument_name"]] = {k: i[k] for k in (
                    "instrument_name", "creation_timestamp", "expiration_timestamp", "settlement_period")}
    return tuple(by_name.values())


def futures_alive(currency: str, day: date) -> list[str]:
    s, e = _day_bounds(day)
    return sorted(i["instrument_name"] for i in _future_meta(currency)
                  if i["creation_timestamp"] <= e and i["expiration_timestamp"] > s)


def run_day(currency: str, day: date, root: Path) -> dict:
    """Everything for one (currency, day). Per-task failures are logged and returned, not raised."""
    tasks: dict[str, Callable[[], Path]] = {"trades": lambda: run(currency, "option", day, root),
                                           "dvol": lambda: run_dvol(currency, day, root),
                                           "delivery": lambda: run_delivery(currency, day, root),
                                           "funding": lambda: run_funding(currency, day, root)}
    insts = [f"{currency}-PERPETUAL", f"{currency}_USDC"]
    try:
        insts += futures_alive(currency, day)
    except Exception as exc:  # noqa: BLE001
        tasks["futures_list"] = lambda exc=exc: (_ for _ in ()).throw(exc)
    for inst in insts:
        tasks[f"candles:{inst}"] = lambda inst=inst: run_candles(inst, day, root)
    result = {"currency": currency, "day": str(day), "candles": 0, "failed": []}
    for name, fn in tasks.items():
        try:
            p = fn()
            if name == "trades":
                result["trades"] = len(pd.read_parquet(p, columns=["trade_id"]))
            elif name.startswith("candles"):
                result["candles"] += 1
        except Exception as exc:  # noqa: BLE001
            result["failed"].append({"task": name, "error": repr(exc)})
            with (Path(root) / "failures.jsonl").open("a") as f:
                f.write(json.dumps({"day": str(day), "currency": currency, "task": name, "error": repr(exc)}) + "\n")
    return result


# ---------------------------------------------------------------- manifests / finalize

def write_manifest(root: Path, split: str, out_dir: Path | None = None) -> Path:
    root = Path(root)
    files = sorted(f for d in DATASETS for f in (root / split / d).rglob("*.parquet"))
    manifest = {}
    for f in files:
        h = hashlib.sha256()
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        manifest[f.relative_to(root).as_posix()] = h.hexdigest()
    out = Path(out_dir or root) / f"data_manifest_{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return out


def finalize(root: Path, manifest_dir: Path, gaps_csv: Path) -> int:
    """Seq-gap scan over all option trades, data_gaps.csv, four manifests, per-split counts. Returns #gap-flags."""
    root = Path(root)
    gap_rows, counts, missing_n = [], {s: 0 for s in SPLITS}, {s: 0 for s in SPLITS}
    for split in SPLITS:
        for f in sorted((root / split / "trades").glob("*/option/*.parquet")):
            # RF5: this direct read may touch ONLY these two columns (QA of seq continuity); never prices.
            df = pd.read_parquet(f, columns=list(QA_COLUMNS))
            counts[split] += len(df)
            g = find_seq_gaps(df)
            if len(g):
                missing_n[split] += int(g["missing"].sum())
                gap_rows.append(g.assign(split=split, currency=f.parts[-3], day=f.stem))
    cols = ["split", "currency", "day", "instrument_name", "seq_from", "seq_to", "missing"]
    gaps = pd.concat(gap_rows)[cols] if gap_rows else pd.DataFrame(columns=cols)
    gaps_csv = Path(gaps_csv)
    gaps_csv.parent.mkdir(parents=True, exist_ok=True)
    gaps.to_csv(gaps_csv, index=False)
    flagged = 0
    for split in SPLITS:
        write_manifest(root, split, manifest_dir)
        rate = missing_n[split] / max(counts[split] + missing_n[split], 1)
        flag = " INVESTIGATE (>0.1%)" if rate > 0.001 else ""
        flagged += bool(flag)
        log(f"split={split} trades={counts[split]} missing_seq={missing_n[split]} gap_rate={rate:.5%}{flag}")
    fail = root / "failures.jsonl"
    log(f"failures logged: {len(fail.read_text().splitlines()) if fail.exists() else 0}")
    return flagged


# ---------------------------------------------------------------- cli

def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="volsurface.download")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--start", default="2024-11-20")
    r.add_argument("--end", default=None, help="last day (default: yesterday UTC; today is incomplete)")
    r.add_argument("--currencies", default="BTC,ETH")
    r.add_argument("--root", default=None)
    f = sub.add_parser("finalize")
    f.add_argument("--root", default=None)
    f.add_argument("--manifest-dir", default=str(periods.REPO_ROOT / "manifests"))
    f.add_argument("--gaps-csv", default=str(periods.REPO_ROOT / "results" / "data_gaps.csv"))
    a = ap.parse_args(argv)
    root = Path(a.root) if a.root else store.data_root()
    if a.cmd == "finalize":
        finalize(root, Path(a.manifest_dir), Path(a.gaps_csv))
        return 0
    end = date.fromisoformat(a.end) if a.end else datetime.now(timezone.utc).date() - timedelta(days=1)
    day, nfail, t0 = date.fromisoformat(a.start), 0, time.time()
    log(f"download {a.start}..{end} {a.currencies} -> {root}")
    while day <= end:
        for cur in a.currencies.split(","):
            res = run_day(cur, day, root)
            nfail += len(res["failed"])
            log(f"{day} {cur} option_trades={res.get('trades')} candle_files={res['candles']} "
                f"failed={len(res['failed'])} elapsed={time.time() - t0:.0f}s")
        day += timedelta(days=1)
    log(f"DONE failures={nfail}")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(_main())
