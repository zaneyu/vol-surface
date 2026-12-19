"""Forward recorder of Deribit option books + perp/dated-future tickers, every 5 minutes.

Standalone on purpose (stdlib + requests): only this file is copied to remote-box.
Output: {OUT}/{currency}/{YYYY-MM-DD}.jsonl.gz, one JSON line per snapshot.
"""

import gzip
import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

BASE = "https://www.deribit.com/api/v2/public"
CURRENCIES = ("BTC", "ETH")
PERIOD_S = 300
ERROR_SLEEP_S = 30
FUTURES_REFRESH_S = 3600
OUT = Path.home() / "vol-surface-data" / "forward" / "books"

log = logging.getLogger("record_books")


def snapshot_line(book_rows, perp, futures, ts) -> str:
    """One snapshot as a single JSON line (no trailing newline); values are kept verbatim."""
    return json.dumps({"ts": ts, "options": book_rows, "perp": perp, "futures": futures}, separators=(",", ":"))


def append_line(path: Path, line: str) -> None:
    """Append one line as its own gzip member (concatenated members are a valid gzip stream)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "ab") as f:
        f.write(line.encode() + b"\n")


def api(session, method, retries=3, **params):
    last = None
    for attempt in range(retries):
        try:
            r = session.get(f"{BASE}/{method}", params=params, timeout=20)
            r.raise_for_status()
            return r.json()["result"]
        except (requests.RequestException, KeyError, ValueError) as e:
            last = e
            time.sleep(2**attempt)
    raise RuntimeError(f"{method} {params} failed: {last}")


def dated_futures(session, currency) -> list[str]:
    ins = api(session, "get_instruments", currency=currency, kind="future")
    return sorted(i["instrument_name"] for i in ins if i["settlement_period"] != "perpetual")


def snapshot(session, currency, futures_names, ts) -> str:
    book = api(session, "get_book_summary_by_currency", currency=currency, kind="option")
    perp = api(session, "ticker", instrument_name=f"{currency}-PERPETUAL")
    futs = []
    for name in futures_names:
        try:
            futs.append(api(session, "ticker", instrument_name=name))
        except RuntimeError as e:  # a future that just expired must not sink the snapshot
            log.warning("skip future %s: %s", name, e)
    return snapshot_line(book, perp, futs, ts)


def main() -> None:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(message)s")
    session = requests.Session()
    futures: dict[str, list[str]] = {}
    refreshed = 0.0
    while True:
        now = time.time()
        time.sleep(PERIOD_S - now % PERIOD_S)
        try:
            ts = int(time.time() // PERIOD_S * PERIOD_S * 1000)
            if time.time() - refreshed > FUTURES_REFRESH_S or not futures:
                futures = {c: dated_futures(session, c) for c in CURRENCIES}
                refreshed = time.time()
            day = datetime.fromtimestamp(ts / 1000, UTC).strftime("%Y-%m-%d")
            for c in CURRENCIES:
                append_line(OUT / c / f"{day}.jsonl.gz", snapshot(session, c, futures[c], ts))
            log.info("snapshot ts=%d ok", ts)
        except Exception:
            log.exception("snapshot failed; sleeping %ds", ERROR_SLEEP_S)
            time.sleep(ERROR_SLEEP_S)


if __name__ == "__main__":
    main()
