import gzip
import importlib.util
import json
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "record_books", Path(__file__).resolve().parents[1] / "scripts" / "record_books.py"
)
record_books = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(record_books)


def test_snapshot_line_round_trips_exact_prices():
    rows = [{"instrument_name": "BTC-1JAN27-100000-C", "bid_price": 0.0235, "ask_price": 0.0245, "mark_iv": 47.31}]
    perp = {"instrument_name": "BTC-PERPETUAL", "best_bid_price": 100000.5, "best_ask_price": 100001.0}
    futs = [{"instrument_name": "BTC-25DEC26", "best_bid_price": 100100.0, "best_ask_price": 100110.5}]
    line = record_books.snapshot_line(rows, perp, futs, 1766016000000)
    assert "\n" not in line
    out = json.loads(line)
    assert out == {"ts": 1766016000000, "options": rows, "perp": perp, "futures": futs}
    assert out["options"][0]["bid_price"] == 0.0235
    assert out["options"][0]["ask_price"] == 0.0245


def test_append_line_is_append_safe_gzip(tmp_path):
    p = tmp_path / "BTC" / "2026-12-19.jsonl.gz"
    record_books.append_line(p, '{"a": 1}')
    record_books.append_line(p, '{"a": 2}')
    with gzip.open(p, "rt") as f:
        assert [json.loads(x)["a"] for x in f] == [1, 2]
