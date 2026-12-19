import pandas as pd
import pytest

from volsurface.instruments import Instrument, parse


def test_parse():
    i = parse("BTC-27DEC24-100000-C")
    assert (i.strike, i.kind, i.expiry) == (100000.0, "C", pd.Timestamp("2024-12-27 08:00", tz="UTC"))
    assert i.currency == "BTC"


def test_parse_decimal_strike():
    i = parse("ETH-5JAN25-3250-P")
    assert i.expiry.day == 5 and i.expiry == pd.Timestamp("2025-01-05 08:00", tz="UTC")
    assert i.currency == "ETH" and i.kind == "P"


def test_frozen():
    with pytest.raises(AttributeError):
        parse("BTC-27DEC24-100000-C").strike = 1.0  # type: ignore[misc]
    assert isinstance(parse("BTC-27DEC24-100000-C"), Instrument)


@pytest.mark.parametrize("bad", ["BTC-PERPETUAL", "BTC-27DEC24-100000-X", "BTC-27XXX24-100000-C", "junk"])
def test_parse_rejects(bad):
    with pytest.raises(ValueError):
        parse(bad)
