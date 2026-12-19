"""Deribit option instrument names."""

import re
from dataclasses import dataclass
from typing import Literal

import pandas as pd

_MONTHS = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
                                       "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], start=1)}
_RE = re.compile(r"^([A-Z]+)-(\d{1,2})([A-Z]{3})(\d{2})-(\d+(?:\.\d+)?)-([CP])$")


@dataclass(frozen=True)
class Instrument:
    currency: str
    expiry: pd.Timestamp
    strike: float
    kind: Literal["C", "P"]


def parse(name: str) -> Instrument:
    """Parse e.g. ``BTC-27DEC24-100000-C``. Deribit options expire at 08:00 UTC."""
    m = _RE.match(name)
    if m is None or m.group(3) not in _MONTHS:
        raise ValueError(f"not a Deribit option instrument name: {name!r}")
    cur, day, mon, yy, strike, kind = m.groups()
    expiry = pd.Timestamp(year=2000 + int(yy), month=_MONTHS[mon], day=int(day), hour=8, tz="UTC")
    return Instrument(cur, expiry, float(strike), kind)  # type: ignore[arg-type]
