import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from volsurface import ledger, snapshot, ssvi

_SPEC = importlib.util.spec_from_file_location(
    "audit_zero_forwards", Path(__file__).resolve().parents[1] / "scripts" / "audit_zero_forwards.py"
)
audit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(audit)

E1 = pd.Timestamp("2026-04-15 08:00", tz="UTC")
E2 = pd.Timestamp("2026-04-24 08:00", tz="UTC")


def test_bad_expiries_flags_zero_and_nan_prices_only():
    assert audit.bad_expiries(({E1: 0.0, E2: 72_000.0}, 71_000.0, {})) == [E1]
    assert audit.bad_expiries(({E1: float("nan")}, 71_000.0, {})) == [E1]
    assert audit.bad_expiries(({E2: 72_000.0}, 71_000.0, {})) == []
    assert audit.bad_expiries(None) == []


def test_affected_hours_adds_the_day_whose_proxy_curve_was_bad():
    t23, t00 = pd.Timestamp("2026-04-11 23:00", tz="UTC"), pd.Timestamp("2026-04-12 00:00", tz="UTC")
    got = audit.affected_hours({t23: [E1], t00: [E1], t00 + pd.Timedelta(hours=1): []})
    assert got[t23] == "future" and got[t00] == "future"
    assert got[t00 + pd.Timedelta(hours=8)] == "proxy"
    assert len(got) == 25  # 23:00, plus the 24 hours of 04-12
    assert audit.affected_hours({t23: [E1]}) == {t23: "future"}


def _snap():
    """Flat 50% vol surface at 2026-04-12 08:00 with one node at E2."""
    at = pd.Timestamp("2026-04-12 08:00", tz="UTC")
    T = ledger.year_frac(E2, at)
    return snapshot.Snapshot(at=at, fits={"ssvi": ssvi.SSVIParams({T: 0.25 * T}, 0.0, 1e-6, 0.5)}, atm_vol={E2: 0.5})


def test_leg_state_reads_vol_and_straddle_delta():
    got = audit.leg_state(_snap(), ({E2: 70_000.0}, 70_000.0, {}), E2, 70_000.0)
    assert np.isclose(got["sigma"], 0.5, atol=1e-6)
    d1 = 0.25 * np.sqrt(ledger.year_frac(E2, _snap().at))  # sigma * sqrt(T) / 2 at the money
    assert np.isclose(got["delta"], 2 * norm.cdf(d1) - 1, atol=1e-6)


def test_leg_state_is_nan_without_a_usable_forward_or_fit():
    with np.errstate(divide="ignore"):
        assert np.isnan(audit.leg_state(_snap(), ({E2: 0.0}, 70_000.0, {}), E2, 70_000.0)["sigma"])
    assert np.isnan(audit.leg_state(_snap(), None, E2, 70_000.0)["delta"])
