import pandas as pd
import pytest

from volsurface.periods import HoldoutLocked, check_access, is_unlocked, split_of


def test_design_edge_runs_for_35_day_outcome(locked):
    s = pd.Timestamp("2025-10-26 08:00", tz="UTC")
    check_access(s, s + pd.Timedelta(days=35))  # ends 2025-11-30 08:00 -> allowed


def test_holdout_start_raises_when_locked(locked):
    s = pd.Timestamp("2025-12-01 08:00", tz="UTC")
    with pytest.raises(HoldoutLocked):
        check_access(s, s + pd.Timedelta(days=30))


def test_outcome_after_design_end_raises_when_locked(locked):
    s = pd.Timestamp("2025-10-26 08:00", tz="UTC")
    with pytest.raises(HoldoutLocked):
        check_access(s, pd.Timestamp("2025-12-01", tz="UTC"))


def test_unlock_allows(unlocked):
    check_access(pd.Timestamp("2026-06-01", tz="UTC"), pd.Timestamp("2026-07-06", tz="UTC"))


def test_is_unlocked_reflects_file(locked):
    assert not is_unlocked()
    (locked / "HOLDOUT_UNLOCK").write_text("x")
    assert is_unlocked()
    assert not is_unlocked(locked / "nowhere")


@pytest.mark.parametrize(
    "d,exp",
    [
        ("2025-10-26", "design"),
        ("2025-10-27", "gap"),
        ("2025-11-30", "gap"),
        ("2025-12-01", "holdout"),
        ("2026-11-13", "holdout"),
        ("2026-11-14", "forward"),
    ],
)
def test_split_of(d, exp):
    assert split_of(pd.Timestamp(d + " 08:00", tz="UTC")) == exp
    assert split_of(pd.Timestamp(d, tz="UTC")) == exp
