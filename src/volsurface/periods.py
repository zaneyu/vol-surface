"""Split dates and the holdout lock. Everything is UTC."""

from pathlib import Path
from typing import Literal

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
UNLOCK_FILE = "HOLDOUT_UNLOCK"

DESIGN_START = pd.Timestamp("2024-12-01", tz="UTC")
DESIGN_LAST_START = pd.Timestamp("2025-10-26", tz="UTC")
DESIGN_OUTCOME_END = pd.Timestamp("2025-11-30 23:59:59", tz="UTC")
HOLDOUT_START = pd.Timestamp("2025-12-01", tz="UTC")
HOLDOUT_LAST_START = pd.Timestamp("2026-11-13", tz="UTC")
MAX_OUTCOME_DAYS: int = 35


class HoldoutLocked(RuntimeError):
    """Raised when holdout data is requested before HOLDOUT_UNLOCK exists."""


def is_unlocked(root: Path | None = None) -> bool:
    """True only if HOLDOUT_UNLOCK exists at the repo root."""
    base = REPO_ROOT if root is None else Path(root)
    return (base / UNLOCK_FILE).exists()


def check_access(start: pd.Timestamp, outcome_end: pd.Timestamp) -> None:
    if is_unlocked():
        return
    if start >= HOLDOUT_START or outcome_end > DESIGN_OUTCOME_END:
        raise HoldoutLocked(
            f"window {start} -> {outcome_end} touches the holdout; HOLDOUT_UNLOCK is absent "
            "(run scripts/unlock_holdout.py after committing PREREGISTRATION.md)"
        )


def split_of(start: pd.Timestamp) -> Literal["design", "gap", "holdout", "forward"]:
    """Split of a window start, compared on its UTC date."""
    day = start.normalize()
    if day <= DESIGN_LAST_START:
        return "design"
    if day < HOLDOUT_START:
        return "gap"
    if day <= HOLDOUT_LAST_START:
        return "holdout"
    return "forward"
