"""Method-matched holdout MDE, from design outputs only (no holdout data): writes ``power_matched.csv``.

Usage: ``python scripts/prereg_power.py [--currency BTC] [--design DIR]`` (design layout as run_design: BTC in DIR,
ETH in DIR/eth).

power.csv's MDE is a HAC/normal MDE on the ~348 overlapping daily holdout values. It matches the stationary bootstrap,
but not the non-overlapping t fallback, which keeps every 30th calendar start (m_calendar =
len(range(0, n_holdout_days, 30)) windows) and then drops the missing ones. The expected number of windows is
m_expected = max(2, floor(m_calendar x n_design_finite / n_design_days)), with the endpoint's design finite share
(e.g. the straddle has no 21-35 day expiry on many days). For that method the MDE is the t-test analogue,

    mde = (t_{0.95, m-1} + t_{0.80, m-1}) * s / sqrt(m),  m = m_expected,

with s the marginal sd (ddof=1) of the finite design values of the endpoint's daily series. n_design_days counts the
series' design starts: rows of vrp.csv, rows (ok or missing) of the chosen rule at 1x in straddles_hedge.csv. For the bootstrap method
it is power.csv's MDE. Both are written per endpoint; ``mde_matched`` is the one for the frozen ``primary_method``
(inference.csv), the MDE run_holdout's decision uses.

Inputs: vrp.csv, straddles_hedge.csv (the chosen rule at 1x, 1 tick), hedge_rules.csv, power.csv, inference.csv.
``n_holdout_days`` comes from ``volsurface.periods``.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_design as rd  # noqa: E402  (puts src/ on sys.path)

from volsurface import periods, straddle  # noqa: E402

WINDOW = 30
ALPHA, POWER = 0.05, 0.80
INPUTS = ("vrp.csv", "straddles_hedge.csv", "hedge_rules.csv", "power.csv", "inference.csv")
METHODS = ("stationary_bootstrap_lower", "nonoverlap_t_lower")


def m_holdout(n_days: int, window: int = WINDOW) -> int:
    """Non-overlapping windows nonoverlap_t_lower keeps from an n_days calendar series."""
    return len(range(0, n_days, window))


def m_expected(m_calendar: int, n_finite: int, n_days: int) -> int:
    """floor(m_calendar x n_finite / n_days), at least 2 (0 days: 2)."""
    return max(2, int(np.floor(m_calendar * n_finite / n_days))) if n_days > 0 else 2


def mde_nonoverlap_t(s: float, m: int, alpha: float = ALPHA, power: float = POWER) -> float:
    """(t_{1-alpha, m-1} + t_{power, m-1}) * s / sqrt(m); NaN if m < 2 or s is not finite."""
    if m < 2 or not np.isfinite(s):
        return float("nan")
    return float((sps.t.ppf(1 - alpha, m - 1) + sps.t.ppf(power, m - 1)) * s / np.sqrt(m))


def design_dir(currency: str, design=None) -> Path:
    base = Path(design) if design is not None else periods.REPO_ROOT / "results" / "design"
    return base if currency == "BTC" else base / currency.lower()


def compute(d: Path) -> pd.DataFrame:
    missing = [f for f in INPUTS if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(f"design outputs missing in {d}: {missing}")
    rules = pd.read_csv(d / "hedge_rules.csv")
    c = rules[rules["chosen"].astype(bool)]
    if len(c) != 1:
        raise RuntimeError(f"hedge_rules.csv has {len(c)} chosen rows (need exactly 1)")
    r = c.iloc[0]
    rule = straddle.HedgeRule(r["rule_kind"], int(r["rule_value"]) if r["rule_kind"] == "interval"
                              else float(r["rule_value"]))
    h = rd._chosen_rows(pd.read_csv(d / "straddles_hedge.csv"), rule)
    h = h[np.isclose(h["mult"].astype(float), 1.0) & np.isclose(h["ticks"].astype(float), 1)]
    h = h.drop_duplicates("at")  # one row per design start, ok or missing
    pn = h["pnl_norm"].where(h["status"] == "ok") if "pnl_norm" in h else pd.Series(np.nan, index=h.index)
    series = {"vrp": pd.read_csv(d / "vrp.csv").drop_duplicates("at")["vrp"], "straddle": pn}
    power = pd.read_csv(d / "power.csv").set_index("endpoint")
    inf = pd.read_csv(d / "inference.csv").set_index("endpoint")
    n_days = rd.n_holdout()
    m_cal = m_holdout(n_days)
    rows = []
    for e, x in series.items():
        method = str(inf.at[e, "primary_method"])
        if method not in METHODS:
            raise RuntimeError(f"unknown inference method {method!r} for {e}")
        s = rd._sd(x)
        n_fin, n_des = int(rd._finite(x).size), len(x)
        m = m_expected(m_cal, n_fin, n_des)
        mde = {"stationary_bootstrap_lower": float(power.at[e, "mde"]), "nonoverlap_t_lower": mde_nonoverlap_t(s, m)}
        rows.append({"endpoint": e, "method": method, "n_holdout_days": n_days, "m_calendar": m_cal,
                     "n_design_days": n_des, "n_design": n_fin,
                     "design_finite_share": n_fin / n_des if n_des else float("nan"), "m_expected": m,
                     "sd_design": s, "mde_power_csv": float(power.at[e, "mde"]),
                     "mde_stationary_bootstrap_lower": mde["stationary_bootstrap_lower"],
                     "mde_nonoverlap_t_lower": mde["nonoverlap_t_lower"], "mde_matched": mde[method],
                     "delta": float(power.at[e, "delta"]),
                     "formula": "nonoverlap: (t.ppf(0.95, m-1) + t.ppf(0.80, m-1)) * s / sqrt(m), m = m_expected = "
                                "max(2, floor(m_calendar * n_design / n_design_days)), m_calendar = "
                                "len(range(0, n_holdout_days, 30)), s = sd(ddof=1) of the finite design values; "
                                "bootstrap: power.csv HAC/normal mde"})
    return pd.DataFrame(rows)


def main(currency: str = "BTC", design=None) -> Path:
    d = design_dir(currency, design)
    df = compute(d)
    df.to_csv(d / "power_matched.csv", index=False)
    rd.log(currency, f"wrote {d / 'power_matched.csv'}: " + "; ".join(
        f"{r.endpoint} {r.method} mde_matched={r.mde_matched:.6g} (power.csv {r.mde_power_csv:.6g})"
        for r in df.itertuples()))
    return d / "power_matched.csv"


def _cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--currency", default="BTC", choices=("BTC", "ETH"))
    ap.add_argument("--design", type=Path, default=None, help="design base directory (default results/design)")
    a = ap.parse_args(argv)
    main(a.currency, a.design)
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
