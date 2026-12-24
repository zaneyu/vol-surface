"""Post-hoc check: how many straddle entries did the flat theta past the last fitted expiry underprice?

``SSVIParams.theta_at`` holds theta flat past the hour's last fitted expiry, so implied vol falls as 1/sqrt(T) there and
a straddle sold on such an expiry is sold too cheaply. The check reads the committed CSVs only: it backs each entry's
vol out of ``premium_usd`` (so after the 1x spread estimate), compares it with DVOL at the same hour and flags entries
below ``CUTOFF`` x DVOL. It prints the straddle means with and without the flagged starts. Dropping them measures the
size of the flaw. It is not a corrected result, and nothing is written.
"""

import json
import math
from pathlib import Path

import pandas as pd
from scipy.optimize import brentq
from scipy.stats import t as student_t

from volsurface import black76, stats

RESULTS = Path(__file__).resolve().parents[1] / "results"
CUTOFF = 0.75
WINDOW = 30


def entry_vol(F, K, T, premium_usd) -> float:
    """The vol at which one call plus one put cost ``premium_usd``."""
    return brentq(lambda s: F * sum(black76.price_coin(F, K, T, s, k) for k in "CP") - premium_usd, 1e-3, 10.0)


def load(folder: Path, kind: str, value: float) -> pd.DataFrame:
    """One row per calendar start for one hedge rule at 1x spread and 1 tick, with ``ratio`` = entry vol / DVOL (NaN
    where there is no straddle) and ``flagged``."""
    s = pd.read_csv(folder / "straddles_hedge.csv")
    s = s[(s["rule_kind"] == kind) & (s["rule_value"] == value) & (s["mult"] == 1) & (s["ticks"] == 1)].set_index("at")
    v = pd.read_csv(folder / "vrp.csv").set_index("at").reindex(s.index)
    s["vrp"], s["vrp_reason"] = v["vrp"], v["reason"]
    ok = s[s["status"] == "ok"]
    vol = [entry_vol(r.F, r.strike, r.T_days / 365, r.premium_usd) for r in ok.itertuples()]
    s["ratio"] = pd.Series(vol, index=ok.index) / (v["dvol"] / 100)
    s["flagged"] = s["ratio"] < CUTOFF
    return s


def summary(s: pd.DataFrame) -> dict:
    """Count, mean, number of non-overlapping windows, their mean and the one-sided 95% t lower bound."""
    x = s["pnl_norm"]
    w = x.iloc[::WINDOW].dropna()
    return {"n": int(x.notna().sum()), "mean": float(x.mean()), "m": len(w), "window_mean": float(w.mean()),
            "lower": stats.nonoverlap_t_lower(x, WINDOW)}


def without_flagged(s: pd.DataFrame) -> pd.DataFrame:
    """The same calendar with the flagged starts missing, so the 30-day grid does not shift."""
    return s.assign(pnl_norm=s["pnl_norm"].mask(s["flagged"]))


def mde_at(mde: float, m_old: int, m_new: int) -> float:
    """The matched MDE, (t.95 + t.80) sd / sqrt(m), moved from ``m_old`` to ``m_new`` windows."""
    def f(m):
        return (student_t.ppf(0.95, m - 1) + student_t.ppf(0.80, m - 1)) / math.sqrt(m)
    return mde * f(m_new) / f(m_old)


def main() -> int:
    for cur in ("BTC", "ETH"):
        endpoint = json.loads((RESULTS / "holdout" / cur / "summary.json").read_text())
        rule = endpoint["frozen"]["hedge_rule"]
        design = RESULTS / "design" / ("" if cur == "BTC" else "eth")
        for split, folder in (("holdout", RESULTS / "holdout" / cur), ("design", design)):
            s = load(folder, rule["kind"], rule["value"])
            bad, rest = s[s["flagged"]], s.loc[~s["flagged"], "ratio"]
            print(f"\n{cur} {split}: {len(bad)} of {s['ratio'].count()} entries below {CUTOFF:.0%} of DVOL "
                  f"(lowest other entry {rest.min():.1%}); {int(s['flagged'].iloc[::WINDOW].sum())} are endpoint windows")
            for label, part in (("all", s), ("without", without_flagged(s))):
                r = summary(part)
                print(f"  {label:8} n={r['n']:3} mean {r['mean']:+.3f} | m={r['m']:2} window mean {r['window_mean']:+.3f} "
                      f"lower {r['lower']:+.3f}")
            if split == "holdout":
                pub = endpoint["secondary"]
                mde = mde_at(pub["mde"], pub["m"], r["m"])
                print(f"  matched MDE {pub['mde']:.3f} -> {mde:.3f}; label without them: "
                      f"{stats.decide(r['lower'], mde, pub['delta'])}")
            if len(bad):
                print(bad[["T_days", "ratio", "pnl_norm", "vrp_reason"]].round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
