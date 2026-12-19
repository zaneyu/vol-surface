"""Method-matched holdout MDE, size under skew, and design offset checks, from design outputs only (no holdout data).

Usage: ``python scripts/prereg_power.py [--currency BTC] [--design DIR]`` (design layout as run_design: BTC in DIR,
ETH in DIR/eth). Writes ``power_matched.csv`` and ``design_offsets.csv`` there.

**MDE.** power.csv's MDE is a HAC/normal MDE on the ~348 overlapping daily holdout values. It matches the stationary
bootstrap, but not the non-overlapping t fallback, which keeps every 30th calendar start (m_calendar =
len(range(0, n_holdout_days, 30)) windows) and then drops the missing ones. Its MDE is the t-test analogue

    mde = (t_{0.95, m-1} + t_{0.80, m-1}) * s / sqrt(m),  m = m_expected,

with s the marginal sd (ddof=1) of the finite design values of the endpoint's daily series. m_expected:

- VRP: missing days are scattered, so m_expected = max(2, floor(m_calendar x n_design_finite / n_design_days)).
- Straddle: missing days follow Deribit's listing calendar, so m_expected is the number of the m_calendar holdout
  starts (HOLDOUT_START + 30 i days, 08:00 UTC) that have a last-Friday-of-month 08:00 UTC expiry with 21 <= T <= 35
  days: calendar only, no holdout data. The finite-share value is reported as ``m_finite_share`` /
  ``mde_finite_share``.

For the bootstrap method the MDE is power.csv's. ``mde_matched`` is the one for the frozen ``primary_method``
(inference.csv), the MDE run_holdout's decision uses.

**Size under skew** (:func:`size_corrected_crit`, at m = m_expected): sets of m centred finite design values are
resampled iid; ``crit_size_corrected`` is the 95% quantile of t = mean / (sd / sqrt(m)); ``size_nominal`` the share of
t above t.ppf(0.95, m-1) (the false-premium rate of the nominal test); ``power_at_delta`` / ``power_at_design_mean``
the share of resamples shifted by delta / the design mean whose nominal lower bound is above 0.

**Design offsets** (``design_offsets.csv``): for each offset 0..29 the every-30th-then-drop-NaN subsample of the
design calendar series starting at that offset (``stats.nonoverlap_t_lower`` on ``x[offset:]``): m, window mean, window
sd, t lower bound; one summary row per endpoint with the offset-0 values, min / median / max lower bound, the count of
offsets with a lower bound > 0, and the lag-30 autocorrelation of the daily calendar series (all day pairs t, t + 30
with both values finite).

Inputs: vrp.csv, straddles_hedge.csv (the chosen rule at 1x, 1 tick; missing starts are NaN), hedge_rules.csv,
power.csv, inference.csv. The design calendar series is every day from the first to the last start, at 08:00.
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

from volsurface import periods, stats, straddle  # noqa: E402

WINDOW = 30
ALPHA, POWER = 0.05, 0.80
N_SIMS = 20000
INPUTS = ("vrp.csv", "straddles_hedge.csv", "hedge_rules.csv", "power.csv", "inference.csv")
METHODS = ("stationary_bootstrap_lower", "nonoverlap_t_lower")
LAG30_METHOD = "lag-30 autocorrelation of the daily calendar series over all pairs (t, t+30) with both finite"


def m_holdout(n_days: int, window: int = WINDOW) -> int:
    """Non-overlapping windows nonoverlap_t_lower keeps from an n_days calendar series."""
    return len(range(0, n_days, window))


def m_expected(m_calendar: int, n_finite: int, n_days: int) -> int:
    """floor(m_calendar x n_finite / n_days), at least 2 (0 days: 2)."""
    return max(2, int(np.floor(m_calendar * n_finite / n_days))) if n_days > 0 else 2


def last_friday(year: int, month: int) -> pd.Timestamp:
    """The last Friday of the month, 08:00 UTC."""
    d = pd.Timestamp(year=year, month=month, day=1, tz="UTC") + pd.offsets.MonthEnd(0)
    return (d - pd.Timedelta(days=(d.weekday() - 4) % 7)).normalize() + pd.Timedelta(hours=8)


def has_monthly_expiry(start: pd.Timestamp, lo: int = straddle.MIN_DAYS, hi: int = straddle.MAX_DAYS) -> bool:
    """A last-Friday-of-month expiry with lo <= T <= hi days from ``start``."""
    for k in range(3):
        m = (start.month - 1 + k) % 12 + 1
        y = start.year + (start.month - 1 + k) // 12
        T = (last_friday(y, m) - start) / pd.Timedelta(days=1)
        if lo <= T <= hi:
            return True
    return False


def holdout_window_starts(n_days: int | None = None) -> list[pd.Timestamp]:
    """The starts nonoverlap_t_lower keeps from the holdout calendar: HOLDOUT_START + 30 i days, 08:00 UTC."""
    n = rd.n_holdout() if n_days is None else n_days
    return [periods.HOLDOUT_START + pd.Timedelta(days=i, hours=rd.START_HOUR) for i in range(0, n, WINDOW)]


def straddle_m(starts) -> int:
    """How many of ``starts`` have a last-Friday-of-month expiry 21-35 days out."""
    return sum(has_monthly_expiry(pd.Timestamp(s)) for s in starts)


def mde_nonoverlap_t(s: float, m: int, alpha: float = ALPHA, power: float = POWER) -> float:
    """(t_{1-alpha, m-1} + t_{power, m-1}) * s / sqrt(m); NaN if m < 2 or s is not finite."""
    if m < 2 or not np.isfinite(s):
        return float("nan")
    return float((sps.t.ppf(1 - alpha, m - 1) + sps.t.ppf(power, m - 1)) * s / np.sqrt(m))


def _resample(design_values, m: int, n_sims: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(means, sds) of n_sims iid resamples of size m of the centred finite design values."""
    v = rd._finite(design_values)
    v = v - v.mean()
    x = np.random.default_rng(seed).choice(v, size=(n_sims, m), replace=True)
    return x.mean(axis=1), x.std(axis=1, ddof=1)


def size_corrected_crit(design_values, m: int, n_sims: int = N_SIMS, seed: int = 0, alpha: float = ALPHA) -> float:
    """Empirical (1 - alpha) quantile of t = mean / (sd / sqrt(m)) over iid size-m resamples of the centred finite
    design values; NaN if m < 2 or fewer than 2 finite design values."""
    if m < 2 or rd._finite(design_values).size < 2:
        return float("nan")
    mu, sd = _resample(design_values, m, n_sims, seed)
    with np.errstate(all="ignore"):
        t = mu / (sd / np.sqrt(m))
    t = t[np.isfinite(t)]
    return float(np.quantile(t, 1 - alpha)) if t.size else float("nan")


def size_and_power(design_values, m: int, shifts: dict, n_sims: int = N_SIMS, seed: int = 0,
                   alpha: float = ALPHA) -> dict:
    """Nominal-test false-premium rate (``size_nominal``) and, per name -> shift, the share of shifted resamples whose
    nominal lower bound mean - t_{1-alpha, m-1} sd / sqrt(m) is above 0 (``power_at_<name>``)."""
    keys = ["size_nominal", *(f"power_at_{k}" for k in shifts)]
    if m < 2 or rd._finite(design_values).size < 2:
        return dict.fromkeys(keys, float("nan"))
    mu, sd = _resample(design_values, m, n_sims, seed)
    half = sps.t.ppf(1 - alpha, m - 1) * sd / np.sqrt(m)
    out = {"size_nominal": float(np.mean(mu - half > 0))}
    for k, s in shifts.items():
        out[f"power_at_{k}"] = float(np.mean(mu + s - half > 0)) if np.isfinite(s) else float("nan")
    return out


def design_dir(currency: str, design=None) -> Path:
    base = Path(design) if design is not None else periods.REPO_ROOT / "results" / "design"
    return base if currency == "BTC" else base / currency.lower()


def _calendar(at, values) -> pd.Series:
    """values indexed by start, reindexed to every day from the first to the last start (NaN on missing days)."""
    s = pd.Series(np.asarray(values, dtype=float), index=pd.to_datetime(at, utc=True))
    s = s[~s.index.duplicated()].sort_index()
    if s.empty:
        return s
    return s.reindex(pd.date_range(s.index[0], s.index[-1], freq="D"))


def design_series(d: Path) -> dict[str, pd.Series]:
    """endpoint -> design calendar series: vrp.csv's vrp; the chosen rule's pnl_norm at 1x, 1 tick (missing: NaN)."""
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
    pn = h["pnl_norm"].where(h["status"] == "ok") if "pnl_norm" in h else pd.Series(np.nan, index=h.index)
    v = pd.read_csv(d / "vrp.csv")
    return {"vrp": _calendar(v["at"], v["vrp"]), "straddle": _calendar(h["at"], pn)}


def window_stats(x) -> dict:
    """m, mean, sd and t lower bound of the every-30th-then-drop-NaN subsample of the calendar series x (from 0)."""
    a = rd._finite(np.asarray(x, dtype=float)[::WINDOW])
    with np.errstate(all="ignore"):
        lower = float(stats.nonoverlap_t_lower(np.asarray(x, dtype=float), WINDOW))
    return {"m": int(a.size), "window_mean": float(a.mean()) if a.size else float("nan"),
            "window_sd": float(a.std(ddof=1)) if a.size > 1 else float("nan"), "t_lower": lower}


def lag_autocorr(x, lag: int) -> float:
    """Correlation of x_t with x_{t+lag} over pairs with both finite; NaN with fewer than 3 pairs."""
    a = np.asarray(x, dtype=float)
    p, q = a[:-lag], a[lag:]
    ok = np.isfinite(p) & np.isfinite(q)
    if ok.sum() < 3 or np.std(p[ok]) == 0 or np.std(q[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(p[ok], q[ok])[0, 1])


def offsets_table(series: dict[str, pd.Series]) -> pd.DataFrame:
    cols = ["endpoint", "row", "offset", "m", "window_mean", "window_sd", "t_lower", "lower_min", "lower_median",
            "lower_max", "n_offsets", "n_offsets_lower_gt_0", "lag30_autocorr", "lag30_method"]
    rows = []
    for e, x in series.items():
        per = [{"endpoint": e, "row": "offset", "offset": o, **window_stats(x.to_numpy()[o:])} for o in range(WINDOW)]
        rows += per
        lo = np.array([r["t_lower"] for r in per])
        fin = lo[np.isfinite(lo)]
        rows.append({"endpoint": e, "row": "summary", **{k: per[0][k] for k in ("offset", "m", "window_mean",
                                                                                 "window_sd", "t_lower")},
                     "lower_min": float(fin.min()) if fin.size else np.nan,
                     "lower_median": float(np.median(fin)) if fin.size else np.nan,
                     "lower_max": float(fin.max()) if fin.size else np.nan, "n_offsets": int(fin.size),
                     "n_offsets_lower_gt_0": int((fin > 0).sum()), "lag30_autocorr": lag_autocorr(x, WINDOW),
                     "lag30_method": LAG30_METHOD})
    return pd.DataFrame(rows, columns=cols)


def compute(d: Path, series: dict[str, pd.Series] | None = None) -> pd.DataFrame:
    series = design_series(d) if series is None else series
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
        m_fs = m_expected(m_cal, n_fin, n_des)
        if e == "straddle":
            m = max(2, straddle_m(holdout_window_starts(n_days)))
            m_rule = "holdout calendar: last-Friday expiry 21-35 d"
        else:
            m, m_rule = m_fs, "finite share"
        delta = float(power.at[e, "delta"])
        mde = {"stationary_bootstrap_lower": float(power.at[e, "mde"]), "nonoverlap_t_lower": mde_nonoverlap_t(s, m)}
        rows.append({"endpoint": e, "method": method, "n_holdout_days": n_days, "m_calendar": m_cal,
                     "n_design_days": n_des, "n_design": n_fin,
                     "design_finite_share": n_fin / n_des if n_des else float("nan"), "m_expected": m,
                     "m_expected_rule": m_rule, "m_finite_share": m_fs, "sd_design": s,
                     "mde_power_csv": float(power.at[e, "mde"]),
                     "mde_stationary_bootstrap_lower": mde["stationary_bootstrap_lower"],
                     "mde_nonoverlap_t_lower": mde["nonoverlap_t_lower"], "mde_matched": mde[method],
                     "mde_finite_share": mde_nonoverlap_t(s, m_fs), "delta": delta,
                     "crit_nominal": float(sps.t.ppf(1 - ALPHA, m - 1)),
                     "crit_size_corrected": size_corrected_crit(x, m),
                     **size_and_power(x, m, {"delta": delta, "design_mean": rd._mean(x)}),
                     "formula": "nonoverlap: (t.ppf(0.95, m-1) + t.ppf(0.80, m-1)) * s / sqrt(m), m = m_expected "
                                "(vrp: max(2, floor(m_calendar * n_design / n_design_days)); straddle: holdout window "
                                "starts with a last-Friday 21-35 d expiry), m_calendar = len(range(0, n_holdout_days, "
                                "30)), s = sd(ddof=1) of the finite design values; bootstrap: power.csv HAC/normal "
                                "mde; "
                                "crit/size/power: iid resamples of m centred design values, t at m = m_expected"})
    return pd.DataFrame(rows)


def main(currency: str = "BTC", design=None) -> Path:
    d = design_dir(currency, design)
    series = design_series(d)
    df = compute(d, series)
    df.to_csv(d / "power_matched.csv", index=False)
    offsets_table(series).to_csv(d / "design_offsets.csv", index=False)
    rd.log(currency, f"wrote {d / 'power_matched.csv'} and design_offsets.csv: " + "; ".join(
        f"{r.endpoint} {r.method} m={r.m_expected} mde_matched={r.mde_matched:.6g} (power.csv {r.mde_power_csv:.6g})"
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
