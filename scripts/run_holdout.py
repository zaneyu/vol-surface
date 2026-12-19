"""Holdout run: the pre-registered endpoints on the retrospective holdout, the descriptive grid and the forward look.

Usage: ``python scripts/run_holdout.py --currency BTC [--stage X ...] [--force] [--smoke] [--design DIR] [--out DIR]
[--processes N] [--clear-cache] [--data-end YYYY-MM-DD]``.

Refuses (``HoldoutLocked``) unless ``HOLDOUT_UNLOCK`` exists. Every choice is read from the committed design outputs
(``--design``, default ``results/design``; ETH under ``eth/`` as in run_design) and nothing is re-selected:

- the SnapshotCfg (``selection_summary.csv``, the ``chosen`` row);
- the hedge rule (``hedge_rules.csv``, the ``chosen`` row);
- the inference method per endpoint (``inference.csv``, ``primary_method``);
- delta per endpoint (``power.csv``) and the holdout MDE matched to each inference method (``power_matched.csv``,
  from scripts/prereg_power.py on design outputs only: the t-test MDE on the m non-overlapping windows for
  nonoverlap_t_lower, power.csv's HAC/normal MDE for the bootstrap); the decision uses the frozen method's MDE and
  power.csv's MDE is reported alongside;
- the DVOL tercile cuts (``dvol_terciles.csv``);
- the design DVOL gate (``dvol_gate.csv``, must have passed).
A missing file, a missing chosen row, an unknown or mismatched method, or a non-finite delta or frozen-method MDE stops
the run. The files' sha256 and the data end are written to ``frozen.json``; a later run against changed design outputs
or another data end refuses until ``--clear-cache``.

Stages (outputs under ``{out}/{CUR}/``, skipped when they exist unless ``--force``; a stage that runs deletes the
outputs of the stages downstream of it):

- ``snapshots``   Hourly SSVI snapshots (frozen cfg) from the first holdout start to the data end (holdout outcomes and
                  the forward period), cached under ``{out}/cache/{CUR}/`` (run_design's workers and cache layout).
- ``var30``       Holdout 08:00 var30, DVOL, gap, RV over [start, start + 30 d], VRP (``vrp.csv``).
- ``hedge``       Holdout straddles under every hedge rule at 1x spread, 1 tick (descriptive grid; the endpoint uses the
                  frozen rule's rows only).
- ``costs``       The frozen rule at 0x, 2x and at 5 ticks.
- ``endpoints``   Primary (mean VRP) and secondary (straddle mean pnl_norm, frozen rule, 1x) on the calendar-aligned
                  holdout series (NaN on missing days): the lower bound by the frozen method, the other method's bound
                  (secondary), MDE, delta and ``stats.decide``; a non-finite input records ``undetermined`` with the
                  reason instead of raising.
- ``descriptive`` Entry-gap report, hedge/cost grid with raw lower bounds, DVOL-tercile split on the frozen cuts,
                  attribution sums, DVOL-gap summary.
- ``har``         HAR-RV versus var30 under QLIKE (run_design.stage_har on the holdout starts).
- ``forward``     Starts after HOLDOUT_LAST_START up to the data end: var30 for every start, RV/VRP only where the
                  30-day window ends by the data end, straddles only where they settled by it; plus the recorded quotes
                  (``{VOLSURFACE_DATA}/forward/books/{CUR}/*.jsonl.gz``) against the spread proxy by bucket.
                  Descriptive only: no significance.
- ``summary``     ``summary.json``: everything RESULTS.md needs, NaN written as null.

The data end is the end of the last day with a ``{CUR}_USDC`` candle file in the holdout or forward partition
(``--data-end`` overrides). ``--smoke``: three holdout starts, two forward starts, snapshots at those hours only, no
pool. The cache manifest stores run_design's ``code_sha256`` (the hourly pickles are built by run_design's workers) and
the hourly cfg; a mismatch stops the run unless ``--clear-cache``, which also deletes every output here.
"""

import argparse
import dataclasses
import gzip
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import prereg_power as pp  # noqa: E402
import run_design as rd  # noqa: E402  (puts src/ on sys.path)

from volsurface import attribution, costs, instruments, mfiv, periods, stats, store, straddle  # noqa: E402
from volsurface.periods import HoldoutLocked  # noqa: E402
from volsurface.snapshot import SnapshotCfg  # noqa: E402

HOUR, DAY = rd.HOUR, rd.DAY
START_HOUR = rd.START_HOUR
YEAR_S = 365 * 86400
METHODS = ("stationary_bootstrap_lower", "nonoverlap_t_lower")
ENDPOINTS = ("vrp", "straddle")
FROZEN_FILES = ("selection_summary.csv", "hedge_rules.csv", "power.csv", "power_matched.csv", "inference.csv",
                "dvol_terciles.csv", "dvol_gate.csv", "vrp.csv", "straddles_hedge.csv")
COST_VARIANTS = ((0.0, 1), (2.0, 1), (1.0, 5))
PROXY_LOOKBACK_DAYS = 7
QUALIFIERS = ("BTC", "about two years", "about 22 independent 30-day windows", "retrospective holdout",
              "1x estimated spread", "model-price backtest")
RAW_LABEL = "descriptive; raw one-sided 95% lower bounds, no multiplicity adjustment, no significance claim"
OVERLAP_NOTE = "daily straddle positions overlap about 21- to 35-fold; the n daily values are not independent"

STAGES = ("snapshots", "var30", "hedge", "costs", "endpoints", "descriptive", "har", "forward", "summary")
OUTPUTS = {
    "snapshots": ("snapshots_hourly.csv",),
    "var30": ("vrp.csv",),
    "hedge": ("straddles_hedge.csv",),
    "costs": ("straddles_costs.csv",),
    "endpoints": ("endpoints.csv",),
    "descriptive": ("entry_gap.csv", "entry_gap_summary.csv", "grid.csv", "terciles.csv", "attribution.csv",
                    "dvol_gap_summary.csv"),
    "har": ("har_qlike.csv", "har_summary.csv"),
    "forward": ("forward_vrp.csv", "forward_straddles.csv", "forward_quotes.csv", "forward_summary.csv"),
    "summary": ("summary.json",),
}
DEPENDS = {
    "snapshots": (), "var30": ("snapshots",), "hedge": ("snapshots",), "costs": ("snapshots",),
    "endpoints": ("var30", "hedge"), "descriptive": ("var30", "hedge", "costs"), "har": ("var30",),
    "forward": ("snapshots",), "summary": ("endpoints", "descriptive", "har", "forward"),
}
STRADDLE_COLS = ["at", "rule_kind", "rule_value", "mult", "ticks", "status", "reason", "expiry", "T_days", "strike",
                 "F", "premium_usd", "pnl_usd", "pnl_norm", "fees", "slippage", "spread_usd", "basis_usd",
                 *[f"attr_{k}" for k in (*attribution.TERMS, "total")], "n_hedges", "hours", "stale_iv_hours",
                 "stale_curve_hours", "perp_missing_hours", "nearest_trade_gap", "delivery_price", "funding_paid_usd",
                 "funding_pnl_norm", "funding_missing_hours", "matched_vrp"]
VRP_COLS = ["at", "var30", "var30_3sd", "var30_5sd", "beyond_share", "T1", "T2", "src1", "src2", "dvol", "gap", "rv",
            "vrp", "reason", "cfg"]

# ---------------------------------------------------------------------------------------------------- frozen inputs


@dataclass
class Frozen:
    design_dir: Path
    cfg: SnapshotCfg
    rule: straddle.HedgeRule
    method: dict  # endpoint -> inference method
    delta: dict
    mde: dict  # endpoint -> {method: MDE matched to it} (power_matched.csv); the frozen method's one decides
    mde_power_csv: dict  # endpoint -> power.csv HAC/normal MDE (reported)
    n_holdout_power: int
    cuts: tuple  # (low/mid, mid/high) DVOL cuts
    design: dict  # endpoint -> in-sample design numbers (reported, not the target)
    sha256: dict
    design_values: dict  # endpoint -> finite design values (size-corrected critical value only)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _one_chosen(df: pd.DataFrame, name: str) -> pd.Series:
    c = df[df["chosen"].astype(bool)] if "chosen" in df else df.iloc[0:0]
    if len(c) != 1:
        raise RuntimeError(f"frozen input {name} has {len(c)} chosen rows (need exactly 1)")
    return c.iloc[0]


def load_frozen(design_dir: Path) -> Frozen:
    """Read the frozen design choices; raise on anything missing (nothing is re-derived here)."""
    design_dir = Path(design_dir)
    missing = [f for f in FROZEN_FILES if not (design_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"frozen design inputs missing in {design_dir}: {missing}; run scripts/run_design.py "
                                "and scripts/prereg_power.py and commit their outputs first")
    read = {f: pd.read_csv(design_dir / f) for f in FROZEN_FILES}
    gate = read["dvol_gate.csv"]
    if gate.empty or not bool(gate["pass"].iloc[0]):
        raise RuntimeError(f"the design DVOL gate did not pass ({design_dir / 'dvol_gate.csv'}); no frozen run exists")
    r = _one_chosen(read["selection_summary.csv"], "selection_summary.csv")
    cfg = SnapshotCfg(int(r["window_h"]), float(r["weight_cap"]), bool(r["direction_aware"]))
    h = _one_chosen(read["hedge_rules.csv"], "hedge_rules.csv")
    rule = straddle.HedgeRule(h["rule_kind"], int(h["rule_value"]) if h["rule_kind"] == "interval"
                              else float(h["rule_value"]))
    power = read["power.csv"].set_index("endpoint")
    inf = read["inference.csv"].set_index("endpoint")
    pm = read["power_matched.csv"].set_index("endpoint")
    method, delta, mde, mde_hac, design = {}, {}, {}, {}, {}
    for e in ENDPOINTS:
        if e not in power.index or e not in inf.index or e not in pm.index:
            raise RuntimeError(f"frozen input: endpoint {e!r} missing from power.csv, power_matched.csv or "
                               "inference.csv")
        m = str(inf.at[e, "primary_method"])
        if m not in METHODS:
            raise RuntimeError(f"frozen input: unknown inference method {m!r} for {e}")
        if str(pm.at[e, "method"]) != m:
            raise RuntimeError(f"frozen input: power_matched.csv method {pm.at[e, 'method']!r} for {e} is not "
                               f"inference.csv's {m!r}; rerun scripts/prereg_power.py")
        method[e], delta[e], mde_hac[e] = m, float(power.at[e, "delta"]), float(power.at[e, "mde"])
        mde[e] = {k: float(pm.at[e, f"mde_{k}"]) for k in METHODS}
        if not (np.isfinite(delta[e]) and np.isfinite(mde[e][m])):
            raise RuntimeError(f"frozen input: non-finite delta {delta[e]} or {m} MDE {mde[e][m]} for {e}")
        design[e] = {k: inf.at[e, k] for k in ("n", "mean", "median", "boot_lower", "nonoverlap_t_lower",
                                                "primary_lower", "decision_in_sample", "coverage_overlap30")
                     if k in inf.columns}
        design[e]["design_mean_var30"] = power.at[e, "design_mean_var30"] if "design_mean_var30" in power else None
    t = read["dvol_terciles.csv"]
    cuts = (float(t["cut_low_mid"].iloc[0]), float(t["cut_mid_high"].iloc[0])) if len(t) else (np.nan, np.nan)
    if not all(np.isfinite(cuts)):
        raise RuntimeError(f"frozen input: non-finite DVOL tercile cuts {cuts} in dvol_terciles.csv")
    if rule not in straddle.hedge_rules():
        raise RuntimeError(f"frozen hedge rule {rule} is not in configs/candidates.yaml's grid")
    return Frozen(design_dir=design_dir, cfg=cfg, rule=rule, method=method, delta=delta, mde=mde,
                  mde_power_csv=mde_hac, n_holdout_power=int(power.at["vrp", "n_holdout"]), cuts=cuts,
                  design=design, sha256={f: _sha(design_dir / f) for f in FROZEN_FILES},
                  design_values={e: rd._finite(x) for e, x in pp.design_series(design_dir).items()})


# ---------------------------------------------------------------------------------------------------- plan


@dataclass
class Holdout:
    plan: rd.Plan  # holdout starts; out/cache shared with fwd
    fwd: rd.Plan  # forward starts
    calendar: list  # every calendar day of the holdout start range at 08:00
    data_end: pd.Timestamp
    design_dir: Path


def detect_data_end(currency: str) -> pd.Timestamp:
    """00:00 UTC after the last day that has a ``{CUR}_USDC`` candle file in the holdout or forward partition."""
    periods.check_access(periods.HOLDOUT_START, periods.HOLDOUT_START)  # listing holdout files needs the unlock
    days = []
    for split in ("holdout", "forward"):
        d = store.data_root() / split / "candles" / f"{currency}_USDC"
        if d.is_dir():
            days += [p.name[:10] for p in d.glob("*.parquet")]
    if not days:
        raise RuntimeError(f"no {currency}_USDC candles in the holdout or forward partitions of {store.data_root()}")
    return pd.Timestamp(max(days), tz="UTC") + DAY


def make_holdout(currency: str = "BTC", smoke: bool = False, out=None, design=None, data_end=None,
                 force: bool = False) -> Holdout:
    base = Path(out) if out is not None else periods.REPO_ROOT / "results" / ("holdout_smoke" if smoke else "holdout")
    dbase = Path(design) if design is not None else periods.REPO_ROOT / "results" / "design"
    ddir = dbase if currency == "BTC" else dbase / currency.lower()
    end = pd.Timestamp(data_end, tz="UTC") if data_end is not None else detect_data_end(currency)
    if smoke:
        hdays = [periods.HOLDOUT_START + DAY * i for i in (1, 6, 12)]
        fdays = [periods.HOLDOUT_LAST_START + DAY * i for i in (2, 7)]
    else:
        hdays = list(pd.date_range(periods.HOLDOUT_START, periods.HOLDOUT_LAST_START, freq="D"))
        fdays = list(pd.date_range(periods.HOLDOUT_LAST_START + DAY, end.normalize(), freq="D"))
    hstarts = [d + HOUR * START_HOUR for d in hdays]
    fstarts = [d + HOUR * START_HOUR for d in fdays if d + HOUR * START_HOUR <= end]
    if smoke:
        hours = sorted(hstarts + fstarts)
    else:
        hours = list(pd.date_range(hstarts[0], end, freq="h"))
    plan = rd.Plan(currency=currency, smoke=smoke, out=base / currency, cache=base / "cache" / currency,
                   starts=hstarts, select_hours=[], model_hours=[], snapshot_hours=hours, fwdsens_hours=[],
                   origin_freq="M", n_sims=0, n_boot=0, processes=1 if smoke else (os.cpu_count() or 1), force=force)
    cal = [d + HOUR * START_HOUR for d in pd.date_range(hdays[0], hdays[-1], freq="D")]
    return Holdout(plan=plan, fwd=dataclasses.replace(plan, starts=fstarts), calendar=cal, data_end=end,
                   design_dir=ddir)


def check_holdout(h: Holdout) -> None:
    """Holdout starts in the holdout split, forward starts in the forward split."""
    bad = [s for s in h.plan.starts if periods.split_of(s) != "holdout"]
    bad += [s for s in h.fwd.starts if periods.split_of(s) != "forward"]
    if bad:
        raise ValueError(f"starts outside their split: {bad[:3]}")


# ---------------------------------------------------------------------------------------------------- helpers


def _ts(s) -> pd.Series:
    return pd.to_datetime(s, utc=True)


def _empty(cols) -> pd.DataFrame:
    return pd.DataFrame(columns=list(cols))


def _var30_frame(plan: rd.Plan, cfg: SnapshotCfg, label: str) -> pd.DataFrame:
    """run_design.stage_var30's table for ``plan.starts`` (not written)."""
    if not plan.starts:
        return _empty(VRP_COLS)
    rows = rd._pmap(plan, rd._var30_worker, [(plan.currency, at, cfg, plan.cache) for at in plan.starts], label)
    df = pd.DataFrame(rows).sort_values("at").reset_index(drop=True).assign(cfg=rd.cfg_key(cfg))
    df["dvol"] = df["at"].map(rd._dvol_at(plan))
    ok = np.isfinite(df["var30"]) & (df["var30"] >= 0)
    gap = mfiv.dvol_gap(df.loc[ok].set_index("at")["var30"], df.loc[ok].set_index("at")["dvol"])
    df["gap"] = df["at"].map(gap)
    return df.reindex(columns=VRP_COLS)


def _straddles(plan: rd.Plan, cfg: SnapshotCfg, runs: list, label: str) -> pd.DataFrame:
    if not plan.starts:
        return _empty(STRADDLE_COLS)
    res = rd._pmap(plan, rd._straddle_worker, [(plan.currency, at, cfg, plan.cache, runs) for at in plan.starts],
                   label)
    df = pd.DataFrame([r for rs in res for r in rs])
    for c in STRADDLE_COLS:
        if c not in df:
            df[c] = np.nan
    return df.sort_values(["at", "rule_kind", "rule_value", "mult", "ticks"]).reset_index(drop=True)


def _rule_rows(df: pd.DataFrame, rule, mult: float = 1.0, ticks: int = 1) -> pd.DataFrame:
    d = rd._chosen_rows(df, rule)
    if d.empty:
        return d
    return d[np.isclose(d["mult"].astype(float), mult) & np.isclose(d["ticks"].astype(float), ticks)]


def _cal(df: pd.DataFrame, col: str, calendar: list, ok_only: bool = True) -> pd.Series:
    """``col`` indexed by start, reindexed to ``calendar`` (NaN on missing days)."""
    if df.empty or col not in df:
        return pd.Series(np.nan, index=pd.DatetimeIndex(calendar), dtype=float)
    d = df[df["status"] == "ok"] if ok_only and "status" in df else df
    s = pd.Series(d[col].to_numpy(dtype=float), index=_ts(d["at"]))
    return s[~s.index.duplicated()].reindex(pd.DatetimeIndex(calendar))


def _lowers(x: pd.Series) -> dict:
    """Both pre-registered one-sided 95% lower bounds on the calendar-aligned series x."""
    with np.errstate(all="ignore"):
        t = float(stats.nonoverlap_t_lower(np.asarray(x, dtype=float)))
    return {"stationary_bootstrap_lower": rd._safe(stats.stationary_bootstrap_lower, x), "nonoverlap_t_lower": t}


def _decide(lower: float, mde: float, delta: float) -> tuple[str, str]:
    try:
        return stats.decide(lower, mde, delta), ""
    except ValueError as e:
        return "undetermined", str(e)


def window_cols(x: pd.Series, design_values) -> dict:
    """The non-overlap subsample actually used (every 30th calendar start, then missing ones dropped): m, window mean,
    window sd, and the secondary size-corrected lower bound mean - crit sd / sqrt(m), crit =
    prereg_power.size_corrected_crit(design values, m). Not used by decide()."""
    w = pp.window_stats(x)
    crit = pp.size_corrected_crit(design_values, w["m"])
    lower = (w["window_mean"] - crit * w["window_sd"] / np.sqrt(w["m"])
             if w["m"] >= 2 and np.isfinite(crit) else np.nan)
    return {"m": w["m"], "window_mean": w["window_mean"], "window_sd": w["window_sd"], "crit_size_corrected": crit,
            "lower_size_corrected": lower,
            "lower_size_corrected_label": "secondary: iid-resampled design t critical value; not used by decide()"}


def _describe(x) -> dict:
    a = rd._finite(x)
    return {"n": int(a.size), "mean": rd._mean(a), "median": rd._med(a), "sd": rd._sd(a),
            "p10": float(np.quantile(a, 0.1)) if a.size else np.nan,
            "p90": float(np.quantile(a, 0.9)) if a.size else np.nan}


# ---------------------------------------------------------------------------------------------------- stages


def stage_snapshots(h: Holdout, fz: Frozen) -> None:
    plan = h.plan
    rd.stamp_hourly_cfg(plan, fz.cfg)
    rows = rd._pmap(plan, rd._snapshot_worker, [(plan.currency, at, fz.cfg, plan.cache) for at in plan.snapshot_hours],
                    "snapshots")
    df = pd.DataFrame(rows).sort_values("at").reset_index(drop=True)
    df["split"] = [periods.split_of(t) for t in df["at"]]
    rd._write_csv(plan, "snapshots_hourly.csv", df.assign(cfg=rd.cfg_key(fz.cfg)))


def stage_var30(h: Holdout, fz: Frozen) -> None:
    rd.require_hourly(h.plan, fz.cfg)
    rd._write_csv(h.plan, "vrp.csv", _var30_frame(h.plan, fz.cfg, "var30"))


def stage_hedge(h: Holdout, fz: Frozen) -> None:
    rd.require_hourly(h.plan, fz.cfg)
    df = _straddles(h.plan, fz.cfg, [(r, 1.0, 1) for r in straddle.hedge_rules()], "hedge")
    rd._write_csv(h.plan, "straddles_hedge.csv", df)


def stage_costs(h: Holdout, fz: Frozen) -> None:
    rd.require_hourly(h.plan, fz.cfg)
    df = _straddles(h.plan, fz.cfg, [(fz.rule, m, t) for m, t in COST_VARIANTS], "costs")
    rd._write_csv(h.plan, "straddles_costs.csv", df)


def _series(h: Holdout, fz: Frozen) -> dict:
    """endpoint -> calendar-aligned holdout series."""
    v = rd._read_csv(h.plan, "vrp.csv")
    hedge = rd._read_csv(h.plan, "straddles_hedge.csv")
    return {"vrp": _cal(v, "vrp", h.calendar, ok_only=False),
            "straddle": _cal(_rule_rows(hedge, fz.rule), "pnl_norm", h.calendar)}


def stage_endpoints(h: Holdout, fz: Frozen) -> None:
    ser = _series(h, fz)
    hedge = _rule_rows(rd._read_csv(h.plan, "straddles_hedge.csv"), fz.rule)
    rows = []
    for name, x in ser.items():
        low = _lowers(x)
        method = fz.method[name]
        other = next(m for m in METHODS if m != method)
        mde, mde_o = fz.mde[name][method], fz.mde[name][other]
        dec, why = _decide(low[method], mde, fz.delta[name])
        dec_o, why_o = _decide(low[other], mde_o, fz.delta[name])
        n = int(rd._finite(x).size)
        rows.append({
            "endpoint": name, "label": "retrospective holdout", "n_calendar": len(x), "n": n,
            "n_missing": len(x) - n, "mean": rd._mean(x), "median": rd._med(x), "sd": rd._sd(x),
            "lag1": rd.lag1(x), "hac_t": rd._safe(stats.hac_t, x),
            "hac_t_label": "secondary; size-distorted at this n",
            "method": method, "lower": low[method], "other_method": other, "other_lower": low[other],
            "mde": mde, "mde_label": f"matched to {method} (power_matched.csv)",
            "mde_power_csv": fz.mde_power_csv[name],
            "mde_other_method": mde_o, "delta": fz.delta[name], "decision": dec, "decision_reason": why,
            "decision_other_method": dec_o, "decision_other_reason": why_o,
            "design_mean_in_sample": fz.design[name].get("mean", np.nan),
            "matched_vrp_mean": rd._mean(hedge.loc[hedge["status"] == "ok", "matched_vrp"])
            if name == "straddle" and len(hedge) else np.nan,
            **window_cols(x, fz.design_values[name]),
            "note": OVERLAP_NOTE if name == "straddle" else ""})
        rd.log(h.plan, f"{name}: mean={rows[-1]['mean']:.6g} lower({method})={low[method]:.6g} "
                       f"mde={mde:.6g} delta={fz.delta[name]:.6g} -> {dec} {why}")
    rd._write_csv(h.plan, "endpoints.csv", pd.DataFrame(rows))


def _entry_gap(h: Holdout, ok: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = ["at", "expiry", "T_days", "strike", "F", "premium_usd", "nearest_trade_gap"]
    d = ok.reindex(columns=cols).copy()
    leg_premium_coin = d["premium_usd"].astype(float) / d["F"].astype(float) / 2
    d["gap_frac_of_leg_premium"] = d["nearest_trade_gap"].astype(float) / leg_premium_coin
    g = rd._finite(d["nearest_trade_gap"])
    s = {"n_straddles": len(d), "n_with_trade_within_1h": int(g.size),
         **{f"gap_coin_{k}": v for k, v in _describe(g).items() if k != "n"},
         **{f"gap_frac_{k}": v for k, v in _describe(d["gap_frac_of_leg_premium"]).items() if k != "n"},
         "share_fill_below_trade": float(np.mean(g < 0)) if g.size else np.nan,
         "definition": "gap = model fill (SSVI minus 1x proxy) minus the nearest trade price of the same leg within "
                       "+-1 h, coin, mean over legs that traded; frac = gap / (premium per leg)"}
    return d, pd.DataFrame([s])


def _grid(h: Holdout, fz: Frozen, hedge: pd.DataFrame, cst: pd.DataFrame) -> pd.DataFrame:
    frames = [f for f in (hedge, cst) if len(f)]
    rows = []
    if frames:
        df = pd.concat(frames, ignore_index=True)
        for (k, val, m, t), d in df.groupby(["rule_kind", "rule_value", "mult", "ticks"]):
            x = _cal(d, "pnl_norm", h.calendar)
            low = _lowers(x)
            miss = Counter(d.loc[d["status"] != "ok", "reason"].astype(str))
            rows.append({"rule_kind": k, "rule_value": val, "mult": m, "ticks": t,
                         "frozen_rule": bool(k == fz.rule.kind and np.isclose(float(val), float(fz.rule.value))),
                         **rd._rule_summary(d), "missing_reasons": json.dumps(dict(miss)),
                         "boot_lower_raw": low["stationary_bootstrap_lower"],
                         "nonoverlap_t_lower_raw": low["nonoverlap_t_lower"], "label": RAW_LABEL})
    cols = ["rule_kind", "rule_value", "mult", "ticks", "frozen_rule", "n", "n_missing", "median_pnl_norm",
            "mean_pnl_norm", "sd_pnl_norm", "mean_fees", "mean_slippage", "mean_spread_usd", "mean_n_hedges",
            "missing_reasons", "boot_lower_raw", "nonoverlap_t_lower_raw", "label"]
    return pd.DataFrame(rows, columns=cols)


def _terciles(h: Holdout, fz: Frozen, v: pd.DataFrame, pn: pd.Series) -> pd.DataFrame:
    lo, hi = fz.cuts
    v = v.assign(at=_ts(v["at"]))
    v["pnl_norm"] = v["at"].map(pn)
    dv = v["dvol"].astype(float)
    v["tercile"] = np.select([dv <= lo, dv <= hi, dv > hi], ["low", "mid", "high"], "none")
    rows = []
    for t in ("low", "mid", "high", "none"):
        d = v[v["tercile"] == t].sort_values("at")
        rows.append({"tercile": t, "cut_low_mid": lo, "cut_mid_high": hi, "cuts_source": "design (frozen)",
                     "n_days": len(d), "vrp_n": int(rd._finite(d["vrp"]).size), "vrp_mean": rd._mean(d["vrp"]),
                     "vrp_median": rd._med(d["vrp"]),
                     "vrp_boot_lower_raw": rd._safe(stats.stationary_bootstrap_lower, d["vrp"]),
                     "straddle_n": int(rd._finite(d["pnl_norm"]).size),
                     "straddle_pnl_norm_mean": rd._mean(d["pnl_norm"]),
                     "straddle_pnl_norm_median": rd._med(d["pnl_norm"]),
                     "straddle_boot_lower_raw": rd._safe(stats.stationary_bootstrap_lower, d["pnl_norm"]),
                     "label": RAW_LABEL})
    return pd.DataFrame(rows)


ATTR_COMPONENTS = ([(f"attr_{k}", 1.0) for k in attribution.TERMS]
                   + [("spread_usd", 1.0), ("fees", -1.0), ("slippage", -1.0), ("basis_usd", 1.0)])


def _attribution(ok: pd.DataFrame) -> pd.DataFrame:
    """Mean and sum of each P&L component (signed as it enters pnl_usd), in USD and per unit premium."""
    rows = []
    prem = ok["premium_usd"].astype(float) if len(ok) else pd.Series(dtype=float)
    for c, sign in [*ATTR_COMPONENTS, ("attr_total", 1.0), ("pnl_usd", 1.0), ("funding_paid_usd", -1.0)]:
        x = sign * ok[c].astype(float) if len(ok) else pd.Series(dtype=float)
        rows.append({"component": c, "sign_in_pnl": sign, "n": int(rd._finite(x).size), "mean_usd": rd._mean(x),
                     "sum_usd": float(rd._finite(x).sum()), "mean_norm": rd._mean(x / prem) if len(ok) else np.nan,
                     "in_pnl": c not in ("attr_total", "pnl_usd", "funding_paid_usd"),
                     "note": "excluded from P&L (hedge marked at spot)" if c == "funding_paid_usd" else ""})
    if len(ok):
        recon = ok["pnl_usd"].astype(float) - sum(s * ok[c].astype(float) for c, s in
                                                  [("attr_total", 1.0), ("spread_usd", 1.0), ("fees", -1.0),
                                                   ("slippage", -1.0), ("basis_usd", 1.0)])
        rows.append({"component": "reconciliation_residual", "sign_in_pnl": 0.0, "n": int(rd._finite(recon).size),
                     "mean_usd": rd._mean(recon), "sum_usd": float(rd._finite(recon).sum()),
                     "mean_norm": rd._mean(recon / prem), "in_pnl": False,
                     "note": "pnl_usd - (attr_total + spread_usd - fees - slippage + basis_usd); ~0"})
    return pd.DataFrame(rows)


def stage_descriptive(h: Holdout, fz: Frozen) -> None:
    plan = h.plan
    v = rd._read_csv(plan, "vrp.csv")
    hedge = rd._read_csv(plan, "straddles_hedge.csv")
    cst = rd._read_csv(plan, "straddles_costs.csv")
    frozen_rows = _rule_rows(hedge, fz.rule)
    ok = frozen_rows[frozen_rows["status"] == "ok"] if len(frozen_rows) else frozen_rows
    gap_rows, gap_summary = _entry_gap(h, ok)
    rd._write_csv(plan, "entry_gap.csv", gap_rows)
    rd._write_csv(plan, "entry_gap_summary.csv", gap_summary)
    rd._write_csv(plan, "grid.csv", _grid(h, fz, hedge, cst))
    rd._write_csv(plan, "terciles.csv", _terciles(h, fz, v, _cal(frozen_rows, "pnl_norm", h.calendar)))
    rd._write_csv(plan, "attribution.csv", _attribution(ok))
    g = rd._finite(v["gap"])
    rd._write_csv(plan, "dvol_gap_summary.csv", pd.DataFrame([{
        "n_gap": int(g.size), "n_starts": len(v), "median_gap": rd._med(g),
        "median_abs_gap": float(np.median(np.abs(g))) if g.size else np.nan, "mean_gap": rd._mean(g),
        "share_abs_gap_above_threshold": float(np.mean(np.abs(g) > rd.DVOL_GATE)) if g.size else np.nan,
        "threshold": rd.DVOL_GATE, "note": "gate applied on design only; holdout reported descriptively"}]))


def stage_har(h: Holdout, fz: Frozen) -> None:
    rd.stage_har(h.plan)


# ---------------------------------------------------------------------------------------------------- forward


def load_books(currency: str) -> pd.DataFrame:
    """Recorded option book rows (forward period only), lock-checked per day; a truncated gzip tail is skipped."""
    cols = ["ts", "instrument_name", "bid_price", "ask_price", "mark_price", "mark_iv", "underlying_price"]
    base = store.data_root() / "forward" / "books" / currency
    rows = []
    for f in sorted(base.glob("*.jsonl.gz")) if base.is_dir() else []:
        day = pd.Timestamp(f.name[:10], tz="UTC")
        if periods.split_of(day) != "forward":
            continue
        periods.check_access(day, day + DAY - pd.Timedelta(milliseconds=1))
        try:
            with gzip.open(f, "rt") as fh:
                for line in fh:
                    try:
                        snap = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    ts = snap.get("ts")
                    for o in snap.get("options") or []:
                        rows.append((ts, *(o.get(c) for c in cols[1:])))
        except (EOFError, OSError) as e:
            print(f"warning: {f}: truncated ({e}); kept the lines read before it", flush=True)
    df = pd.DataFrame(rows, columns=cols)
    for c in cols[2:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _proxy_for(plan: rd.Plan, day: pd.Timestamp) -> tuple:
    """(proxy table, the day it was built for): the book day's own proxy, else the latest of the previous
    PROXY_LOOKBACK_DAYS (trade data ends before the recorder's days), else (None, None)."""
    for i in range(PROXY_LOOKBACK_DAYS + 1):
        d = day - DAY * i
        p = rd.day_proxy(plan.currency, d, plan.cache)
        if p is not None:
            return p, d
    return None, None


def _bucket_proxy(p: pd.DataFrame | None, mb: int, tb: int) -> float:
    """costs.proxy_lookup at the centre of bucket (mb, tb): the bucket median if n >= 30, else the pooled median."""
    if p is None:
        return np.nan
    me, te = costs.BUCKETS["moneyness"], costs.BUCKETS["tenor_days"]
    T = 0.5 * (te[tb] + te[tb + 1]) / 365
    return costs.proxy_lookup(p, 0.5 * (me[mb] + me[mb + 1]) * np.sqrt(T), 1.0, T)


def quote_table(books: pd.DataFrame, plan: rd.Plan) -> pd.DataFrame:
    """Per two-sided quote: bucket, half-spread, mark-bid (sell side), ask-mark, and the proxy for its bucket."""
    cols = ["ts", "day", "instrument_name", "m_bucket", "t_bucket", "half_spread", "sell_edge", "buy_edge", "mark",
            "proxy_coin", "proxy_day"]
    if books.empty:
        return _empty(cols)
    b = books[(books["bid_price"] > 0) & (books["ask_price"] >= books["bid_price"]) & (books["mark_price"] > 0)
              & (books["mark_iv"] > 0) & (books["underlying_price"] > 0)].copy()
    parsed = {}
    for n in b["instrument_name"].dropna().unique():
        try:
            parsed[n] = instruments.parse(n)
        except ValueError:
            continue
    b = b[b["instrument_name"].isin(parsed)]
    if b.empty:
        return _empty(cols)
    b["expiry"] = b["instrument_name"].map(lambda n: parsed[n].expiry)
    b["strike"] = b["instrument_name"].map(lambda n: parsed[n].strike)
    T = (b["expiry"] - pd.to_datetime(b["ts"], unit="ms", utc=True)).dt.total_seconds() / YEAR_S
    b, T = b[(T > 0).to_numpy()], T[T > 0]
    now = pd.to_datetime(b["ts"], unit="ms", utc=True)
    k = np.log(b["strike"] / b["underlying_price"])
    m = k.abs() / (b["mark_iv"] / 100 * np.sqrt(T))
    me, te = np.asarray(costs.BUCKETS["moneyness"], float), np.asarray(costs.BUCKETS["tenor_days"], float)
    days = T * 365
    inside = ((m >= me[0]) & (m < me[-1]) & (days >= te[0]) & (days < te[-1])).to_numpy()
    b, m, days, now = b[inside], m[inside], days[inside], now[inside]
    out = pd.DataFrame({"ts": b["ts"].to_numpy(), "day": now.dt.normalize().to_numpy(),
                        "instrument_name": b["instrument_name"].to_numpy(),
                        "m_bucket": np.digitize(m, me) - 1, "t_bucket": np.digitize(days, te) - 1,
                        "half_spread": ((b["ask_price"] - b["bid_price"]) / 2).to_numpy(),
                        "sell_edge": (b["mark_price"] - b["bid_price"]).to_numpy(),
                        "buy_edge": (b["ask_price"] - b["mark_price"]).to_numpy(), "mark": b["mark_price"].to_numpy()})
    out["day"] = _ts(out["day"])
    out["proxy_coin"] = np.nan
    out["proxy_day"] = ""
    for day in out["day"].unique():
        p, pday = _proxy_for(plan, pd.Timestamp(day))
        sel = (out["day"] == day).to_numpy()
        for (mb, tb), idx in out[sel].groupby(["m_bucket", "t_bucket"]).groups.items():
            out.loc[idx, "proxy_coin"] = _bucket_proxy(p, int(mb), int(tb))
        out.loc[sel, "proxy_day"] = str(pday.date()) if pday is not None else ""
    return out[cols]


def quote_summary(q: pd.DataFrame) -> pd.DataFrame:
    me, te = costs.BUCKETS["moneyness"], costs.BUCKETS["tenor_days"]
    cols = ["bucket", "m_lo", "m_hi", "t_lo", "t_hi", "n_quotes", "n_snapshots", "n_instruments",
            "median_half_spread_coin", "median_sell_edge_coin", "median_buy_edge_coin", "median_proxy_coin",
            "proxy_over_sell_edge", "median_half_spread_frac_of_mark", "proxy_days", "label"]
    rows = []
    groups = [("all", q)] + [((int(mb), int(tb)), d) for (mb, tb), d in q.groupby(["m_bucket", "t_bucket"])] \
        if len(q) else []
    for key, d in groups:
        sell, prox = rd._med(d["sell_edge"]), rd._med(d["proxy_coin"])
        rows.append({"bucket": "all" if key == "all" else f"m{key[0]}_t{key[1]}",
                     "m_lo": np.nan if key == "all" else me[key[0]], "m_hi": np.nan if key == "all" else me[key[0] + 1],
                     "t_lo": np.nan if key == "all" else te[key[1]], "t_hi": np.nan if key == "all" else te[key[1] + 1],
                     "n_quotes": len(d), "n_snapshots": d["ts"].nunique(),
                     "n_instruments": d["instrument_name"].nunique(),
                     "median_half_spread_coin": rd._med(d["half_spread"]), "median_sell_edge_coin": sell,
                     "median_buy_edge_coin": rd._med(d["buy_edge"]), "median_proxy_coin": prox,
                     "proxy_over_sell_edge": prox / sell if np.isfinite(sell) and sell > 0 else np.nan,
                     "median_half_spread_frac_of_mark": rd._med(d["half_spread"] / d["mark"]),
                     "proxy_days": ";".join(sorted(set(d["proxy_day"].astype(str)) - {""})),
                     "label": "descriptive; thin forward sample, no significance"})
    return pd.DataFrame(rows, columns=cols)


def stage_forward(h: Holdout, fz: Frozen) -> None:
    fwd = h.fwd
    if fwd.starts:
        rd.require_hourly(fwd, fz.cfg)
    v = _var30_frame(fwd, fz.cfg, "forward var30")
    v["window_end"] = _ts(v["at"]) + DAY * rd.RV_DAYS if len(v) else pd.Series(dtype="datetime64[ns, UTC]")
    v["outcome_complete"] = (v["window_end"] <= h.data_end) if len(v) else pd.Series(dtype=bool)
    if len(v):
        inc = ~v["outcome_complete"].astype(bool)
        v.loc[inc, ["rv", "vrp"]] = np.nan
        v.loc[inc & (v["reason"].fillna("") == ""), "reason"] = "outcome_incomplete"
    rd._write_csv(h.plan, "forward_vrp.csv", v)
    s = _straddles(fwd, fz.cfg, [(fz.rule, 1.0, 1)], "forward straddles")
    if len(s):  # a settlement after the data end is not a complete outcome, whatever the store holds
        late = (s["status"] == "ok") & (_ts(s["expiry"]) > h.data_end)
        s.loc[late, "status"] = "missing"
        s.loc[late, "reason"] = "outcome_incomplete"
    rd._write_csv(h.plan, "forward_straddles.csv", s)
    books = load_books(h.plan.currency)
    q = quote_table(books, h.plan)
    qs = quote_summary(q)
    rd._write_csv(h.plan, "forward_quotes.csv", qs)
    done = v[v["outcome_complete"].astype(bool)] if len(v) else v
    ok = s[s["status"] == "ok"] if len(s) else s
    rd._write_csv(h.plan, "forward_summary.csv", pd.DataFrame([{
        "data_end": str(h.data_end), "n_starts": len(v),
        "first_start": str(min(fwd.starts)) if fwd.starts else "",
        "last_start": str(max(fwd.starts)) if fwd.starts else "",
        "n_var30": int(rd._finite(v["var30"]).size) if len(v) else 0, "var30_mean_all": rd._mean(v.get("var30")),
        "n_outcome_complete": len(done), "n_vrp_complete": int(rd._finite(done["vrp"]).size) if len(done) else 0,
        "vrp_mean_complete": rd._mean(done.get("vrp")), "vrp_median_complete": rd._med(done.get("vrp")),
        "n_straddle_settled": len(ok), "straddle_mean_pnl_norm_settled": rd._mean(ok.get("pnl_norm")),
        "straddle_missing_reasons": json.dumps(dict(Counter(s.loc[s["status"] != "ok", "reason"].astype(str))))
        if len(s) else "{}",
        "n_book_rows": len(books), "n_book_snapshots": int(books["ts"].nunique()) if len(books) else 0,
        "book_first": str(pd.to_datetime(books["ts"].min(), unit="ms", utc=True)) if len(books) else "",
        "book_last": str(pd.to_datetime(books["ts"].max(), unit="ms", utc=True)) if len(books) else "",
        "n_quotes_compared": len(q),
        "note": "descriptive only: outcomes after the data end are incomplete and excluded; months of forward data "
                "cannot support a VRP significance claim"}]))


# ---------------------------------------------------------------------------------------------------- summary


def _clean(x):
    """JSON-safe: NaN/inf -> None, numpy scalars -> Python."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, (pd.Timestamp, Path)):
        return str(x)
    return x


def _records(plan: rd.Plan, name: str) -> list:
    return rd._read_csv(plan, name).to_dict(orient="records")


def stage_summary(h: Holdout, fz: Frozen) -> None:
    plan = h.plan
    ep = rd._read_csv(plan, "endpoints.csv").set_index("endpoint")
    unlock = periods.REPO_ROOT / periods.UNLOCK_FILE
    out = {
        "currency": plan.currency, "smoke": plan.smoke,
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_head": rd._git_head(), "code_sha256_run_design": rd.code_sha256(),
        "run_holdout_sha256": _sha(Path(__file__).resolve()),
        "holdout_unlock": unlock.read_text().split() if unlock.exists() else None,
        "qualifiers": list(QUALIFIERS),
        "labels": {"holdout": "retrospective holdout", "straddle": "model-price backtest, 1x estimated spread",
                   "design": "in-sample (design)", "descriptive": RAW_LABEL},
        "periods": {"holdout_start": str(periods.HOLDOUT_START), "holdout_last_start": str(periods.HOLDOUT_LAST_START),
                    "n_holdout_calendar_days": len(h.calendar), "n_holdout_power": fz.n_holdout_power,
                    "data_end": str(h.data_end)},
        "frozen": {"design_dir": str(fz.design_dir), "sha256": fz.sha256, "snapshot_cfg": rd.cfg_key(fz.cfg),
                   "hedge_rule": {"kind": fz.rule.kind, "value": fz.rule.value}, "inference_method": fz.method,
                   "delta": fz.delta, "mde_matched": fz.mde, "mde_power_csv": fz.mde_power_csv,
                   "dvol_tercile_cuts": list(fz.cuts), "design_in_sample": fz.design},
        "primary": {"endpoint": "mean 30-day VRP (IV^2 - RV, annualized variance)", **ep.loc["vrp"].to_dict()},
        "secondary": {"endpoint": "short ATM straddle mean pnl_norm, frozen hedge rule, 1x spread, 1 tick",
                      **ep.loc["straddle"].to_dict()},
        "entry_gap": _records(plan, "entry_gap_summary.csv")[0],
        "dvol_gap": _records(plan, "dvol_gap_summary.csv")[0],
        "descriptive": {"grid": _records(plan, "grid.csv"), "terciles": _records(plan, "terciles.csv"),
                        "attribution": _records(plan, "attribution.csv"),
                        "har_qlike": _records(plan, "har_summary.csv")[0]},
        "forward": {**_records(plan, "forward_summary.csv")[0], "quotes": _records(plan, "forward_quotes.csv")},
    }
    plan.out.mkdir(parents=True, exist_ok=True)
    (plan.out / "summary.json").write_text(json.dumps(_clean(out), indent=1, allow_nan=False) + "\n")
    rd.log(plan, f"wrote summary.json: primary={out['primary']['decision']} secondary={out['secondary']['decision']}")


# ---------------------------------------------------------------------------------------------------- main


def downstream(stage: str) -> list[str]:
    out: set[str] = set()
    todo = [stage]
    while todo:
        s = todo.pop()
        for t, deps in DEPENDS.items():
            if s in deps and t not in out:
                out.add(t)
                todo.append(t)
    return [s for s in STAGES if s in out]


def invalidate(plan: rd.Plan, stage: str, include_self: bool = False) -> None:
    for st in ([stage] if include_self else []) + downstream(stage):
        for f in OUTPUTS[st]:
            p = plan.out / f
            if p.exists():
                p.unlink()
                rd.log(plan, f"invalidated {f} (downstream of {stage})")


def check_cache(h: Holdout, fz: Frozen, clear: bool = False) -> None:
    """Cache built from this run_design code (its workers write the pickles) and outputs from these frozen inputs;
    ``clear`` deletes the cache and every output."""
    plan = h.plan
    frozen_p = plan.out / "frozen.json"
    if clear:
        if plan.cache.exists():
            shutil.rmtree(plan.cache)
            rd.log(plan, f"cleared cache {plan.cache}")
        invalidate(plan, "snapshots", include_self=True)
        frozen_p.unlink(missing_ok=True)
    code = rd.code_sha256()
    have = rd._manifest(plan)
    if have and have.get("code_sha256") != code:
        raise RuntimeError(f"cache {plan.cache} was built from other code (code_sha256 {have.get('code_sha256')}, "
                           f"now {code}); rerun with --clear-cache to delete it")
    if not have:
        rd._write_manifest(plan, {"code_sha256": code, "git_head_info": rd._git_head()})
    rec = {"design_dir": str(fz.design_dir), "sha256": fz.sha256, "data_end": str(h.data_end)}
    old = json.loads(frozen_p.read_text()) if frozen_p.exists() else None
    if old is not None and (old.get("sha256") != fz.sha256 or old.get("data_end") != rec["data_end"]):
        raise RuntimeError(f"{frozen_p} records other frozen design inputs or data end ({old.get('data_end')} vs "
                           f"{rec['data_end']}); outputs here were computed from them. "
                           "Rerun with --clear-cache")
    plan.out.mkdir(parents=True, exist_ok=True)
    frozen_p.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")


RUNNERS = {"snapshots": stage_snapshots, "var30": stage_var30, "hedge": stage_hedge, "costs": stage_costs,
           "endpoints": stage_endpoints, "descriptive": stage_descriptive, "har": stage_har, "forward": stage_forward,
           "summary": stage_summary}


def main(currency: str = "BTC", smoke: bool = False, stages=None, force: bool = False, out=None, design=None,
         processes: int | None = None, clear_cache: bool = False, data_end=None) -> int:
    """Run the requested stages (all by default) in order; raises HoldoutLocked while HOLDOUT_UNLOCK is absent."""
    if not periods.is_unlocked():
        raise HoldoutLocked("run_holdout reads the holdout and HOLDOUT_UNLOCK is absent (commit PREREGISTRATION.md, "
                            "then run scripts/unlock_holdout.py)")
    todo = set(STAGES if not stages else stages)
    bad = todo - set(STAGES)
    if bad:
        raise ValueError(f"unknown stage(s) {sorted(bad)}; choose from {STAGES}")
    h = make_holdout(currency, smoke, out, design, data_end, force)
    fz = load_frozen(h.design_dir)
    if processes:
        h.plan.processes = h.fwd.processes = processes
    check_holdout(h)
    check_cache(h, fz, clear_cache)
    rd.log(h.plan, f"holdout run: smoke={smoke} out={h.plan.out} design={h.design_dir} cfg={rd.cfg_key(fz.cfg)} "
                   f"rule={fz.rule} methods={fz.method} data_end={h.data_end} holdout starts={len(h.plan.starts)} "
                   f"forward starts={len(h.fwd.starts)} hours={len(h.plan.snapshot_hours)}")
    for st in STAGES:
        if st not in todo:
            continue
        if not force and all((h.plan.out / f).exists() for f in OUTPUTS[st]):
            rd.log(h.plan, f"stage {st}: outputs exist, skipped")
            continue
        rd.log(h.plan, f"stage {st}: start")
        invalidate(h.plan, st)
        RUNNERS[st](h, fz)
        rd.log(h.plan, f"stage {st}: done")
    rd.log(h.plan, "holdout run complete")
    return 0


def _cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--currency", default="BTC", choices=("BTC", "ETH"))
    ap.add_argument("--stage", action="append", choices=STAGES, help="run only these stages (repeatable)")
    ap.add_argument("--force", action="store_true", help="recompute stage outputs even if they exist")
    ap.add_argument("--smoke", action="store_true", help="three holdout and two forward starts, no pool")
    ap.add_argument("--design", type=Path, default=None, help="frozen design base directory (default results/design)")
    ap.add_argument("--out", type=Path, default=None, help="output base directory (default results/holdout)")
    ap.add_argument("--processes", type=int, default=None, help="worker processes (default: all cores; smoke: 1)")
    ap.add_argument("--clear-cache", action="store_true", help="delete this currency's cache and outputs")
    ap.add_argument("--data-end", default=None, help="override the data end (UTC date/time; default: detected)")
    a = ap.parse_args(argv)
    return main(a.currency, a.smoke, a.stage, a.force, a.out, a.design, a.processes, a.clear_cache, a.data_end)


if __name__ == "__main__":
    sys.exit(_cli())
