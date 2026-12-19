"""Design-period run: every analysis that PREREGISTRATION.md needs, with the holdout locked.

Usage: ``python scripts/run_design.py --currency BTC [--stage X ...] [--force] [--smoke] [--out DIR] [--processes N]
[--clear-cache]``.

Stages run in this order; each writes CSVs under the output directory and is skipped when its outputs exist (unless
``--force``). Per-hour work is cached under ``{base}/cache/{currency}/`` so an interrupted stage resumes.

- ``select``     Rolling-origin SnapshotCfg selection: SSVI only, all candidates, hours 02/08/14/20 UTC of each design
                 day, OOS IV RMSE on the next hour's prints. Expanding monthly origins; the final choice is the lowest
                 median over the whole design period. Cfgs scoring on < 95% as many hours as the best are excluded
                 (per origin and final); the survivors are compared on hours where all of them scored.
- ``models``     Model comparison at 08:00 with the chosen cfg: OOS RMSE, mark-IV RMSE, butterfly and calendar
                 violation rates for SSVI, raw SVI, SABR and spline; per-hour coverage.
- ``fwdsens``    Forward-sensitivity table on the 1st of each design month at 08:00.
- ``snapshots``  Hourly SSVI snapshots (chosen cfg) over [DESIGN_START, DESIGN_OUTCOME_END], one pickle per hour
                 with the forward-curve inputs; feeds var30 and the straddles.
- ``var30``      Daily 08:00 var30, DVOL, RV over [start, start + 30 d] and VRP.
- ``gate``       Median |DVOL gap| > 3 vol points: write dvol_investigation.md and stop (exit code 3). Always checked
                 before any later stage, never skipped.
- ``hedge``      Straddles under every hedge rule at 1x spread, 1 tick; the best median pnl_norm, on starts where
                 every rule completed, wins.
- ``costs``      The chosen rule at 0x and 2x spread and at 5 ticks (descriptive).
- ``power``      delta and MDE for VRP and straddle; n_holdout = holdout start days counted from ``periods``.
- ``inference``  coverage_sim with overlap 30 at the daily AR(1) phi calibrated so the simulated overlapping series
                 matches the design VRP lag-1 autocorrelation (switch to nonoverlap_t_lower if < 0.90); plain AR(1)
                 at the raw lag-1 for reference; in-sample bounds.
- ``terciles``   DVOL tercile cuts (design, 08:00) and the descriptive regime split.
- ``har``        HAR-RV (expanding window, no look-ahead) versus var30 under QLIKE.
- ``funding``    Perp funding the hedge ignores, in pnl_norm units.

Every read goes through ``volsurface.store`` (lock-checked); no range ends after DESIGN_OUTCOME_END or starts after
DESIGN_LAST_START. ``--smoke`` shrinks everything (three start days, no pool, few simulations).

A stage that runs deletes the outputs of every stage that depends on it (``DEPENDS``). The cache carries
``manifest.json``: ``code_sha256`` (src/volsurface/**/*.py, this script, configs/candidates.yaml), the hourly cfg and
an informational git HEAD. A code mismatch stops the run unless ``--clear-cache`` deletes the cache, which also
deletes the outputs of the snapshots stage and everything downstream of it.
"""

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volsurface import costs, forward, mfiv, periods, realized, snapshot, stats, store, straddle, svi  # noqa: E402
from volsurface.snapshot import SnapshotCfg  # noqa: E402

HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
START_HOUR = 8
SELECT_HOURS = (2, 8, 14, 20)
RV_DAYS = 30
DVOL_GATE = 3.0  # vol points
DELTA_FRAC = 0.10
DELTA_STRADDLE = 0.10
COVERAGE_MIN = 0.90
HAR_LOOKBACK = pd.Timedelta(days=60)
K_GRID_N = 101
EXIT_GATE = 3
SCORED_MIN_FRAC = 0.95
EXCLUSION_RULE = ("a cfg is excluded if its n_scored is below 95% of the best cfg's n_scored over the same hours; "
                  "the survivors are ranked by median OOS SSVI IV RMSE over hours where every survivor scored")
PHI_CAL_PATHS = 200
PHI_CAL_BURN = 500  # AR(1) burn-in; the time constant at phi = 0.99 is 100 days
HEDGE_MIN_FRAC = 0.95
SCRIPT_REPO = Path(__file__).resolve().parents[1]

STAGES = ("select", "models", "fwdsens", "snapshots", "var30", "gate", "hedge", "costs", "power", "inference",
          "terciles", "har", "funding")
POST_GATE = ("hedge", "costs", "power", "inference", "terciles", "har", "funding")
OUTPUTS = {
    "select": ("selection_hourly.csv", "selection_origins.csv", "selection_summary.csv"),
    "models": ("models_hourly.csv", "models_summary.csv", "coverage_0800.csv"),
    "fwdsens": ("forward_sensitivity.csv",),
    "snapshots": ("snapshots_hourly.csv",),
    "var30": ("vrp.csv",),
    "gate": ("dvol_gate.csv",),
    "hedge": ("straddles_hedge.csv", "hedge_rules.csv"),
    "costs": ("straddles_costs.csv", "costs_summary.csv"),
    "power": ("power.csv",),
    "inference": ("inference.csv",),
    "terciles": ("dvol_terciles.csv",),
    "har": ("har_qlike.csv", "har_summary.csv"),
    "funding": ("funding.csv",),
}


# Which stages read which stages' outputs (gate reads var30; post-gate stages are also gated by it).
DEPENDS = {
    "select": (), "models": ("select",), "fwdsens": ("select",), "snapshots": ("select",), "var30": ("snapshots",),
    "gate": ("var30",), "hedge": ("select", "snapshots", "gate"), "costs": ("hedge",), "power": ("var30", "hedge"),
    "inference": ("var30", "hedge", "power"), "terciles": ("var30", "hedge"), "har": ("var30",),
    "funding": ("hedge", "costs"),
}
EXTRA_OUTPUTS = {"gate": ("dvol_investigation.md",)}

# ---------------------------------------------------------------------------------------------------- plan


@dataclass
class Plan:
    currency: str
    smoke: bool
    out: Path
    cache: Path
    starts: list  # 08:00 UTC design starts
    select_hours: list
    model_hours: list
    snapshot_hours: list
    fwdsens_hours: list
    origin_freq: str
    n_sims: int
    n_boot: int
    processes: int
    force: bool = False


def make_plan(currency: str = "BTC", smoke: bool = False, out: Path | None = None, force: bool = False) -> Plan:
    """Hours and sizes for a run. Full: every design day; smoke: three start days, no pool, few simulations."""
    base = Path(out) if out is not None else periods.REPO_ROOT / "results" / ("design_smoke" if smoke else "design")
    out_dir = base if currency == "BTC" else base / currency.lower()
    if smoke:
        days = [periods.DESIGN_START + DAY * i for i in (1, 6, 12)]
    else:
        days = list(pd.date_range(periods.DESIGN_START, periods.DESIGN_LAST_START, freq="D"))
    starts = [d + HOUR * START_HOUR for d in days]
    if smoke:
        select_hours, snap_hours, fwd_hours = starts, starts, starts[:1]
    else:
        select_hours = [d + HOUR * h for d in days for h in SELECT_HOURS]
        snap_hours = list(pd.date_range(periods.DESIGN_START, periods.DESIGN_OUTCOME_END.floor("h"), freq="h"))
        fwd_hours = [d + HOUR * START_HOUR for d in days if d.day == 1]
    return Plan(currency=currency, smoke=smoke, out=out_dir, cache=base / "cache" / currency, starts=starts,
                select_hours=select_hours, model_hours=starts, snapshot_hours=snap_hours, fwdsens_hours=fwd_hours,
                origin_freq="W" if smoke else "M", n_sims=20 if smoke else 1000, n_boot=200 if smoke else 2000,
                processes=1 if smoke else (os.cpu_count() or 1), force=force)


def check_plan(plan: Plan) -> None:
    """Every start <= DESIGN_LAST_START and every read ends <= DESIGN_OUTCOME_END (the store also enforces it)."""
    last_start = max(plan.starts + plan.select_hours + plan.model_hours + plan.fwdsens_hours)
    if last_start.normalize() > periods.DESIGN_LAST_START:
        raise ValueError(f"start {last_start} is after DESIGN_LAST_START")
    ends = [max(plan.starts) + DAY * periods.MAX_OUTCOME_DAYS, max(plan.snapshot_hours),
            max(plan.select_hours) + HOUR]
    if max(ends) > periods.DESIGN_OUTCOME_END:
        raise ValueError(f"a read ends at {max(ends)}, after DESIGN_OUTCOME_END")


# ---------------------------------------------------------------------------------------------------- helpers


def log(plan_or_cur, msg: str) -> None:
    cur = plan_or_cur.currency if isinstance(plan_or_cur, Plan) else plan_or_cur
    print(f"{datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S')} [{cur}] {msg}", flush=True)


def _ms(t: pd.Timestamp) -> int:
    return int(t.timestamp() * 1000)


def _stamp(t: pd.Timestamp) -> str:
    return t.strftime("%Y%m%dT%H")


def cfg_key(cfg: SnapshotCfg) -> str:
    return f"w{cfg.window_h}_c{cfg.weight_cap:g}_{'da' if cfg.direction_aware else 'nd'}"


def _dump(f: Path, obj) -> None:
    """Pickle atomically (tmp file + rename), so a killed run never leaves a truncated cache entry."""
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    tmp.write_bytes(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(f)


def _finite(x) -> np.ndarray:
    if x is None:
        return np.array([])
    a = np.atleast_1d(np.asarray(x, dtype=float))
    return a[np.isfinite(a)]


def _med(x) -> float:
    a = _finite(x)
    return float(np.median(a)) if a.size else float("nan")


def _mean(x) -> float:
    a = _finite(x)
    return float(a.mean()) if a.size else float("nan")


def _sd(x) -> float:
    a = _finite(x)
    return float(a.std(ddof=1)) if a.size > 1 else float("nan")


def _pmap(plan: Plan, fn, items: list, label: str) -> list:
    """fn over items, in a spawn Pool of ``plan.processes`` (inline when 1); logs progress about every 5%."""
    n = len(items)
    log(plan, f"{label}: {n} tasks on {plan.processes} process(es)")
    every = max(1, n // 20)
    out = []
    if plan.processes <= 1:
        it = map(fn, items)
        pool = None
    else:
        pool = mp.get_context("spawn").Pool(plan.processes)
        it = pool.imap_unordered(fn, items, chunksize=max(1, min(8, n // (plan.processes * 8) or 1)))
    try:
        for i, r in enumerate(it, 1):
            out.append(r)
            if i % every == 0 or i == n:
                log(plan, f"{label}: {i}/{n}")
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return out


def _write_csv(plan: Plan, name: str, df: pd.DataFrame) -> None:
    plan.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(plan.out / name, index=False)
    log(plan, f"wrote {name} ({len(df)} rows)")


def _read_csv(plan: Plan, name: str, **kw) -> pd.DataFrame:
    p = plan.out / name
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run its stage first")
    return pd.read_csv(p, **kw)


def _ts(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True)


# ---------------------------------------------------------------------------------------------------- market inputs

_PROXY: dict = {}


def day_proxy(cur: str, day: pd.Timestamp, cache: Path):
    """Spread-proxy table from the trailing 24 h of option prints before ``day`` 00:00 (no look-ahead), with the
    forward curve at ``day`` 00:00; None if there is no curve or no usable print. Cached on disk and in-process."""
    day = day.normalize()
    key = (str(cache), cur, day)
    if key in _PROXY:
        return _PROXY[key]
    f = cache / "proxy" / f"{day.date()}.pkl"
    if f.exists():
        p = pickle.loads(f.read_bytes())
    else:
        p = None
        try:
            curve = snapshot.curve_for(day, cur)
        except ValueError:
            curve = None
        if curve is not None:
            tr = store.load_trades(cur, day - DAY, day - pd.Timedelta(milliseconds=1))
            if len(tr):
                t = costs.spread_proxy(forward._parsed(tr), curve)
                p = None if t.empty else t
        _dump(f, p)
    _PROXY[key] = p
    return p


def curve_inputs(at: pd.Timestamp, cur: str):
    """(inputs, error): ``forward.curve_inputs`` or None with the ValueError message."""
    try:
        return forward.curve_inputs(at, cur), ""
    except ValueError as e:
        return None, str(e)


def make_curve(at: pd.Timestamp, inputs):
    """The snapshot curve (``snapshot.curve_for``) rebuilt from cached inputs."""
    return forward.forward_curve(at, *inputs, min_node_T=snapshot.MIN_NODE_T)


def _window_trades(trades: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.DataFrame:
    """Prints with timestamp in (lo, hi]."""
    if trades is None or trades.empty:
        return pd.DataFrame()
    m = (trades["timestamp"] > _ms(lo)) & (trades["timestamp"] <= _ms(hi))
    return trades[m]


def _cov_row(snap) -> dict:
    c = snap.coverage
    return {"usable": bool(c.get("usable", False)), "expiries_seen": c.get("expiries_seen", 0),
            "expiries_kept": c.get("expiries_kept", 0), "strikes_kept": c.get("strikes_kept", 0),
            "n_prints": c.get("n_prints", 0)}


# ---------------------------------------------------------------------------------------------------- select


def _select_worker(args) -> list[dict]:
    cur, at, cfgs, cache = args
    f = cache / "select" / f"{_stamp(at)}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    wmax = max(c.window_h for c in cfgs)
    nxt = at + HOUR
    inp, _ = curve_inputs(at, cur)
    inp_n, _ = curve_inputs(nxt, cur)
    rows = []
    base = {"at": at}
    if inp is None:
        rows = [{**base, "cfg": cfg_key(c), "window_h": c.window_h, "weight_cap": c.weight_cap,
                 "direction_aware": c.direction_aware, "usable": False, "oos_ssvi": float("nan"),
                 "reason": "no_curve"} for c in cfgs]
    else:
        trades = store.load_trades(cur, at - HOUR * wmax, nxt)
        perp = snapshot.load_perp(cur, at - HOUR * (wmax + 1), nxt)
        proxy = day_proxy(cur, at, cache)
        curve = make_curve(at, inp)
        now = _window_trades(trades, at - HOUR * wmax, at)
        later = _window_trades(trades, at, nxt)
        curve_n = make_curve(nxt, inp_n) if inp_n is not None else None
        for c in cfgs:
            snap = snapshot.build(at, now, curve, c, proxy, models=("ssvi",), perp=perp)
            oos, reason = float("nan"), ""
            if "ssvi" not in snap.fits:
                reason = "no_ssvi"
            elif curve_n is None:
                reason = "no_curve_next"
            else:
                oos = snapshot.score_oos(snap, later, curve_n, perp=perp, at_next=nxt).get("ssvi", float("nan"))
                reason = "" if np.isfinite(oos) else "no_oos_prints"
            rows.append({**base, "cfg": cfg_key(c), "window_h": c.window_h, "weight_cap": c.weight_cap,
                         "direction_aware": c.direction_aware, **_cov_row(snap), "oos_ssvi": oos, "reason": reason})
    _dump(f, rows)
    return rows


def _common(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """hours x cfg OOS table restricted to hours where every cfg in ``keys`` scored."""
    w = df.pivot_table(index="at", columns="cfg", values="oos_ssvi", aggfunc="first").reindex(columns=keys)
    return w.dropna()


def _medians(df: pd.DataFrame, keys: list[str]) -> pd.Series:
    """Median OOS SSVI RMSE per cfg over hours where every cfg in ``keys`` scored."""
    w = _common(df, keys)
    return w.median() if len(w) and keys else pd.Series(float("nan"), index=keys, dtype=float)


def n_scored(df: pd.DataFrame, keys: list[str]) -> dict[str, int]:
    return {k: int(np.isfinite(df.loc[df["cfg"] == k, "oos_ssvi"].to_numpy(dtype=float)).sum()) for k in keys}


def survivors(df: pd.DataFrame, keys: list[str]) -> list[str]:
    """Cfgs whose n_scored is at least SCORED_MIN_FRAC of the best cfg's (none if nothing scored)."""
    n = n_scored(df, keys)
    top = max(n.values(), default=0)
    return [k for k in keys if top > 0 and n[k] >= SCORED_MIN_FRAC * top]


def select_cfg(df: pd.DataFrame, keys: list[str]) -> tuple[str, pd.Series, list[str]]:
    """(chosen cfg or "", medians over the survivors' common hours (NaN for excluded cfgs), survivors)."""
    keep = survivors(df, keys)
    med = _medians(df, keep).reindex(keys)
    return (med.idxmin() if med.notna().any() else ""), med, keep


def stage_select(plan: Plan) -> None:
    cfgs = snapshot.candidates()
    keys = [cfg_key(c) for c in cfgs]
    rows = _pmap(plan, _select_worker, [(plan.currency, at, cfgs, plan.cache) for at in plan.select_hours], "select")
    df = pd.DataFrame([r for rs in rows for r in rs]).sort_values(["at", "cfg"]).reset_index(drop=True)
    _write_csv(plan, "selection_hourly.csv", df)
    period = df["at"].dt.tz_localize(None).dt.to_period(plan.origin_freq)
    df = df.assign(period=period)
    origins = []
    pers = sorted(df["period"].unique())
    for p in pers[1:]:
        train = df[df["period"] < p]
        test = df[df["period"] == p]
        pick, med_train, keep = select_cfg(train, keys)
        test_keep = survivors(test, keys)
        med_test = _medians(test, test_keep)
        origins.append({"origin": str(p), "n_train_hours": train["at"].nunique(), "n_test_hours": test["at"].nunique(),
                        "n_train_common_hours": len(_common(train, keep)),
                        "excluded_train": ";".join(k for k in keys if k not in keep),
                        "chosen_cfg": pick, "train_median": med_train.get(pick, float("nan")) if pick else float("nan"),
                        "test_median_chosen": (float(_common(test, [pick])[pick].median())
                                               if pick and len(_common(test, [pick])) else float("nan")),
                        "test_best_cfg": med_test.idxmin() if med_test.notna().any() else "",
                        "test_median_best": float(med_test.min()) if med_test.notna().any() else float("nan")})
    _write_csv(plan, "selection_origins.csv", pd.DataFrame(origins, columns=[
        "origin", "n_train_hours", "n_test_hours", "n_train_common_hours", "excluded_train", "chosen_cfg",
        "train_median", "test_median_chosen", "test_best_cfg", "test_median_best"]))
    best, med, keep = select_cfg(df, keys)
    if not best:
        raise RuntimeError("selection: no hour where every surviving candidate scored; cannot choose a SnapshotCfg")
    nsc = n_scored(df, keys)
    n_common = len(_common(df, keep))
    summ = []
    for c, k in zip(cfgs, keys, strict=True):
        d = df[df["cfg"] == k]
        summ.append({"cfg": k, "window_h": c.window_h, "weight_cap": c.weight_cap,
                     "direction_aware": c.direction_aware, "median_oos_common": float(med[k]),
                     "median_oos_own": _med(d["oos_ssvi"]), "mean_oos_own": _mean(d["oos_ssvi"]),
                     "n_scored": nsc[k], "n_scored_frac_of_best": nsc[k] / max(nsc.values()), "n_hours": len(d),
                     "usable_share": float(d["usable"].astype(bool).mean()) if len(d) else float("nan"),
                     "excluded": k not in keep, "n_common_hours": n_common, "exclusion_rule": EXCLUSION_RULE,
                     "chosen": k == best})
    _write_csv(plan, "selection_summary.csv", pd.DataFrame(summ))
    log(plan, f"chosen SnapshotCfg: {best}")


def chosen_cfg(plan: Plan) -> SnapshotCfg:
    s = _read_csv(plan, "selection_summary.csv")
    r = s[s["chosen"].astype(bool)].iloc[0]
    return SnapshotCfg(int(r["window_h"]), float(r["weight_cap"]), bool(r["direction_aware"]))


# ---------------------------------------------------------------------------------------------------- models


def _wgrid(snap, e) -> np.ndarray:
    half = snapshot.K_SD * snap.atm_vol[e] * math.sqrt(snap.T[e])
    return np.linspace(-half, half, K_GRID_N)


def _w_parts(snap, model: str, e, k: np.ndarray):
    """(w, w', w'') of ``model`` on grid k for expiry e; SABR derivatives by finite differences."""
    T = snap.T[e]
    f = snap.fits[model]
    if model == "ssvi":
        return f.w(k, T), f.dw(k, T), f.d2w(k, T)
    if model == "svi":
        p = f[e]
        return p.w(k), p.w1(k), p.w2(k)
    if model == "spline":
        s = f[e]
        return s(k), s.derivative(1)(k), s.derivative(2)(k)
    w = snapshot.model_iv(snap, "sabr", e, k) ** 2 * T
    w1 = np.gradient(w, k)
    return w, w1, np.gradient(w1, k)


def _fitted(snap, model: str) -> list:
    if model == "ssvi":
        return list(snap.T)
    return [e for e in snap.T if e in snap.fits[model]]


def _violations(snap, model: str) -> dict:
    """Butterfly points (Durrleman g < G_TOL, or non-finite) and calendar points (adjacent fitted expiries, on the
    shorter expiry's grid) with their grid sizes."""
    exps = sorted(_fitted(snap, model), key=lambda e: snap.T[e])
    bf = bf_n = cal = cal_n = 0
    with np.errstate(all="ignore"):
        for e in exps:
            k = _wgrid(snap, e)
            w, w1, w2 = (np.asarray(x, dtype=float) for x in _w_parts(snap, model, e, k))
            g = svi.durrleman_g(k, w, w1, w2)
            bf += int(np.sum(~(g >= svi.G_TOL)))
            bf_n += k.size
        for e1, e2 in zip(exps[:-1], exps[1:], strict=True):
            k = _wgrid(snap, e1)
            a = np.asarray(_w_parts(snap, model, e1, k)[0], dtype=float)
            b = np.asarray(_w_parts(snap, model, e2, k)[0], dtype=float)
            cal += int(np.sum(~(b >= a - svi.CAL_TOL)))
            cal_n += k.size
    return {"butterfly_pts": bf, "butterfly_grid": bf_n, "calendar_pts": cal, "calendar_grid": cal_n}


def _models_worker(args):
    cur, at, cfg, cache = args
    nxt = at + HOUR
    inp, err = curve_inputs(at, cur)
    cov = {"at": at}
    if inp is None:
        return [], {**cov, "usable": False, "error": err}
    inp_n, _ = curve_inputs(nxt, cur)
    trades = store.load_trades(cur, at - HOUR * cfg.window_h, nxt)
    perp = snapshot.load_perp(cur, at - HOUR * (cfg.window_h + 1), nxt)
    now = _window_trades(trades, at - HOUR * cfg.window_h, at)
    snap = snapshot.build(at, now, make_curve(at, inp), cfg, day_proxy(cur, at, cache), perp=perp)
    c = snap.coverage
    cov.update(_cov_row(snap), error="", dropped=json.dumps(dict(c["dropped"])),
               expiry_reasons=json.dumps(dict(Counter(c["expiry_reasons"].values()))),
               fit_failures=json.dumps({m: len(v) for m, v in c["fit_failures"].items()}))
    if not snap.fits:
        return [], cov
    oos = (snapshot.score_oos(snap, _window_trades(trades, at, nxt), make_curve(nxt, inp_n), perp=perp, at_next=nxt)
           if inp_n is not None else {})
    mark = snapshot.mark_iv_rmse(snap, now, perp=perp)
    rows = []
    for m in snapshot.MODELS:
        if m not in snap.fits:
            rows.append({"at": at, "model": m, "fitted_expiries": 0, "kept_expiries": len(snap.T)})
            continue
        rows.append({"at": at, "model": m, "fitted_expiries": len(_fitted(snap, m)), "kept_expiries": len(snap.T),
                     "oos_rmse": oos.get(m, float("nan")), "mark_rmse": mark.get(m, float("nan")),
                     **_violations(snap, m)})
    return rows, cov


def stage_models(plan: Plan) -> None:
    cfg = chosen_cfg(plan)
    res = _pmap(plan, _models_worker, [(plan.currency, at, cfg, plan.cache) for at in plan.model_hours], "models")
    cols = ["at", "model", "fitted_expiries", "kept_expiries", "oos_rmse", "mark_rmse", "butterfly_pts",
            "butterfly_grid", "calendar_pts", "calendar_grid"]
    df = pd.DataFrame([r for rs, _ in res for r in rs], columns=cols)
    df = df.sort_values(["at", "model"]).reset_index(drop=True)
    _write_csv(plan, "models_hourly.csv", df)
    cov = pd.DataFrame([c for _, c in res]).sort_values("at").reset_index(drop=True)
    _write_csv(plan, "coverage_0800.csv", cov)
    n_hours = len(plan.model_hours)
    summ = []
    for m in snapshot.MODELS:
        d = df[df["model"] == m]
        fit = d[d["fitted_expiries"] > 0]
        summ.append({"model": m, "cfg": cfg_key(cfg), "n_hours": n_hours, "hours_fitted": len(fit),
                     "hour_fit_share": len(fit) / n_hours if n_hours else float("nan"),
                     "expiry_fit_share": (d["fitted_expiries"].sum() / d["kept_expiries"].sum()
                                          if d["kept_expiries"].sum() else float("nan")),
                     "median_oos_rmse": _med(fit["oos_rmse"]), "mean_oos_rmse": _mean(fit["oos_rmse"]),
                     "median_mark_rmse": _med(fit["mark_rmse"]), "mean_mark_rmse": _mean(fit["mark_rmse"]),
                     "butterfly_rate": (fit["butterfly_pts"].sum() / fit["butterfly_grid"].sum()
                                        if fit["butterfly_grid"].sum() else float("nan")),
                     "calendar_rate": (fit["calendar_pts"].sum() / fit["calendar_grid"].sum()
                                       if fit["calendar_grid"].sum() else float("nan")),
                     "hours_usable_share": float(cov["usable"].astype(bool).mean()) if len(cov) else float("nan")})
    _write_csv(plan, "models_summary.csv", pd.DataFrame(summ))


# ---------------------------------------------------------------------------------------------------- fwdsens


def stage_fwdsens(plan: Plan) -> None:
    cfg = chosen_cfg(plan)
    frames = []
    for at in plan.fwdsens_hours:
        inp, err = curve_inputs(at, plan.currency)
        if inp is None:
            log(plan, f"fwdsens {at}: no curve ({err})")
            continue
        trades = store.load_trades(plan.currency, at - HOUR * cfg.window_h, at)
        if trades.empty:
            continue
        perp = snapshot.load_perp(plan.currency, at - HOUR * (cfg.window_h + 1), at)
        t = snapshot.forward_sensitivity(at, trades, cfg, curve=make_curve(at, inp),
                                         proxy=day_proxy(plan.currency, at, plan.cache), perp=perp)
        if len(t):
            frames.append(t.assign(at=at))
    cols = ["at", "expiry", "T_days", "m_lo", "m_hi", "n", "iv_per_pct", "ssvi_per_pct"]
    df = pd.concat(frames, ignore_index=True)[cols] if frames else pd.DataFrame(columns=cols)
    _write_csv(plan, "forward_sensitivity.csv", df)


# ---------------------------------------------------------------------------------------------------- snapshots


def _hourly_dir(cache: Path, cfg: SnapshotCfg) -> Path:
    return cache / f"hourly_{cfg_key(cfg)}"


def _snapshot_worker(args) -> dict:
    cur, at, cfg, cache = args
    f = _hourly_dir(cache, cfg) / f"{_stamp(at)}.pkl"
    if f.exists():
        d = pickle.loads(f.read_bytes())
    else:
        inp, err = curve_inputs(at, cur)
        if inp is None:
            snap = snapshot.Snapshot(at=at, coverage={"usable": False})
        else:
            trades = store.load_trades(cur, at - HOUR * cfg.window_h, at)
            perp = snapshot.load_perp(cur, at - HOUR * (cfg.window_h + 1), at)
            snap = snapshot.build(at, trades, make_curve(at, inp), cfg, day_proxy(cur, at, cache), models=("ssvi",),
                                  perp=perp)
            if len(snap.prints):
                snap.prints = snap.prints[["expiry", "strike"]].drop_duplicates().reset_index(drop=True)
        d = {"snap": snap, "curve_inputs": inp, "curve_err": err}
        _dump(f, d)
    return {"at": at, "curve_ok": d["curve_inputs"] is not None, **_cov_row(d["snap"]),
            "ssvi": "ssvi" in d["snap"].fits, "error": d["curve_err"]}


def stage_snapshots(plan: Plan) -> None:
    cfg = chosen_cfg(plan)
    stamp_hourly_cfg(plan, cfg)
    rows = _pmap(plan, _snapshot_worker, [(plan.currency, at, cfg, plan.cache) for at in plan.snapshot_hours],
                 "snapshots")
    df = pd.DataFrame(rows).sort_values("at").reset_index(drop=True)
    _write_csv(plan, "snapshots_hourly.csv", df.assign(cfg=cfg_key(cfg)))


def require_hourly(plan: Plan, cfg: SnapshotCfg, vrp: bool = False) -> None:
    """Refuse unless snapshots_hourly.csv (and with ``vrp`` vrp.csv) exist and were built with ``cfg``, and the hourly
    cache manifest records the same cfg."""
    key = cfg_key(cfg)
    for name in ("snapshots_hourly.csv", "vrp.csv") if vrp else ("snapshots_hourly.csv",):
        p = plan.out / name
        if not p.exists():
            raise RuntimeError(f"{p} missing: run the {'snapshots' if 'snap' in name else 'var30'} stage first")
        got = set(pd.read_csv(p, usecols=["cfg"])["cfg"].astype(str))
        if got - {key}:
            raise RuntimeError(f"{p} was built with cfg {sorted(got)}, but the chosen cfg is {key}; rerun with --force")
    rec = _manifest(plan).get("hourly_cfg")
    if rec != key:
        raise RuntimeError(f"hourly cache {plan.cache} holds cfg {rec}, chosen is {key}: rerun the snapshots stage "
                           "(after --clear-cache if the cfg changed)")


class HourCache:
    """``snapshots(t)`` / ``curves(t)`` for ``straddle.run`` from the hourly pickles. An hour not in the cache has no
    fit (the straddle holds the previous IV) and no curve (ValueError: the previous F/S ratio is held)."""

    def __init__(self, cache: Path, cfg: SnapshotCfg):
        self.dir = _hourly_dir(cache, cfg)
        self.memo: dict = {}

    def _get(self, t):
        t = pd.Timestamp(t)
        if t not in self.memo:
            f = self.dir / f"{_stamp(t)}.pkl"
            self.memo[t] = pickle.loads(f.read_bytes()) if f.exists() else None
        return self.memo[t]

    def snapshots(self, t):
        d = self._get(t)
        return d["snap"] if d is not None else snapshot.Snapshot(at=pd.Timestamp(t))

    def curves(self, t):
        d = self._get(t)
        if d is None or d["curve_inputs"] is None:
            raise ValueError(f"no cached forward curve at {t}")
        return make_curve(pd.Timestamp(t), d["curve_inputs"])


# ---------------------------------------------------------------------------------------------------- var30


def _var30_worker(args) -> dict:
    cur, at, cfg, cache = args
    hc = HourCache(cache, cfg)
    d = hc._get(at)
    row = {"at": at, "var30": float("nan"), "reason": ""}
    if d is None:
        row["reason"] = "no_snapshot"
    else:
        snap = d["snap"]
        det = mfiv.var30_detail(snap, at)
        if det is None:
            row["reason"] = snap.coverage.get("var30", "no_ssvi")
        else:
            by_T = {T: e for e, T in snap.T.items()}
            row.update(det, src1=snap.forward_source.get(by_T.get(det["T1"]), ""),
                       src2=snap.forward_source.get(by_T.get(det["T2"]), ""))
    row["rv"] = realized.rv(f"{cur}_USDC", at, at + DAY * RV_DAYS)
    row["vrp"] = row["var30"] - row["rv"]
    if not row["reason"] and not np.isfinite(row["rv"]):
        row["reason"] = "rv_nan"
    return row


def _dvol_at(plan: Plan) -> pd.Series:
    """DVOL at each start: the open of the hourly bar starting at the start (else the previous bar's close)."""
    lo, hi = min(plan.starts) - HOUR, max(plan.starts)
    dv = store.load_dvol(plan.currency, lo, hi)
    out = {}
    if dv.empty:
        return pd.Series(float("nan"), index=plan.starts)
    by = dv.drop_duplicates("timestamp").set_index("timestamp")
    for s in plan.starts:
        v = float("nan")
        if _ms(s) in by.index:
            v = float(by.at[_ms(s), "open"])
        elif _ms(s - HOUR) in by.index:
            v = float(by.at[_ms(s - HOUR), "close"])
        out[s] = v
    return pd.Series(out)


def stage_var30(plan: Plan) -> None:
    cfg = chosen_cfg(plan)
    require_hourly(plan, cfg)
    rows = _pmap(plan, _var30_worker, [(plan.currency, at, cfg, plan.cache) for at in plan.starts], "var30")
    cols = ["at", "var30", "var30_3sd", "var30_5sd", "beyond_share", "T1", "T2", "src1", "src2", "dvol", "gap",
            "rv", "vrp", "reason", "cfg"]
    df = pd.DataFrame(rows).sort_values("at").reset_index(drop=True).assign(cfg=cfg_key(cfg))
    dv = _dvol_at(plan)
    df["dvol"] = df["at"].map(dv)
    ok = np.isfinite(df["var30"]) & (df["var30"] >= 0)
    gap = mfiv.dvol_gap(df.loc[ok].set_index("at")["var30"], df.loc[ok].set_index("at")["dvol"])
    df["gap"] = df["at"].map(gap)
    _write_csv(plan, "vrp.csv", df.reindex(columns=cols))


# ---------------------------------------------------------------------------------------------------- gate


def stage_gate(plan: Plan) -> int:
    v = _read_csv(plan, "vrp.csv")
    v["at"] = _ts(v["at"])
    gap = _finite(v["gap"])
    med_abs = float(np.median(np.abs(gap))) if gap.size else float("nan")
    ok = bool(np.isfinite(med_abs) and med_abs <= DVOL_GATE)
    _write_csv(plan, "dvol_gate.csv", pd.DataFrame([{
        "n_gap": int(gap.size), "median_abs_gap": med_abs, "median_gap": _med(gap), "threshold": DVOL_GATE,
        "pass": ok}]))
    if ok:
        log(plan, f"DVOL gate passed: median |gap| = {med_abs:.2f} vol points")
        return 0
    _write_investigation(plan, v, med_abs)
    log(plan, f"DVOL gate FAILED: median |gap| = {med_abs} > {DVOL_GATE}; wrote dvol_investigation.md; stopping")
    return EXIT_GATE


def _write_investigation(plan: Plan, v: pd.DataFrame, med_abs: float) -> None:
    v = v.assign(month=v["at"].dt.strftime("%Y-%m"), abs_gap=v["gap"].abs())
    by = v.groupby("month").agg(n_starts=("at", "size"), n_gap=("gap", "count"), median_gap=("gap", "median"),
                                median_abs_gap=("abs_gap", "median"), median_var30_vol=("var30", "median"),
                                median_dvol=("dvol", "median"), median_beyond=("beyond_share", "median"))
    by["median_var30_vol"] = 100 * np.sqrt(by["median_var30_vol"].clip(lower=0))
    src = pd.concat([v[["month", "src1"]].rename(columns={"src1": "src"}),
                     v[["month", "src2"]].rename(columns={"src2": "src"})]).dropna()
    mix = src.groupby(["month", "src"]).size().unstack(fill_value=0)
    reasons = v["reason"].astype("string").fillna("ok").replace("", "ok").value_counts()
    sens = {k: _med(100 * np.sqrt(v[k].clip(lower=0))) for k in ("var30_3sd", "var30", "var30_5sd")}
    lines = [
        f"# DVOL investigation ({plan.currency}, design period)", "",
        f"The median |100 sqrt(var30) - DVOL| over design starts is **{med_abs:.2f} vol points**, above the "
        f"pre-registered {DVOL_GATE:g}-point threshold. The run stopped before the hedge, power and inference stages. "
        "Review before continuing.", "",
        f"Coverage: {int(np.isfinite(v['var30']).sum())} of {len(v)} starts have var30.", "",
        "## Gap by month (vol points)", "", by.round(3).to_markdown() if _has_tabulate() else by.round(3).to_string(),
        "", "## Forward-source mix of the bracketing expiries (T1, T2)", "",
        mix.to_markdown() if _has_tabulate() else mix.to_string(), "",
        "## Missing-day reasons", "", reasons.to_string(), "",
        "## Grid-width sensitivity (median vol, +-3 / +-4 / +-5 sd)", "",
        ", ".join(f"{k}: {x:.2f}" for k, x in sens.items()), ""]
    plan.out.mkdir(parents=True, exist_ok=True)
    (plan.out / "dvol_investigation.md").write_text("\n".join(lines))


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
    except ImportError:
        return False
    return True


# ---------------------------------------------------------------------------------------------------- straddles


def _funding_paid(cur: str, at, expiry, path: list, memo: dict) -> tuple[float, int]:
    """Sum over hours of perp USD face held x interest_1h of the hour's end (positive: the hedge pays), and the count
    of hours with no funding record."""
    if expiry not in memo:
        f = store.load_funding(cur, at, expiry, outcome_end=expiry)
        memo[expiry] = (dict(zip(f["timestamp"].astype("int64"), f["interest_1h"].astype(float), strict=True))
                        if len(f) else {})
    rates = memo[expiry]
    hours = pd.date_range(at, expiry, freq="h")
    paid, miss = 0.0, 0
    for i, q in enumerate(path):
        r = rates.get(_ms(hours[i + 1]))
        if r is None or not np.isfinite(r):
            miss += 1
            continue
        paid += q * r
    return paid, miss


def _straddle_worker(args) -> list[dict]:
    """All runs (rule, mult, ticks) of one start, sharing one in-process hourly cache."""
    cur, at, cfg, cache, runs = args
    hc = HourCache(cache, cfg)
    proxy = day_proxy(cur, at, cache)
    fund_memo: dict = {}
    mvrp: dict = {}
    rows = []
    for rule, mult, ticks in runs:
        base = {"at": at, "rule_kind": rule.kind, "rule_value": rule.value, "mult": mult, "ticks": ticks}
        if mult != 0 and proxy is None:
            rows.append({**base, "status": "missing", "reason": "no_proxy"})
            continue
        try:
            r = straddle.run(at, rule, mult, hc.snapshots, hc.curves, proxy, currency=cur, ticks=ticks)
        except ValueError as e:
            rows.append({**base, "status": "missing", "reason": f"error: {e}"})
            continue
        if isinstance(r, straddle.Missing):
            rows.append({**base, "status": "missing", "reason": r.reason})
            continue
        if r.expiry not in mvrp:
            try:
                mvrp[r.expiry] = straddle.matched_vrp(at, r.expiry, hc.snapshots(at), currency=cur)
            except (ValueError, KeyError):
                mvrp[r.expiry] = float("nan")
        paid, miss = _funding_paid(cur, at, r.expiry, r.perp_path, fund_memo)
        rows.append({**base, "status": "ok", "reason": "", "expiry": r.expiry, "T_days": r.entry.T * 365,
                     "strike": r.strike, "F": r.entry.F, "premium_usd": r.premium_usd, "pnl_usd": r.pnl_usd,
                     "pnl_norm": r.pnl_norm, "fees": r.fees, "slippage": r.slippage, "spread_usd": r.spread_usd,
                     "basis_usd": r.basis_usd, **{f"attr_{k}": v for k, v in r.attribution.items()},
                     "n_hedges": r.n_hedges, "hours": r.hours, "stale_iv_hours": r.stale_iv_hours,
                     "stale_curve_hours": r.stale_curve_hours, "perp_missing_hours": r.perp_missing_hours,
                     "nearest_trade_gap": r.entry.nearest_trade_gap, "delivery_price": r.delivery_price,
                     "funding_paid_usd": paid, "funding_pnl_norm": -paid / r.premium_usd,
                     "funding_missing_hours": miss, "matched_vrp": mvrp[r.expiry]})
    return rows


def _run_straddles(plan: Plan, runs: list, label: str) -> pd.DataFrame:
    cfg = chosen_cfg(plan)
    require_hourly(plan, cfg, vrp=True)
    res = _pmap(plan, _straddle_worker, [(plan.currency, at, cfg, plan.cache, runs) for at in plan.starts], label)
    df = pd.DataFrame([r for rs in res for r in rs])
    return df.sort_values(["at", "rule_kind", "rule_value", "mult", "ticks"]).reset_index(drop=True)


def _rule_summary(df: pd.DataFrame) -> dict:
    ok = df[df["status"] == "ok"]
    return {"n": len(ok), "n_missing": int((df["status"] != "ok").sum()), "median_pnl_norm": _med(ok.get("pnl_norm")),
            "mean_pnl_norm": _mean(ok.get("pnl_norm")), "sd_pnl_norm": _sd(ok.get("pnl_norm")),
            "mean_fees": _mean(ok.get("fees")), "mean_slippage": _mean(ok.get("slippage")),
            "mean_spread_usd": _mean(ok.get("spread_usd")), "mean_n_hedges": _mean(ok.get("n_hedges"))}


def stage_hedge(plan: Plan) -> None:
    rules = straddle.hedge_rules()
    df = _run_straddles(plan, [(r, 1.0, 1) for r in rules], "hedge")
    _write_csv(plan, "straddles_hedge.csv", df)
    s, keep, common = rank_rules(df, rules)
    if not common:
        log(plan, f"hedge: EMPTY common start set (surviving rules {keep}); no rule chosen")
    _write_csv(plan, "hedge_rules.csv", s)


def rank_rules(df: pd.DataFrame, rules: list) -> tuple[pd.DataFrame, list, set]:
    """(summary, surviving rules, common starts). Rules that completed on < HEDGE_MIN_FRAC of the best rule's starts
    are excluded; the survivors are ranked by median pnl_norm on the starts where all of them completed."""
    sel = {r: df[(df["rule_kind"] == r.kind) & (df["rule_value"] == r.value)] for r in rules}
    ok = {r: set(_ts(d.loc[d["status"] == "ok", "at"])) if len(d) else set() for r, d in sel.items()}
    top = max((len(v) for v in ok.values()), default=0)
    keep = [r for r in rules if top > 0 and len(ok[r]) >= HEDGE_MIN_FRAC * top]
    common = set.intersection(*(ok[r] for r in keep)) if keep else set()
    summ = []
    for r, d in sel.items():
        c = d[(d["status"] == "ok") & _ts(d["at"]).isin(common)] if len(d) and r in keep else d.iloc[0:0]
        summ.append({"rule_kind": r.kind, "rule_value": r.value, **_rule_summary(d), "excluded": r not in keep,
                     "n_common": len(common), "median_pnl_norm_common": _med(c.get("pnl_norm")),
                     "mean_pnl_norm_common": _mean(c.get("pnl_norm")),
                     "exclusion_rule": "a rule is excluded if it completed on < 95% as many starts as the best rule; "
                                       "survivors are ranked by median pnl_norm on starts where all of them completed"})
    s = pd.DataFrame(summ)
    s["chosen"] = False
    if s["median_pnl_norm_common"].notna().any():
        s.loc[s["median_pnl_norm_common"].idxmax(), "chosen"] = True
    return s, keep, common


def chosen_rule(plan: Plan) -> straddle.HedgeRule | None:
    s = _read_csv(plan, "hedge_rules.csv")
    c = s[s["chosen"].astype(bool)]
    if c.empty:
        return None
    r = c.iloc[0]
    return straddle.HedgeRule(r["rule_kind"], int(r["rule_value"]) if r["rule_kind"] == "interval"
                              else float(r["rule_value"]))


def _chosen_rows(df: pd.DataFrame, rule) -> pd.DataFrame:
    if rule is None or df.empty:
        return df.iloc[0:0]
    return df[(df["rule_kind"] == rule.kind) & np.isclose(df["rule_value"].astype(float), float(rule.value))]


def stage_costs(plan: Plan) -> None:
    require_hourly(plan, chosen_cfg(plan), vrp=True)
    rule = chosen_rule(plan)
    variants = [(0.0, 1), (2.0, 1), (1.0, 5)]
    if rule is None:
        df = pd.DataFrame(columns=["at", "rule_kind", "rule_value", "mult", "ticks", "status", "reason"])
    else:
        df = _run_straddles(plan, [(rule, m, t) for m, t in variants], "costs")
    _write_csv(plan, "straddles_costs.csv", df)
    base = _chosen_rows(_read_csv(plan, "straddles_hedge.csv"), rule)
    summ = []
    for m, t in [(1.0, 1), *variants]:
        d = base if (m, t) == (1.0, 1) else df[(df["mult"] == m) & (df["ticks"] == t)] if len(df) else df
        summ.append({"rule_kind": getattr(rule, "kind", ""), "rule_value": getattr(rule, "value", float("nan")),
                     "mult": m, "ticks": t, **_rule_summary(d)})
    _write_csv(plan, "costs_summary.csv", pd.DataFrame(summ).sort_values(["ticks", "mult"]).reset_index(drop=True))


# ---------------------------------------------------------------------------------------------------- power / inference


def n_holdout() -> int:
    """Holdout start days, HOLDOUT_START..HOLDOUT_LAST_START inclusive, from ``periods`` (no data read)."""
    return len(pd.date_range(periods.HOLDOUT_START, periods.HOLDOUT_LAST_START, freq="D"))


def _safe(fn, x, *a, **k) -> float:
    """fn on the finite values of x; NaN with fewer than 3 or a degenerate series."""
    v = _finite(x)
    if v.size < 3 or np.ptp(v) == 0:
        return float("nan")
    with np.errstate(all="ignore"):
        return float(fn(v, *a, **k))


def _series(plan: Plan) -> dict[str, tuple[pd.Series, float]]:
    """endpoint -> (daily design series indexed by start, delta)."""
    v = _read_csv(plan, "vrp.csv")
    v["at"] = _ts(v["at"])
    vrp = v.set_index("at")["vrp"].reindex(plan.starts)
    delta_vrp = DELTA_FRAC * _mean(v["var30"])
    h = _chosen_rows(_read_csv(plan, "straddles_hedge.csv"), chosen_rule(plan))
    if len(h):
        h = h.assign(at=_ts(h["at"]))
        pn = h.set_index("at")["pnl_norm"].reindex(plan.starts) if "pnl_norm" in h else pd.Series(
            float("nan"), index=plan.starts)
    else:
        pn = pd.Series(float("nan"), index=plan.starts)
    return {"vrp": (vrp, delta_vrp), "straddle": (pn, DELTA_STRADDLE)}


def stage_power(plan: Plan) -> None:
    require_hourly(plan, chosen_cfg(plan), vrp=True)
    nh = n_holdout()
    rows = []
    v = _read_csv(plan, "vrp.csv")
    for name, (x, delta) in _series(plan).items():
        m = _safe(stats.mde, x, nh)
        rows.append({"endpoint": name, "delta": delta, "mde": m, "n_holdout": nh, "n_design": int(_finite(x).size),
                     "design_mean": _mean(x), "design_mean_var30": _mean(v["var30"]) if name == "vrp" else float("nan"),
                     "mde_le_delta": bool(m <= delta) if np.isfinite(m) and np.isfinite(delta) else None,
                     "if_lower_le_0": ("no_evidence" if m <= delta else "underpowered")
                     if np.isfinite(m) and np.isfinite(delta) else "undefined"})
    _write_csv(plan, "power.csv", pd.DataFrame(rows))


def lag1(x: pd.Series) -> float:
    """Lag-1 autocorrelation over consecutive days where both values exist; NaN with fewer than 3 pairs."""
    a = np.asarray(x, dtype=float)
    p, q = a[:-1], a[1:]
    m = np.isfinite(p) & np.isfinite(q)
    if m.sum() < 3 or np.std(p[m]) == 0 or np.std(q[m]) == 0:
        return float("nan")
    return float(np.corrcoef(p[m], q[m])[0, 1])


def _mean_sample_lag1(phi: float, e: np.ndarray, overlap: int) -> float:
    """Mean over rows of the sample lag-1 autocorrelation (the ``lag1`` estimator) of the ``overlap``-day rolling mean
    of a daily AR(1)(phi), each row driven by its innovations in ``e`` after PHI_CAL_BURN burn-in days."""
    z = lfilter([1.0], [1.0, -phi], e, axis=1)[:, PHI_CAL_BURN:]
    c = np.cumsum(np.pad(z, ((0, 0), (1, 0))), axis=1)
    m = (c[:, overlap:] - c[:, :-overlap]) / overlap
    p, q = m[:, :-1], m[:, 1:]
    p = p - p.mean(axis=1, keepdims=True)
    q = q - q.mean(axis=1, keepdims=True)
    r = (p * q).sum(axis=1) / np.sqrt((p * p).sum(axis=1) * (q * q).sum(axis=1))
    return float(r.mean())


def calibrate_phi(target: float, n: int, overlap: int = 30, paths: int = PHI_CAL_PATHS,
                  seed: int = 0) -> tuple[float, float]:
    """(phi, achieved): the daily AR(1) phi in [0, 0.99] whose ``overlap``-day rolling mean, observed for ``n`` days,
    has MEAN SAMPLE lag-1 autocorrelation ``target`` (the design statistic is a sample lag-1 at that n, biased below
    the population value). Bisection over ``paths`` seeded paths of length n + overlap - 1 with common innovations
    across phi, so the map is monotone. A target at or below the phi = 0 value, or a NaN target, gives 0; one at or
    above the phi = 0.99 value gives 0.99."""
    e = np.random.default_rng(seed).standard_normal((paths, PHI_CAL_BURN + n + overlap - 1))
    lo, hi = 0.0, 0.99
    f_lo, f_hi = _mean_sample_lag1(lo, e, overlap), _mean_sample_lag1(hi, e, overlap)
    if not np.isfinite(target) or target <= f_lo:
        return lo, f_lo
    if target >= f_hi:
        return hi, f_hi
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if _mean_sample_lag1(mid, e, overlap) < target:
            lo = mid
        else:
            hi = mid
    phi = 0.5 * (lo + hi)
    return phi, _mean_sample_lag1(phi, e, overlap)


def stage_inference(plan: Plan) -> None:
    ser = _series(plan)
    vrp = ser["vrp"][0]
    phi_raw = lag1(vrp)
    n = int(_finite(vrp).size)
    phi_cal, phi_cal_lag1 = calibrate_phi(phi_raw, n) if n >= 3 else (0.0, float("nan"))
    phi_ar1 = float(np.clip(phi_raw, -0.99, 0.99)) if np.isfinite(phi_raw) else 0.0
    if n >= 3:
        cov30 = stats.coverage_sim(phi_cal, n=n, n_sims=plan.n_sims, overlap=30, n_boot=plan.n_boot)
        cov1 = stats.coverage_sim(phi_ar1, n=n, n_sims=plan.n_sims, overlap=None, n_boot=plan.n_boot)
    else:
        cov30 = cov1 = float("nan")
    switch = not (np.isfinite(cov30) and cov30 >= COVERAGE_MIN)
    method = "nonoverlap_t_lower" if switch else "stationary_bootstrap_lower"
    log(plan, f"inference: lag1={phi_raw:.3f} calibrated phi={phi_cal:.4f} n={n} coverage overlap30={cov30} "
              f"ar1(raw)={cov1} -> {method}")
    power = _read_csv(plan, "power.csv").set_index("endpoint")
    rows = []
    for name, (x, delta) in ser.items():
        boot = _safe(stats.stationary_bootstrap_lower, x)
        with np.errstate(all="ignore"):
            tlo = float(stats.nonoverlap_t_lower(x.to_numpy(dtype=float)))  # calendar-aligned: NaN on missing days
        lower = tlo if switch else boot
        mde = float(power.at[name, "mde"]) if name in power.index else float("nan")
        try:
            dec = stats.decide(lower, mde, delta)
        except ValueError:
            dec = "undefined"
        rows.append({"endpoint": name, "label": "in-sample (design)", "lag1_vrp": phi_raw,
                     "phi_calibrated_overlap30": phi_cal, "sim_mean_sample_lag1_at_calibrated": phi_cal_lag1,
                     "phi_ar1_reference": phi_ar1, "lag1_endpoint": lag1(x), "n": int(_finite(x).size),
                     "n_sims": plan.n_sims, "coverage_overlap30": cov30, "coverage_ar1_raw_lag1": cov1,
                     "coverage_threshold": COVERAGE_MIN,
                     "primary_method": method, "mean": _mean(x), "median": _med(x), "hac_t": _safe(stats.hac_t, x),
                     "boot_lower": boot, "nonoverlap_t_lower": tlo, "primary_lower": lower, "mde": mde,
                     "delta": delta, "decision_in_sample": dec})
    _write_csv(plan, "inference.csv", pd.DataFrame(rows))


# ---------------------------------------------------------------------------------------------------- descriptive


def stage_terciles(plan: Plan) -> None:
    v = _read_csv(plan, "vrp.csv")
    v["at"] = _ts(v["at"])
    dv = _finite(v["dvol"])
    lo, hi = (np.quantile(dv, [1 / 3, 2 / 3]) if dv.size else (float("nan"), float("nan")))
    pn = _series(plan)["straddle"][0]
    v["pnl_norm"] = v["at"].map(pn)
    v["tercile"] = np.select([v["dvol"] <= lo, v["dvol"] <= hi, v["dvol"] > hi], ["low", "mid", "high"], "none")
    rows = []
    for t, (a, b) in zip(("low", "mid", "high"), ((-np.inf, lo), (lo, hi), (hi, np.inf)), strict=True):
        d = v[v["tercile"] == t]
        rows.append({"tercile": t, "dvol_lo": a, "dvol_hi": b, "cut_low_mid": lo, "cut_mid_high": hi,
                     "n_days": len(d), "vrp_n": int(_finite(d["vrp"]).size), "vrp_mean": _mean(d["vrp"]),
                     "vrp_median": _med(d["vrp"]), "straddle_n": int(_finite(d["pnl_norm"]).size),
                     "straddle_pnl_norm_mean": _mean(d["pnl_norm"]), "straddle_pnl_norm_median": _med(d["pnl_norm"])})
    _write_csv(plan, "dvol_terciles.csv", pd.DataFrame(rows))


def stage_har(plan: Plan) -> None:
    first = min(plan.starts).normalize() - HAR_LOOKBACK
    last = max(plan.starts).normalize()  # days strictly before the last start's date are complete by its 08:00
    inst = f"{plan.currency}_USDC"
    candles = store.load_candles(inst, first - realized.BAR, last)
    days = list(pd.date_range(first, last - DAY, freq="D"))
    drv = realized.daily_rv(candles, days, inst) if len(candles) else pd.Series(float("nan"), index=days)
    drv.index = pd.DatetimeIndex(drv.index)
    v = _read_csv(plan, "vrp.csv")
    v["at"] = _ts(v["at"])
    v = v.set_index("at")
    rows = []
    for s in plan.starts:
        hist = drv[drv.index < s.normalize()]
        hist = hist.loc[hist.first_valid_index():] if hist.notna().any() else hist.iloc[0:0]
        row = {"at": s, "har_forecast": float("nan"), "reason": ""}
        try:
            row["har_forecast"] = realized.har_forecast(realized.har_fit(hist), hist.to_numpy(), RV_DAYS)
        except ValueError as e:
            row["reason"] = str(e)
        rv = float(v.at[s, "rv"]) if s in v.index else float("nan")
        var30 = float(v.at[s, "var30"]) if s in v.index else float("nan")
        row.update(var30=var30, rv=rv, n_history=int(hist.notna().sum()))
        ok = np.isfinite(rv) and rv > 0
        row["qlike_har"] = (realized.qlike(row["har_forecast"], rv)
                            if ok and np.isfinite(row["har_forecast"]) and row["har_forecast"] > 0 else float("nan"))
        row["qlike_var30"] = realized.qlike(var30, rv) if ok and np.isfinite(var30) and var30 > 0 else float("nan")
        rows.append(row)
    df = pd.DataFrame(rows)
    _write_csv(plan, "har_qlike.csv", df)
    both = df[np.isfinite(df["qlike_har"]) & np.isfinite(df["qlike_var30"])]
    _write_csv(plan, "har_summary.csv", pd.DataFrame([{
        "n_common": len(both), "mean_qlike_har": _mean(both["qlike_har"]),
        "mean_qlike_var30": _mean(both["qlike_var30"]),
        "median_qlike_har": _med(both["qlike_har"]), "median_qlike_var30": _med(both["qlike_var30"]),
        "n_har": int(np.isfinite(df["qlike_har"]).sum()), "n_var30": int(np.isfinite(df["qlike_var30"]).sum())}]))


def stage_funding(plan: Plan) -> None:
    rule = chosen_rule(plan)
    frames = [_read_csv(plan, "straddles_hedge.csv"), _read_csv(plan, "straddles_costs.csv")]
    df = pd.concat([f for f in frames if len(f)], ignore_index=True) if any(len(f) for f in frames) else frames[0]
    rows = []
    if len(df) and "funding_pnl_norm" in df:
        ok = df[df["status"] == "ok"]
        for (k, val, m, t), d in ok.groupby(["rule_kind", "rule_value", "mult", "ticks"]):
            chosen = rule is not None and k == rule.kind and np.isclose(float(val), float(rule.value))
            rows.append({"rule_kind": k, "rule_value": val, "mult": m, "ticks": t, "chosen_rule": chosen,
                         "n": len(d), "mean_funding_pnl_norm": _mean(d["funding_pnl_norm"]),
                         "median_funding_pnl_norm": _med(d["funding_pnl_norm"]),
                         "mean_funding_paid_usd": _mean(d["funding_paid_usd"]),
                         "mean_pnl_norm": _mean(d["pnl_norm"]),
                         "mean_funding_missing_hours": _mean(d["funding_missing_hours"])})
    cols = ["rule_kind", "rule_value", "mult", "ticks", "chosen_rule", "n", "mean_funding_pnl_norm",
            "median_funding_pnl_norm", "mean_funding_paid_usd", "mean_pnl_norm", "mean_funding_missing_hours"]
    _write_csv(plan, "funding.csv", pd.DataFrame(rows, columns=cols))


# ---------------------------------------------------------------------------------------------------- main

def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=SCRIPT_REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def code_sha256(root: Path = SCRIPT_REPO) -> str:
    """sha256 over the files that determine the cache: src/volsurface/**/*.py, scripts/run_design.py and
    configs/candidates.yaml (sorted relative paths, each path then its bytes). Needs no git checkout."""
    files = sorted([*(root / "src" / "volsurface").rglob("*.py"), root / "scripts" / "run_design.py",
                    root / "configs" / "candidates.yaml"])
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(root).as_posix().encode() + b"\0")
        h.update(f.read_bytes() + b"\0")
    return h.hexdigest()


def _manifest_path(plan: Plan) -> Path:
    return plan.cache / "manifest.json"


def _manifest(plan: Plan) -> dict:
    p = _manifest_path(plan)
    return json.loads(p.read_text()) if p.exists() else {}


def _write_manifest(plan: Plan, m: dict) -> None:
    plan.cache.mkdir(parents=True, exist_ok=True)
    _manifest_path(plan).write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")


def check_cache(plan: Plan, clear: bool = False) -> None:
    """The cache must have been built from this code (``code_sha256``; ``git_head`` is informational only).

    ``clear`` deletes the cache and the outputs of the snapshots stage and everything that depends on it (they were
    computed from the deleted hourly cache), so they are rebuilt rather than read against an empty cache.
    """
    if clear:
        if plan.cache.exists():
            shutil.rmtree(plan.cache)
            log(plan, f"cleared cache {plan.cache}")
        invalidate(plan, "snapshots", include_self=True)
    code = code_sha256()
    have = _manifest(plan)
    if have:
        if have.get("code_sha256") != code:
            raise RuntimeError(f"cache {plan.cache} was built from other code (code_sha256 {have.get('code_sha256')}, "
                               f"now {code}); rerun with --clear-cache to delete it")
    else:
        _write_manifest(plan, {"code_sha256": code, "git_head_info": _git_head()})


def stamp_hourly_cfg(plan: Plan, cfg: SnapshotCfg) -> None:
    m = _manifest(plan)
    if m.get("hourly_cfg") not in (None, cfg_key(cfg)):
        raise RuntimeError(f"hourly cache {plan.cache} holds cfg {m['hourly_cfg']}, chosen is {cfg_key(cfg)}; "
                           "rerun with --clear-cache")
    _write_manifest(plan, {**m, "hourly_cfg": cfg_key(cfg)})


def downstream(stage: str) -> list[str]:
    """Stages that read ``stage``'s outputs, directly or transitively, in run order."""
    out: set[str] = set()
    todo = [stage]
    while todo:
        s = todo.pop()
        for t, deps in DEPENDS.items():
            if s in deps and t not in out:
                out.add(t)
                todo.append(t)
    return [s for s in STAGES if s in out]


def invalidate(plan: Plan, stage: str, include_self: bool = False) -> None:
    """Delete the outputs of every stage downstream of ``stage`` (and its own with ``include_self``)."""
    for st in ([stage] if include_self else []) + downstream(stage):
        for f in OUTPUTS[st] + EXTRA_OUTPUTS.get(st, ()):
            p = plan.out / f
            if p.exists():
                p.unlink()
                log(plan, f"invalidated {f} (downstream of {stage})")


RUNNERS = {"select": stage_select, "models": stage_models, "fwdsens": stage_fwdsens, "snapshots": stage_snapshots,
           "var30": stage_var30, "hedge": stage_hedge, "costs": stage_costs, "power": stage_power,
           "inference": stage_inference, "terciles": stage_terciles, "har": stage_har, "funding": stage_funding}


def main(currency: str = "BTC", smoke: bool = False, stages=None, force: bool = False, out=None,
         processes: int | None = None, clear_cache: bool = False) -> int:
    """Run the requested stages (all by default) in order; returns 0, or EXIT_GATE if the DVOL gate fails.

    A stage that runs (missing outputs or ``force``) first deletes the outputs of every later stage, so nothing
    downstream is left stale. The cache must match this git HEAD and candidates.yaml (``clear_cache`` deletes it).
    """
    plan = make_plan(currency, smoke, out, force)
    if processes:
        plan.processes = processes
    check_plan(plan)
    check_cache(plan, clear_cache)
    todo = set(STAGES if not stages else stages)
    bad = todo - set(STAGES)
    if bad:
        raise ValueError(f"unknown stage(s) {sorted(bad)}; choose from {STAGES}")
    log(plan, f"design run: smoke={smoke} out={plan.out} stages={[s for s in STAGES if s in todo]}")
    for st in STAGES:
        if st == "gate":
            if "gate" in todo or todo & set(POST_GATE):
                rc = stage_gate(plan)
                if rc:
                    return rc
            continue
        if st not in todo:
            continue
        if not force and all((plan.out / f).exists() for f in OUTPUTS[st]):
            log(plan, f"stage {st}: outputs exist, skipped")
            continue
        log(plan, f"stage {st}: start")
        invalidate(plan, st)
        RUNNERS[st](plan)
        log(plan, f"stage {st}: done")
    log(plan, "design run complete")
    return 0


def _cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--currency", default="BTC", choices=("BTC", "ETH"))
    ap.add_argument("--stage", action="append", choices=STAGES, help="run only these stages (repeatable)")
    ap.add_argument("--force", action="store_true", help="recompute stage outputs even if they exist")
    ap.add_argument("--smoke", action="store_true", help="three start days, no pool, few simulations")
    ap.add_argument("--out", type=Path, default=None, help="output base directory (default results/design)")
    ap.add_argument("--processes", type=int, default=None, help="worker processes (default: all cores; smoke: 1)")
    ap.add_argument("--clear-cache", action="store_true", help="delete this currency's cache (code or config changed)")
    a = ap.parse_args(argv)
    return main(a.currency, a.smoke, a.stage, a.force, a.out, a.processes, a.clear_cache)


if __name__ == "__main__":
    sys.exit(_cli())
