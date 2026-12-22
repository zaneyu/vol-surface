"""Post-hoc audit: which published numbers did zero-filled dated-future candles touch?

``--cache`` is the hourly cache the published holdout run wrote (built before the fix in ``forward._last_close``). It
is only read. The audit finds the cached hours whose curve holds a non-positive future price, adds the other hours of
any day whose spread proxy used such a curve (the proxy is built at 00:00), rebuilds those hours with the fixed code in
``--work``, and writes one row per hour with the old and new surface to ``{out}/{CUR}_hours.csv``. For each straddle
open at an affected 08:00 rebalance it writes the leg vol and option delta before and after to
``{out}/{CUR}_hedges.csv``, and for a straddle that starts then also the per-leg spread estimate its entry fill used
(``edge``, coin). It recomputes no endpoint, test statistic or P&L.
"""

import argparse
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_design as rd  # noqa: E402

from volsurface import costs, ledger, mfiv, snapshot  # noqa: E402

START_HOUR = 8


def bad_expiries(inputs) -> list[pd.Timestamp]:
    """Expiries whose dated-future price is not a positive finite number."""
    return [] if inputs is None else [e for e, f in inputs[0].items() if not (f > 0 and math.isfinite(f))]


def affected_hours(bad: dict) -> dict:
    """``{hour: "future" | "proxy"}`` from ``{hour: bad expiries}``: the hours themselves, plus the other hours of a day
    whose 00:00 curve (the spread proxy's) was bad."""
    out = {t + rd.HOUR * h: "proxy" for t, b in bad.items() if b and t.hour == 0 for h in range(24)}
    return out | {t: "future" for t, b in bad.items() if b}


def surface(snap) -> dict:
    det = mfiv.var30_detail(snap, snap.at) if "ssvi" in snap.fits else None
    return {"expiries_kept": snap.coverage.get("expiries_kept", 0), "ssvi": "ssvi" in snap.fits,
            "var30": det["var30"] if det else float("nan")}


def leg_state(snap, inputs, expiry, strike) -> dict:
    """The straddle's leg vol and the call-plus-put delta the 24 h rule hedges, from one surface."""
    if inputs is None or "ssvi" not in snap.fits:
        return {"sigma": float("nan"), "delta": float("nan")}
    F, T = rd.make_curve(snap.at, inputs)(expiry)[0], ledger.year_frac(expiry, snap.at)
    if not F > 0:
        return {"sigma": float("nan"), "delta": float("nan")}
    sigma = float(np.sqrt(snap.fits["ssvi"].w(math.log(strike / F), T) / T))
    return {"sigma": sigma, "delta": float(sum(ledger.option_delta(F, strike, T, sigma, k) for k in "CP"))}


def entry_edge(snap, inputs, proxy, expiry, strike) -> float:
    """The spread estimate per leg that ``straddle.entry`` takes off the model price, in coin."""
    F, T = rd.make_curve(snap.at, inputs)(expiry)[0], ledger.year_frac(expiry, snap.at)
    atm = snap.atm_vol.get(expiry) or float(np.sqrt(snap.fits["ssvi"].w(0.0, T) / T))
    return float(costs.proxy_lookup(proxy, math.log(strike / F), atm, T))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--currency", default="BTC")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True, help="empty directory for the rebuilt hours")
    ap.add_argument("--straddles", type=Path, required=True, help="the published straddles_hedge.csv")
    ap.add_argument("--cfg", default="w1_c5_da")
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    cfg = next(c for c in snapshot.candidates() if rd.cfg_key(c) == a.cfg)
    old = {}
    for f in sorted((a.cache / f"hourly_{a.cfg}").glob("*.pkl")):
        old[pd.to_datetime(f.stem, format="%Y%m%dT%H", utc=True)] = pickle.loads(f.read_bytes())
    bad = {t: bad_expiries(d["curve_inputs"]) for t, d in old.items()}
    why = {t: w for t, w in sorted(affected_hours(bad).items()) if t in old}
    plan = argparse.Namespace(processes=a.processes, smoke=False, out=a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    rd._pmap(plan, rd._snapshot_worker, [(a.currency, t, cfg, a.work) for t in why], "audit")
    new = {t: pickle.loads((rd._hourly_dir(a.work, cfg) / f"{rd._stamp(t)}.pkl").read_bytes()) for t in why}
    rows = []
    for t, w in why.items():
        o, n = surface(old[t]["snap"]), surface(new[t]["snap"])
        rows.append({"at": t, "cause": w, "zero_futures": " ".join(f"{e:%Y-%m-%d}" for e in bad[t]),
                     **{f"{k}_old": v for k, v in o.items()}, **{f"{k}_new": v for k, v in n.items()}})
    pd.DataFrame(rows).to_csv(a.out / f"{a.currency}_hours.csv", index=False)
    s = pd.read_csv(a.straddles)
    s = s[(s["rule_kind"] == "interval") & (s["rule_value"] == 24) & (s["status"] == "ok")]
    s = s.assign(at=pd.to_datetime(s["at"], utc=True), expiry=pd.to_datetime(s["expiry"], utc=True))
    hed = []
    for t in (t for t in why if t.hour == START_HOUR):
        for r in s[(s["at"] <= t) & (s["expiry"] > t)].itertuples():
            o = leg_state(old[t]["snap"], old[t]["curve_inputs"], r.expiry, r.strike)
            n = leg_state(new[t]["snap"], new[t]["curve_inputs"], r.expiry, r.strike)
            if r.at == t:
                for d, side, root in ((o, old, a.cache), (n, new, a.work)):
                    proxy = pickle.loads((root / "proxy" / f"{t.date()}.pkl").read_bytes())
                    d["edge"] = entry_edge(side[t]["snap"], side[t]["curve_inputs"], proxy, r.expiry, r.strike)
            hed.append({"start": r.at, "expiry": r.expiry, "strike": r.strike, "rebalance": t,
                        **{f"{k}_old": v for k, v in o.items()}, **{f"{k}_new": v for k, v in n.items()}})
    pd.DataFrame(hed).to_csv(a.out / f"{a.currency}_hedges.csv", index=False)
    print(f"{a.currency}: {len(old)} hours, {sum(w == 'future' for w in why.values())} with a zero future, "
          f"{sum(w == 'proxy' for w in why.values())} more through the day's spread proxy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
