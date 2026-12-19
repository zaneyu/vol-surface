"""Check Deribit's trade ``iv`` field against this project's forward (spec tolerance: 0.5%).

For every Nth design day (dates <= 2025-11-30 only, read through the store) take the option prints in the half hour
before 08:00 UTC, drop block and combo prints and prints under 2 days to expiry (as ``snapshot.clean`` does), and call
``forward.iv_field_discrepancy``: the forward that reproduces Deribit's ``iv`` at the traded coin price, over this
project's forward for the expiry, minus 1. Each print's forward is then moved with the perp from 08:00 to the print
time (as ``snapshot.clean`` does) so the comparison is at the print's own time. Writes ``results/design/iv_check_summary.csv``
(a per-bucket summary, not the per-print table) and prints it.
"""

import argparse
from pathlib import Path

import pandas as pd

from volsurface import forward, periods, snapshot, store

DESIGN_LAST = pd.Timestamp("2025-11-30", tz="UTC")
TOL = 0.005


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--currency", default="BTC")
    ap.add_argument("--step", type=int, default=3, help="every Nth design day")
    ap.add_argument("--minutes", type=int, default=30)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "design" / "iv_check_summary.csv"))
    args = ap.parse_args(argv)
    days = pd.date_range(periods.DESIGN_START, DESIGN_LAST, freq="D")[:: args.step]
    frames = []
    for day in days:
        at = day + pd.Timedelta(hours=8)
        start = at - pd.Timedelta(minutes=args.minutes)
        trades = store.load_trades(args.currency, start, at)
        if trades.empty:
            continue
        t = forward._parsed(trades)
        for col in ("block_trade_id", "combo_id"):
            if col in t.columns:
                t = t[t[col].isna()]
        T_d = (t["expiry"] - pd.to_datetime(t["timestamp"], unit="ms", utc=True)).dt.total_seconds() / 86400
        t = t[(T_d >= 2) & (t["iv"] > 0)]
        if t.empty:
            continue
        curve = snapshot.curve_for(at, args.currency)
        perp = snapshot.load_perp(args.currency, start - pd.Timedelta(hours=1), at)
        d = forward.iv_field_discrepancy(t, curve)
        move = snapshot.perp_at(perp, t["timestamp"].to_numpy()) / snapshot.perp_at(perp, int(at.timestamp() * 1000))[0]
        adj = (1 + d.to_numpy()) / move - 1
        frames.append(pd.DataFrame({"at": at, "instrument": t["instrument_name"].to_numpy(),
                                    "T_days": T_d[t.index].to_numpy(), "raw": d.to_numpy(), "disc": adj}))
    df = pd.concat(frames, ignore_index=True)
    ok = df.dropna(subset=["disc"])
    print(f"days {df['at'].nunique()} prints {len(df)} solved {len(ok)}")
    a = ok["disc"].abs()
    print(f"disc: median {ok['disc'].median():+.5f} p5 {ok['disc'].quantile(.05):+.5f} p95 {ok['disc'].quantile(.95):+.5f}")
    print(f"|disc| median {a.median():.5f} p90 {a.quantile(.9):.5f} p99 {a.quantile(.99):.5f} share > {TOL:.1%}: {(a > TOL).mean():.4f}")
    rows = [{"bucket": "all", "n": len(a), "median_abs": a.median(), "p90_abs": a.quantile(.9), "p99_abs": a.quantile(.99),
             "share_over_tol": (a > TOL).mean()}]
    for lo, hi in ((2, 7), (7, 21), (21, 90), (90, 1000)):
        s = ok[(ok["T_days"] >= lo) & (ok["T_days"] < hi)]["disc"].abs()
        if len(s):
            rows.append({"bucket": f"T_{lo}_{hi}d", "n": len(s), "median_abs": s.median(), "p90_abs": s.quantile(.9),
                         "p99_abs": s.quantile(.99), "share_over_tol": (s > TOL).mean()})
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
