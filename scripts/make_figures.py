"""Figures for RESULTS.md, from the design and holdout outputs only (CSVs and cached hourly snapshots; no store reads).

Usage: ``python scripts/make_figures.py [--currency BTC] [--design DIR] [--holdout DIR] [--out DIR]
[--smile-at STAMP] [--only NAME ...]``.

Writes ``{out}/{name}.png`` (``{name}_eth.png`` for ETH), default ``figures/``:

- ``smile``            SSVI implied vol per tenor on one design date (cached snapshot of the chosen cfg; ``--smile-at``
                       picks the hour as ``YYYYMMDDTHH``, default the middle cached 08:00 hour with an SSVI fit).
- ``vrp_timeseries``   sqrt(var30) and sqrt(RV) in vol points, and VRP in variance units, with design / gap / holdout /
                       forward shading.
- ``dvol_gap``         100 sqrt(var30) - DVOL with the 3-point threshold.
- ``attribution``      Mean straddle P&L components per unit premium (frozen rule, 1x), design versus holdout.
- ``hedge_grid``       Mean pnl_norm per hedge rule and per cost variant, design versus holdout.
- ``quotes_vs_proxy``  Recorded half-spread and mark - bid versus the spread proxy, by bucket (forward recorder).

Holdout outputs are read only while HOLDOUT_UNLOCK exists. A figure whose inputs are missing (file absent, empty file,
no rows for it) is skipped with a logged warning; a figure missing only some series is drawn with what exists. Any
other error propagates.
"""

import argparse
import math
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_design as rd  # noqa: E402  (puts src/ on sys.path)

from volsurface import attribution, periods, snapshot  # noqa: E402

FIGURES = ("smile", "vrp_timeseries", "dvol_gap", "attribution", "hedge_grid", "quotes_vs_proxy")
DAY = pd.Timedelta(days=1)
SPLITS = (("design", periods.DESIGN_START, periods.DESIGN_LAST_START + DAY, "#4C72B0"),
          ("gap", periods.DESIGN_LAST_START + DAY, periods.HOLDOUT_START, "#999999"),
          ("holdout", periods.HOLDOUT_START, periods.HOLDOUT_LAST_START + DAY, "#DD8452"),
          ("forward", periods.HOLDOUT_LAST_START + DAY, pd.Timestamp("2100-01-01", tz="UTC"), "#55A868"))
ATTR = [f"attr_{k}" for k in attribution.TERMS] + ["spread_usd", "fees", "slippage", "basis_usd"]
ATTR_SIGN = {"fees": -1.0, "slippage": -1.0}


class Skip(Exception):
    """A figure's inputs are missing."""


def warn(msg: str) -> None:
    print(f"warning: {msg}", flush=True)


class Ctx:
    def __init__(self, currency, design, holdout, out, smile_at):
        self.currency = currency
        dbase = Path(design) if design is not None else periods.REPO_ROOT / "results" / "design"
        hbase = Path(holdout) if holdout is not None else periods.REPO_ROOT / "results" / "holdout"
        self.design = dbase if currency == "BTC" else dbase / currency.lower()
        self.design_cache = dbase / "cache" / currency
        self.holdout = hbase / currency
        self.out = Path(out) if out is not None else periods.REPO_ROOT / "figures"
        self.smile_at = smile_at

    def name(self, fig: str) -> Path:
        return self.out / (f"{fig}.png" if self.currency == "BTC" else f"{fig}_{self.currency.lower()}.png")

    def design_csv(self, f: str) -> pd.DataFrame:
        p = self.design / f
        return _read(p)

    def holdout_csv(self, f: str) -> pd.DataFrame:
        if not periods.is_unlocked():
            raise Skip("holdout locked (no HOLDOUT_UNLOCK): holdout outputs are not read")
        p = self.holdout / f
        return _read(p)

    def maybe(self, fn, f: str) -> pd.DataFrame | None:
        try:
            return fn(f)
        except Skip as e:
            warn(str(e))
            return None


def _read(p: Path) -> pd.DataFrame:
    """The CSV at p; Skip if it is missing or has no columns."""
    if not p.exists():
        raise Skip(f"{p} missing")
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:
        raise Skip(f"{p} is empty") from None


def _ts(s) -> pd.Series:
    return pd.to_datetime(s, utc=True)


def _shade(ax, lo, hi) -> None:
    for name, a, b, color in SPLITS:
        a, b = max(a, lo), min(b, hi)
        if a < b:
            ax.axvspan(a, b, color=color, alpha=0.12, lw=0, label=name)
    ax.set_xlim(lo, hi)


def _frozen_rule(ctx: Ctx):
    s = ctx.design_csv("hedge_rules.csv")
    c = s[s["chosen"].astype(bool)]
    if c.empty:
        raise Skip("no chosen hedge rule in the design outputs")
    return c.iloc[0]["rule_kind"], float(c.iloc[0]["rule_value"])


def _rule_ok(df: pd.DataFrame, kind, value, mult=1.0, ticks=1) -> pd.DataFrame:
    m = ((df["rule_kind"] == kind) & np.isclose(df["rule_value"].astype(float), value)
         & np.isclose(df["mult"].astype(float), mult) & np.isclose(df["ticks"].astype(float), ticks)
         & (df["status"] == "ok"))
    return df[m]


# ---------------------------------------------------------------------------------------------------- figures


def fig_smile(ctx: Ctx, ax_fig):
    sel = ctx.design_csv("selection_summary.csv")
    c = sel[sel["chosen"].astype(bool)]
    if c.empty:
        raise Skip("no chosen cfg in selection_summary.csv")
    r = c.iloc[0]
    key = rd.cfg_key(snapshot.SnapshotCfg(int(r["window_h"]), float(r["weight_cap"]), bool(r["direction_aware"])))
    d = ctx.design_cache / f"hourly_{key}"
    files = sorted(d.glob("*T08.pkl")) if d.is_dir() else []
    if ctx.smile_at:
        files = [d / f"{ctx.smile_at}.pkl"]
    if not files or not files[0].exists():
        raise Skip(f"no cached design snapshot under {d}")
    mid = len(files) // 2
    snap = None
    for f in sorted(files, key=lambda p: abs(files.index(p) - mid)):
        s = pickle.loads(f.read_bytes())["snap"]
        if "ssvi" in s.fits and s.T:
            snap = s
            break
    if snap is None:
        raise Skip("no cached snapshot with an SSVI fit")
    p = snap.fits["ssvi"]
    fig, ax = plt.subplots(figsize=(8, 5))
    exps = sorted(snap.T, key=lambda e: snap.T[e])
    if len(exps) > 8:
        exps = [exps[i] for i in np.linspace(0, len(exps) - 1, 8).round().astype(int)]
    cmap = plt.get_cmap("viridis")
    for i, e in enumerate(exps):
        T = snap.T[e]
        atm = snap.atm_vol.get(e) or math.sqrt(float(p.w(0.0, T)) / T)
        k = np.linspace(-snapshot.K_SD * atm * math.sqrt(T), snapshot.K_SD * atm * math.sqrt(T), 101)
        color = cmap(i / max(1, len(exps) - 1))
        ax.plot(k, 100 * np.sqrt(np.asarray(p.w(k, T)) / T), color=color, label=f"{T * 365:.0f} d")
        pr = snap.prints
        F = snap.forwards.get(e)
        if F and pr is not None and len(pr) and "expiry" in pr:
            ks = np.log(pr.loc[pr["expiry"] == e, "strike"].astype(float).to_numpy() / F)
            ks = ks[np.abs(ks) <= k[-1]]
            if ks.size:
                ax.plot(ks, 100 * np.sqrt(np.asarray(p.w(ks, T)) / T), "o", ms=3, color=color)
    ax.set_xlabel("log-moneyness k = ln(K/F)")
    ax.set_ylabel("SSVI implied vol (%)")
    ax.set_title(f"{ctx.currency} SSVI smile per tenor, {snap.at:%Y-%m-%d %H:%M} UTC (design; dots: traded strikes)")
    ax.legend(title="tenor", fontsize=8)
    return fig


def _vrp_frames(ctx: Ctx) -> list:
    out = []
    for label, fn, f in (("design", ctx.design_csv, "vrp.csv"), ("holdout", ctx.holdout_csv, "vrp.csv"),
                         ("forward", ctx.holdout_csv, "forward_vrp.csv")):
        d = ctx.maybe(fn, f)
        if d is not None and len(d):
            out.append((label, d.assign(at=_ts(d["at"]))))
    if not out:
        raise Skip("no vrp.csv in design or holdout outputs")
    return out


def fig_vrp_timeseries(ctx: Ctx, _):
    frames = _vrp_frames(ctx)
    lo = min(d["at"].min() for _, d in frames) - DAY
    hi = max(d["at"].max() for _, d in frames) + DAY
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for i, (label, d) in enumerate(frames):
        lab = (lambda s: s) if i == 0 else (lambda s: None)
        a1.plot(d["at"], 100 * np.sqrt(d["var30"].clip(lower=0)), color="#1f77b4", lw=0.9, label=lab("sqrt(var30)"))
        a1.plot(d["at"], 100 * np.sqrt(d["rv"].clip(lower=0)), color="#d62728", lw=0.9, label=lab("sqrt(RV 30 d)"))
        a2.plot(d["at"], d["vrp"], color="black", lw=0.9)
    _shade(a1, lo, hi)
    _shade(a2, lo, hi)
    a2.axhline(0, color="grey", lw=0.6)
    a1.set_ylabel("vol points")
    a2.set_ylabel("VRP = IV^2 - RV (variance)")
    h, lbl = a1.get_legend_handles_labels()
    seen = dict(zip(lbl, h, strict=True))
    a1.legend(seen.values(), seen.keys(), fontsize=8, ncol=3)
    a1.set_title(f"{ctx.currency} 30-day variance risk premium by daily 08:00 UTC start (holdout is retrospective)")
    return fig


def fig_dvol_gap(ctx: Ctx, _):
    frames = _vrp_frames(ctx)
    lo = min(d["at"].min() for _, d in frames) - DAY
    hi = max(d["at"].max() for _, d in frames) + DAY
    fig, ax = plt.subplots(figsize=(11, 4))
    for _, d in frames:
        ax.plot(d["at"], d["gap"], color="black", lw=0.8)
    for y in (-rd.DVOL_GATE, rd.DVOL_GATE):
        ax.axhline(y, color="red", ls="--", lw=0.8)
    ax.axhline(0, color="grey", lw=0.6)
    _shade(ax, lo, hi)
    ax.set_ylabel("100 sqrt(var30) - DVOL (vol points)")
    ax.set_title(f"{ctx.currency} DVOL gap (dashed: {rd.DVOL_GATE:g}-point design gate)")
    ax.legend(fontsize=8, ncol=4)
    return fig


def _attr_means(df: pd.DataFrame) -> pd.Series:
    prem = df["premium_usd"].astype(float)
    return pd.Series({c: float((ATTR_SIGN.get(c, 1.0) * df[c].astype(float) / prem).mean()) for c in ATTR})


def fig_attribution(ctx: Ctx, _):
    kind, value = _frozen_rule(ctx)
    cols = {}
    for label, fn in (("design (in-sample)", ctx.design_csv), ("holdout", ctx.holdout_csv)):
        d = ctx.maybe(fn, "straddles_hedge.csv")
        if d is not None:
            ok = _rule_ok(d, kind, value)
            if len(ok):
                cols[label] = (_attr_means(ok), float(ok["pnl_norm"].mean()), len(ok))
    if not cols:
        raise Skip("no straddle rows for the frozen rule")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    cmap = plt.get_cmap("tab20")
    for j, (label, (m, total, _n)) in enumerate(cols.items()):
        pos = neg = 0.0
        for i, c in enumerate(ATTR):
            v = m[c] if np.isfinite(m[c]) else 0.0
            base = pos if v >= 0 else neg
            ax.bar(j, v, bottom=base, color=cmap(i), label=c.removeprefix("attr_") if j == 0 else None, width=0.5)
            if v >= 0:
                pos += v
            else:
                neg += v
        ax.plot(j, total, "kD", ms=7, label="mean pnl_norm" if j == 0 else None)
    ax.set_xticks(range(len(cols)), [f"{k}\nn={v[2]}" for k, v in cols.items()])
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_ylabel("mean component / premium")
    ax.set_title(f"{ctx.currency} short straddle P&L attribution ({kind} {value:g}, 1x estimated spread; "
                 "model-price backtest)", fontsize=10)
    ax.legend(fontsize=7, ncol=2, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    return fig


def _rule_label(kind, value) -> str:
    return f"every {int(value)}h" if kind == "interval" else f"band {value:g}"


def fig_hedge_grid(ctx: Ctx, _):
    kind, value = _frozen_rule(ctx)
    series, costs_s = {}, {}
    d = ctx.maybe(ctx.design_csv, "hedge_rules.csv")
    if d is not None:
        series["design (in-sample)"] = {_rule_label(r.rule_kind, r.rule_value): r.mean_pnl_norm for r in d.itertuples()}
    c = ctx.maybe(ctx.design_csv, "costs_summary.csv")
    if c is not None:
        costs_s["design (in-sample)"] = {f"{r.mult:g}x, {int(r.ticks)} tick": r.mean_pnl_norm for r in c.itertuples()}
    g = ctx.maybe(ctx.holdout_csv, "grid.csv")
    if g is not None:
        one = g[np.isclose(g["mult"], 1.0) & (g["ticks"] == 1)]
        series["holdout"] = {_rule_label(r.rule_kind, r.rule_value): r.mean_pnl_norm for r in one.itertuples()}
        fr = g[g["frozen_rule"].astype(bool)]
        costs_s["holdout"] = {f"{r.mult:g}x, {int(r.ticks)} tick": r.mean_pnl_norm for r in fr.itertuples()}
    if not series:
        raise Skip("no hedge-rule outputs")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [3, 2]})
    for ax, data, title in ((a1, series, f"hedge rules at 1x (frozen: {_rule_label(kind, value)})"),
                            (a2, costs_s, "frozen rule: cost variants")):
        cats = list(dict.fromkeys(k for v in data.values() for k in v))
        w = 0.8 / max(1, len(data))
        for j, (label, vals) in enumerate(data.items()):
            ax.bar(np.arange(len(cats)) + j * w, [vals.get(k, np.nan) for k in cats], w, label=label)
        ax.set_xticks(np.arange(len(cats)) + w * (len(data) - 1) / 2, cats, rotation=30, fontsize=8)
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("mean pnl_norm")
        ax.legend(fontsize=8)
    fig.suptitle(f"{ctx.currency} straddle hedge-rule grid (descriptive; model-price backtest)", fontsize=11)
    fig.tight_layout()
    return fig


def fig_quotes_vs_proxy(ctx: Ctx, _):
    q = ctx.holdout_csv("forward_quotes.csv")
    b = q[q["bucket"] != "all"]
    if b.empty:
        raise Skip("no recorded quotes compared")
    labels = [f"m[{r.m_lo:g},{r.m_hi:g}) T[{r.t_lo:g},{r.t_hi:g})d" for r in b.itertuples()]
    x = np.arange(len(b))
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(b) + 3), 4.5))
    for j, (col, lab) in enumerate((("median_half_spread_coin", "recorded half-spread"),
                                    ("median_sell_edge_coin", "recorded mark - bid"),
                                    ("median_proxy_coin", "spread proxy (trades)"))):
        ax.bar(x + (j - 1) * 0.27, b[col], 0.27, label=lab)
    ax.set_xticks(x, labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("coin per option (median)")
    allr = q[q["bucket"] == "all"]
    n = int(allr["n_quotes"].iloc[0]) if len(allr) else int(b["n_quotes"].sum())
    ax.set_title(f"{ctx.currency} recorded bid/ask vs spread proxy, forward period, n = {n} quotes "
                 "(descriptive, thin sample)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


DRAW = {"smile": fig_smile, "vrp_timeseries": fig_vrp_timeseries, "dvol_gap": fig_dvol_gap,
        "attribution": fig_attribution, "hedge_grid": fig_hedge_grid, "quotes_vs_proxy": fig_quotes_vs_proxy}


def main(currency: str = "BTC", design=None, holdout=None, out=None, smile_at=None, only=None) -> list[str]:
    """Draw every figure (or ``only``); returns the names written. Missing inputs skip a figure with a warning."""
    ctx = Ctx(currency, design, holdout, out, smile_at)
    ctx.out.mkdir(parents=True, exist_ok=True)
    written = []
    for name in only or FIGURES:
        try:
            fig = DRAW[name](ctx, None)
        except Skip as e:
            warn(f"skipped {name}: {e}")
            continue
        fig.savefig(ctx.name(name), dpi=130, bbox_inches="tight")
        plt.close(fig)
        written.append(name)
        print(f"wrote {ctx.name(name)}", flush=True)
    return written


def _cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--currency", default="BTC", choices=("BTC", "ETH"))
    ap.add_argument("--design", type=Path, default=None, help="design base directory (default results/design)")
    ap.add_argument("--holdout", type=Path, default=None, help="holdout base directory (default results/holdout)")
    ap.add_argument("--out", type=Path, default=None, help="figure directory (default figures/)")
    ap.add_argument("--smile-at", default=None, help="cached hour for the smile, YYYYMMDDTHH")
    ap.add_argument("--only", action="append", choices=FIGURES, help="draw only these figures (repeatable)")
    a = ap.parse_args(argv)
    main(a.currency, a.design, a.holdout, a.out, a.smile_at, a.only)
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
