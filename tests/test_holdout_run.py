"""scripts/run_holdout.py and scripts/make_figures.py on a synthetic store spanning design, holdout and forward windows.

The design fixture store (test_design_locked.build_store) is written three times, shifted to start on DESIGN_START,
HOLDOUT_START and just after HOLDOUT_LAST_START, so the smoke starts of each run land on the same synthetic market.
"""

import gzip
import importlib.util
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

import test_design_locked as tdl
from volsurface import black76, periods
from volsurface.periods import HoldoutLocked

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


run_holdout = _load("run_holdout")
prereg_power = _load("prereg_power")
HOLDOUT_SHIFT = (periods.HOLDOUT_START - periods.DESIGN_START).days  # 365
FORWARD_SHIFT = (periods.HOLDOUT_LAST_START + pd.Timedelta(days=2) - periods.DESIGN_START - pd.Timedelta(days=1)).days
DECISIONS = {"premium", "no_evidence", "underpowered", "undetermined"}


def _fut(e):
    return f"BTC-{e.day}{e.strftime('%b').upper()}{e.strftime('%y')}"


def _build_shifted(root, monkeypatch, days):
    s = pd.Timedelta(days=days)
    with monkeypatch.context() as m:
        for name in ("CANDLES_FROM", "MARKET_FROM", "TRADES_TO", "STORE_TO"):
            m.setattr(tdl, name, getattr(tdl, name) + s)
        exps = [e + s for e in tdl.EXPIRIES]
        m.setattr(tdl, "EXPIRIES", exps)
        m.setattr(tdl, "FUTURES", {_fut(exps[0]): exps[0], _fut(exps[2]): exps[2]})
        tdl.build_store(root)
    return exps


def _write_books(root, day, expiries):
    """Two 5-minute recorder snapshots: two-sided quotes 2% either side of mark, one one-sided row, one perp row."""
    lines = []
    for minute in (0, 5):
        ts = day + pd.Timedelta(hours=8, minutes=minute)
        rows = []
        for e in expiries:
            T = (e - ts).total_seconds() / tdl.YEAR_S
            if T <= 0:
                continue
            for K in (90_000, 95_000, 100_000, 105_000, 110_000):
                kind = "C" if K >= 100_000 else "P"
                mark = float(black76.price_coin(100_000.0, K, T, 0.6, kind))
                rows.append({"instrument_name": tdl._name(e, K, kind), "bid_price": mark * 0.98,
                             "ask_price": mark * 1.02, "mark_price": mark, "mark_iv": 60.0,
                             "underlying_price": 100_000.0})
        rows.append({"instrument_name": tdl._name(expiries[0], 100_000, "C"), "bid_price": None, "ask_price": 0.01,
                     "mark_price": 0.005, "mark_iv": 60.0, "underlying_price": 100_000.0})
        rows.append({"instrument_name": "BTC-PERPETUAL", "bid_price": 1.0, "ask_price": 1.0, "mark_price": 1.0,
                     "mark_iv": 1.0, "underlying_price": 1.0})
        lines.append(json.dumps({"ts": int(ts.timestamp() * 1000), "options": rows, "perp": {}, "futures": []}))
    d = root / "forward" / "books" / "BTC"
    d.mkdir(parents=True, exist_ok=True)
    with gzip.open(d / f"{day.date()}.jsonl.gz", "wt") as f:
        f.write("\n".join(lines) + "\n")


def _no_nan(c):
    raise AssertionError(f"non-JSON constant {c} in summary.json")


def test_holdout_run_and_figures(locked, monkeypatch):
    root = locked / "data"
    monkeypatch.setenv("VOLSURFACE_DATA", str(root))
    tdl.build_store(root)
    _build_shifted(root, monkeypatch, HOLDOUT_SHIFT)
    fexps = _build_shifted(root, monkeypatch, FORWARD_SHIFT)
    book_day = periods.HOLDOUT_LAST_START + pd.Timedelta(days=7)
    _write_books(root, book_day, fexps)

    design = locked / "results" / "design"
    hold = locked / "results" / "holdout"
    assert run_holdout.rd.main(smoke=True, out=design) == 0

    with pytest.raises(HoldoutLocked):
        run_holdout.main(smoke=True, out=hold, design=design)
    assert not hold.exists()

    (locked / periods.UNLOCK_FILE).write_text("0" * 40 + "\n2026-12-19T00:00:00+00:00\n")
    assert periods.is_unlocked()
    with pytest.raises(FileNotFoundError, match="frozen design inputs missing"):
        run_holdout.main(smoke=True, out=locked / "other", design=locked / "no-design")
    with pytest.raises(FileNotFoundError, match="power_matched.csv"):
        run_holdout.main(smoke=True, out=locked / "other", design=design)
    prereg_power.main(design=design)
    pm = pd.read_csv(design / "power_matched.csv").set_index("endpoint")

    assert run_holdout.main(smoke=True, out=hold, design=design) == 0
    out = hold / "BTC"
    for files in run_holdout.OUTPUTS.values():
        for f in files:
            assert (out / f).exists(), f
    s = json.loads((out / "summary.json").read_text(), parse_constant=_no_nan)
    assert s["primary"]["decision"] in DECISIONS and s["secondary"]["decision"] in DECISIONS
    for k in ("primary", "secondary"):
        assert s[k]["method"] in run_holdout.METHODS and s[k]["other_method"] != s[k]["method"]
        assert s[k]["decision"] != "undetermined" or s[k]["decision_reason"]
    sel = pd.read_csv(design / "selection_summary.csv")
    assert s["frozen"]["snapshot_cfg"] == sel.loc[sel["chosen"], "cfg"].iloc[0]
    rules = pd.read_csv(design / "hedge_rules.csv")
    chosen = rules[rules["chosen"]].iloc[0]
    assert s["frozen"]["hedge_rule"]["kind"] == chosen["rule_kind"]
    assert s["frozen"]["inference_method"]["vrp"] == pd.read_csv(design / "inference.csv")["primary_method"].iloc[0]
    power = pd.read_csv(design / "power.csv").set_index("endpoint")
    assert s["frozen"]["delta"]["vrp"] == pytest.approx(power.at["vrp", "delta"])
    for k, e in (("primary", "vrp"), ("secondary", "straddle")):
        assert s[k]["mde"] == pytest.approx(pm.at[e, "mde_matched"])
        assert s[k]["mde_power_csv"] == pytest.approx(power.at[e, "mde"])
        assert s[k]["mde_other_method"] == pytest.approx(pm.at[e, f"mde_{s[k]['other_method']}"])
    if pm.at["vrp", "method"] == "nonoverlap_t_lower":
        assert s["primary"]["mde"] != pytest.approx(power.at["vrp", "mde"])

    vrp = pd.read_csv(out / "vrp.csv")
    assert len(vrp) == 3 and np.isfinite(vrp["vrp"]).all()
    assert all(periods.split_of(pd.Timestamp(t)) == "holdout" for t in vrp["at"])
    ep = pd.read_csv(out / "endpoints.csv").set_index("endpoint")
    assert ep.at["vrp", "n"] == 3 and ep.at["vrp", "n_calendar"] == 12
    assert ep.at["vrp", "mean"] == pytest.approx(vrp["vrp"].mean())
    hedge = pd.read_csv(out / "straddles_hedge.csv")
    assert (hedge["status"] == "ok").all() and len(hedge) == 3 * 6
    assert ep.at["straddle", "n"] == 3
    grid = pd.read_csv(out / "grid.csv")
    assert len(grid) == 6 + 3 and grid["frozen_rule"].sum() == 4
    terc = pd.read_csv(out / "terciles.csv")
    assert terc["n_days"].sum() == 3 and (terc["cut_low_mid"] == s["frozen"]["dvol_tercile_cuts"][0]).all()
    attr = pd.read_csv(out / "attribution.csv").set_index("component")
    assert abs(attr.at["reconciliation_residual", "mean_norm"]) < 1e-6

    fv = pd.read_csv(out / "forward_vrp.csv")
    assert len(fv) == 2 and fv["outcome_complete"].all() and np.isfinite(fv["vrp"]).all()
    assert all(periods.split_of(pd.Timestamp(t)) == "forward" for t in fv["at"])
    fq = pd.read_csv(out / "forward_quotes.csv").set_index("bucket")
    assert fq.at["all", "n_quotes"] > 0 and fq.at["all", "n_snapshots"] == 2
    assert np.isfinite(fq.at["all", "median_proxy_coin"])
    assert s["forward"]["n_book_snapshots"] == 2

    # resume: every stage skipped, outputs untouched; another data end refuses
    mtime = (out / "summary.json").stat().st_mtime_ns
    assert run_holdout.main(smoke=True, out=hold, design=design) == 0
    assert (out / "summary.json").stat().st_mtime_ns == mtime
    with pytest.raises(RuntimeError, match="data end"):
        run_holdout.main(smoke=True, out=hold, design=design, data_end="2026-12-18")

    # a data end before the second forward window closes: that window's RV/VRP and its straddle are incomplete
    early = locked / "early"
    assert run_holdout.main(smoke=True, out=early, design=design, stages=["snapshots", "forward"],
                            data_end="2026-12-18") == 0
    fv = pd.read_csv(early / "BTC" / "forward_vrp.csv").set_index("at")
    first, second = fv.index  # 2026-11-15 (window ends 12-15) and 2026-11-20 (ends 12-20)
    assert bool(fv.at[first, "outcome_complete"]) and np.isfinite(fv.at[first, "vrp"])
    assert not bool(fv.at[second, "outcome_complete"]) and np.isnan(fv.at[second, "vrp"])
    assert np.isnan(fv.at[second, "rv"]) and fv.at[second, "reason"] == "outcome_incomplete"
    assert np.isfinite(fv.at[second, "var30"])
    fs = pd.read_csv(early / "BTC" / "forward_straddles.csv").set_index("at")
    assert fs.at[first, "status"] == "ok"
    assert fs.at[second, "status"] == "missing" and fs.at[second, "reason"] == "outcome_incomplete"
    fsum = pd.read_csv(early / "BTC" / "forward_summary.csv").iloc[0]
    assert fsum["n_outcome_complete"] == 1 and fsum["n_straddle_settled"] == 1

    # frozen MDE checks: non-finite, or a method that disagrees with inference.csv, refuse
    bad = locked / "bad-design"
    bad.mkdir()
    for f in run_holdout.FROZEN_FILES:
        shutil.copy(design / f, bad / f)
    pmb = pm.copy()
    pmb.loc["vrp", f"mde_{pmb.at['vrp', 'method']}"] = np.nan
    pmb.reset_index().to_csv(bad / "power_matched.csv", index=False)
    with pytest.raises(RuntimeError, match="non-finite"):
        run_holdout.load_frozen(bad)
    pmb = pm.copy()
    pmb.loc["vrp", "method"] = next(m for m in run_holdout.METHODS if m != pm.at["vrp", "method"])
    pmb.reset_index().to_csv(bad / "power_matched.csv", index=False)
    with pytest.raises(RuntimeError, match="prereg_power"):
        run_holdout.load_frozen(bad)

    pytest.importorskip("matplotlib")
    make_figures = _load("make_figures")
    figs = locked / "figures"
    written = make_figures.main(design=design, holdout=hold, out=figs)
    assert set(written) == set(make_figures.FIGURES)
    for name in make_figures.FIGURES:
        assert (figs / f"{name}.png").stat().st_size > 1000, name
    # no holdout outputs: holdout-only figures are skipped with a warning, the rest still render
    written = make_figures.main(design=design, holdout=locked / "missing", out=locked / "figs2")
    assert "quotes_vs_proxy" not in written and "smile" in written and "vrp_timeseries" in written


def test_frozen_inputs_fail_loudly(unlocked, tmp_path):
    d = tmp_path / "design"
    d.mkdir()
    for f in run_holdout.FROZEN_FILES:
        (d / f).write_text("x\n1\n")
    pd.DataFrame({"pass": [True]}).to_csv(d / "dvol_gate.csv", index=False)
    pd.DataFrame({"cfg": ["a", "b"], "window_h": [1, 3], "weight_cap": [5.0, 5.0], "direction_aware": [True, True],
                  "chosen": [False, False]}).to_csv(d / "selection_summary.csv", index=False)
    with pytest.raises(RuntimeError, match="selection_summary.csv has 0 chosen"):
        run_holdout.load_frozen(d)
    pd.DataFrame({"pass": [False]}).to_csv(d / "dvol_gate.csv", index=False)
    with pytest.raises(RuntimeError, match="DVOL gate"):
        run_holdout.load_frozen(d)


def test_decide_non_finite_is_undetermined():
    dec, why = run_holdout._decide(float("nan"), 0.01, 0.02)
    assert dec == "undetermined" and "finite" in why
    assert run_holdout._decide(0.1, 0.01, 0.02) == ("premium", "")
    assert math.isnan(run_holdout._lowers(pd.Series([1.0, np.nan, 2.0]))["nonoverlap_t_lower"])


def test_prereg_power_matched_mde(tmp_path, monkeypatch):
    """Planted design outputs: 348 holdout days -> m_calendar 12 windows, scaled by the design finite share
    (300/305 -> 11, half NaN -> 6); the non-overlap t MDE is (t_.95 + t_.80; df m-1) * sd / sqrt(m) on the finite
    design values; the bootstrap endpoint keeps power.csv's MDE."""
    monkeypatch.setattr(periods, "REPO_ROOT", tmp_path)
    d = tmp_path / "results" / "design"
    d.mkdir(parents=True)
    x = np.random.default_rng(3).normal(0.02, 0.05, 300)
    vrp = np.concatenate([x, [np.nan] * 5])
    pd.DataFrame({"at": range(len(vrp)), "vrp": vrp}).to_csv(d / "vrp.csv", index=False)
    y = np.random.default_rng(4).normal(0.1, 0.3, 50)
    rows = [{"at": i, "rule_kind": "interval", "rule_value": 4, "mult": 1.0, "ticks": 1, "status": "ok",
             "pnl_norm": v} for i, v in enumerate(y)]
    rows += [{"at": 50 + i, "rule_kind": "interval", "rule_value": 4, "mult": 1.0, "ticks": 1, "status": "missing",
              "pnl_norm": np.nan} for i in range(50)]
    rows += [{"at": i, "rule_kind": "interval", "rule_value": 4, "mult": 2.0, "ticks": 1, "status": "ok",
              "pnl_norm": 99.0} for i in range(5)]
    rows += [{"at": i, "rule_kind": "band", "rule_value": 0.1, "mult": 1.0, "ticks": 1, "status": "ok",
              "pnl_norm": -99.0} for i in range(5)]
    pd.DataFrame(rows).to_csv(d / "straddles_hedge.csv", index=False)
    pd.DataFrame({"rule_kind": ["interval", "band"], "rule_value": [4, 0.1], "chosen": [True, False]}).to_csv(
        d / "hedge_rules.csv", index=False)
    pd.DataFrame({"endpoint": ["vrp", "straddle"], "delta": [0.03, 0.1], "mde": [0.004, 0.02]}).to_csv(
        d / "power.csv", index=False)
    pd.DataFrame({"endpoint": ["vrp", "straddle"],
                  "primary_method": ["nonoverlap_t_lower", "stationary_bootstrap_lower"]}).to_csv(
        d / "inference.csv", index=False)
    assert prereg_power.m_holdout(348) == 12 and prereg_power.m_holdout(330) == 11
    assert prereg_power.main() == d / "power_matched.csv"
    pm = pd.read_csv(d / "power_matched.csv").set_index("endpoint")
    assert pm.at["vrp", "m_calendar"] == 12 and pm.at["vrp", "n_design"] == 300
    assert pm.at["vrp", "n_design_days"] == 305 and pm.at["vrp", "m_expected"] == 11  # floor(12 * 300 / 305)
    assert pm.at["vrp", "mde_matched"] == pytest.approx(
        (sps.t.ppf(0.95, 10) + sps.t.ppf(0.80, 10)) * np.std(x, ddof=1) / math.sqrt(11), rel=1e-9)
    assert pm.at["vrp", "mde_matched"] == pm.at["vrp", "mde_nonoverlap_t_lower"]
    assert pm.at["vrp", "mde_stationary_bootstrap_lower"] == pytest.approx(0.004)
    # straddle: 100 design starts for the chosen rule at 1x, 50 ok and 50 missing -> half finite -> m_expected 6
    assert pm.at["straddle", "n_design"] == 50 and pm.at["straddle", "n_design_days"] == 100
    assert pm.at["straddle", "design_finite_share"] == pytest.approx(0.5) and pm.at["straddle", "m_expected"] == 6
    assert pm.at["straddle", "mde_matched"] == pytest.approx(0.02)
    assert pm.at["straddle", "mde_nonoverlap_t_lower"] == pytest.approx(
        (2.0150484 + 0.9195438) * np.std(y, ddof=1) / math.sqrt(6), rel=1e-6)  # t.ppf .95/.80, df 5
    assert prereg_power.m_expected(12, 6, 12) == 6 and prereg_power.m_expected(12, 1, 330) == 2
    assert np.isnan(prereg_power.mde_nonoverlap_t(1.0, 1))
    assert 2.6714148 * np.std(x, ddof=1) / math.sqrt(12) < pm.at["vrp", "mde_nonoverlap_t_lower"]
