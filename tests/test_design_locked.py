"""Lock coverage for scripts/run_design.py: every stage runs in smoke mode on a synthetic store, holdout locked."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volsurface import black76, mfiv, periods
from volsurface.periods import HoldoutLocked
from volsurface.snapshot import perp_at
from volsurface.ssvi import SSVIParams

_SPEC = importlib.util.spec_from_file_location(
    "run_design", Path(__file__).resolve().parents[1] / "scripts" / "run_design.py")
run_design = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_design)

YEAR_S = 365 * 86400
SIGMA = 0.6
PLANTED = SSVIParams(theta={0.01: SIGMA**2 * 0.01, 1.0: SIGMA**2}, rho=-0.3, eta=0.4, gamma=0.5)
UTC = "UTC"
CANDLES_FROM = pd.Timestamp("2024-10-20", tz=UTC)  # USDC history for HAR
MARKET_FROM = pd.Timestamp("2024-11-30", tz=UTC)  # perp, futures, trades, DVOL, funding
TRADES_TO = pd.Timestamp("2024-12-14", tz=UTC)  # two weeks of option prints
STORE_TO = pd.Timestamp("2025-01-14", tz=UTC)  # outcomes: RV windows and straddle expiries
EXPIRIES = [pd.Timestamp(d, tz=UTC) + pd.Timedelta(hours=8) for d in ("2024-12-27", "2025-01-10", "2025-01-31")]
FUTURES = {"BTC-27DEC24": EXPIRIES[0], "BTC-31JAN25": EXPIRIES[2]}


def _write(root, sub, day, df):
    d = root / periods.split_of(day) / sub
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / f"{day.date()}.parquet")


def _by_day(root, sub, df, lo, hi):
    days = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.normalize()
    for day in pd.date_range(lo, hi, freq="D"):
        _write(root, sub, day, df[(days == day).to_numpy()].reset_index(drop=True))


def _name(e, K, kind):
    return f"BTC-{e.day}{e.strftime('%b').upper()}{e.strftime('%y')}-{int(K)}-{kind}"


def _trades(perp: pd.Series, rng) -> pd.DataFrame:
    """Prints priced off the planted SSVI at F = the perp close each print sees, in (H-1h, H] for H = 08:00 and 09:00
    of every day; buys above and sells below a mark 2% away, so the spread proxy is positive."""
    rows, seq = [], 0
    for day in pd.date_range(MARKET_FROM, TRADES_TO, freq="D"):
        for hour in (8, 9):
            for m in (50, 30, 10):
                ts = day + pd.Timedelta(hours=hour, minutes=-m)
                ms = int(ts.timestamp() * 1000)
                F = float(perp_at(perp, ms)[0])
                for e in EXPIRIES:
                    T = (e - ts).total_seconds() / YEAR_S
                    if T < 2.5 / 365:
                        continue
                    half = 2 * SIGMA * math.sqrt(T)
                    for K in sorted({round(F * math.exp(k), -3) for k in np.linspace(-half, half, 11)}):
                        k = math.log(K / F)
                        kind = "C" if K >= F else "P"
                        sig = math.sqrt(float(PLANTED.w(k, T)) / T)
                        px = float(black76.price_coin(F, K, T, sig, kind))
                        for side in ("buy", "sell"):
                            seq += 1
                            s = 1.0 if side == "buy" else -1.0
                            rows.append({"amount": 1.0, "contracts": 1.0, "direction": side, "index_price": F,
                                         "instrument_name": _name(e, K, kind), "iv": 100 * sig,
                                         "mark_price": px * (1 - 0.02 * s), "price": px, "tick_direction": 0,
                                         "timestamp": ms + int(rng.integers(0, 1000)), "trade_id": str(seq),
                                         "trade_seq": seq, "block_trade_id": None, "combo_id": None, "expiry": e,
                                         "strike": float(K), "opt_kind": kind})
    df = pd.DataFrame(rows)
    for c in ("block_trade_id", "combo_id", "opt_kind"):
        df[c] = df[c].astype("string")
    return df


def build_store(root: Path) -> None:
    rng = np.random.default_rng(7)
    grid = pd.date_range(CANDLES_FROM, STORE_TO + pd.Timedelta(days=1), freq="5min", inclusive="left")
    dt = 5 / (365 * 24 * 60)
    z = rng.standard_normal(len(grid))
    close = 100_000.0 * np.exp(np.cumsum(SIGMA * math.sqrt(dt) * z - 0.5 * SIGMA**2 * dt))
    ms = grid.as_unit("ms").asi8
    candles = pd.DataFrame({"timestamp": ms, "open": close, "high": close, "low": close, "close": close,
                            "volume": 1.0, "cost": 1.0})
    _by_day(root, "candles/BTC_USDC", candles, CANDLES_FROM, STORE_TO)
    mkt = candles[candles["timestamp"] >= int(MARKET_FROM.timestamp() * 1000)]
    _by_day(root, "candles/BTC-PERPETUAL", mkt, MARKET_FROM, STORE_TO)
    for name, e in FUTURES.items():
        _by_day(root, f"candles/{name}", mkt[mkt["timestamp"] < int(e.timestamp() * 1000)], MARKET_FROM,
                min(e.normalize(), STORE_TO))
    perp = pd.Series(close, index=ms)
    _by_day(root, "trades/BTC/option", _trades(perp, rng), MARKET_FROM, TRADES_TO)

    hours = pd.date_range(MARKET_FROM, STORE_TO + pd.Timedelta(hours=23), freq="h")
    hms = hours.as_unit("ms").asi8
    dvol = 100 * math.sqrt(mfiv.variance_at(PLANTED, 30 / 365, 1.0)[0])
    _by_day(root, "dvol/BTC", pd.DataFrame({"timestamp": hms, "open": dvol, "high": dvol, "low": dvol,
                                            "close": dvol}), MARKET_FROM, TRADES_TO)
    _by_day(root, "funding/BTC", pd.DataFrame({"timestamp": hms, "index_price": 1e5, "prev_index_price": 1e5,
                                               "interest_8h": 8e-5, "interest_1h": 1e-5}), MARKET_FROM, STORE_TO)
    for e in EXPIRIES[:2]:
        D = float(perp_at(perp, int(e.timestamp() * 1000))[0])
        _write(root, "delivery/BTC", e.normalize(),
               pd.DataFrame({"date": [str(e.date())], "delivery_price": [D], "currency": ["BTC"]}))


def test_smoke_run_covers_every_stage_with_holdout_locked(locked, monkeypatch):
    assert not periods.is_unlocked()
    root = locked / "data"
    monkeypatch.setenv("VOLSURFACE_DATA", str(root))
    build_store(root)
    out = locked / "results"
    assert run_design.main(smoke=True, out=out) == 0
    for files in run_design.OUTPUTS.values():
        for f in files:
            assert (out / f).exists(), f
    assert not (out / "dvol_investigation.md").exists()
    sel = pd.read_csv(out / "selection_summary.csv")
    assert sel["chosen"].sum() == 1 and len(sel) == 12
    assert np.isfinite(sel["median_oos_common"]).all() and not sel["excluded"].any()
    assert (sel["exclusion_rule"] == run_design.EXCLUSION_RULE).all()
    key = sel.loc[sel["chosen"], "cfg"].iloc[0]
    vrp = pd.read_csv(out / "vrp.csv")
    assert np.isfinite(vrp["vrp"]).all() and (vrp["gap"].abs() < run_design.DVOL_GATE).all()
    assert (vrp["cfg"] == key).all() and (pd.read_csv(out / "snapshots_hourly.csv")["cfg"] == key).all()
    man = __import__("json").loads((out / "cache" / "BTC" / "manifest.json").read_text())
    assert man["hourly_cfg"] == key and man["code_sha256"] == run_design.code_sha256() and man["git_head_info"]
    hedge = pd.read_csv(out / "straddles_hedge.csv")
    assert (hedge["status"] == "ok").all() and len(hedge) == 3 * 6
    assert np.isfinite(hedge["funding_pnl_norm"]).all()
    rules = pd.read_csv(out / "hedge_rules.csv")
    assert rules["chosen"].sum() == 1 and (rules["n_common"] == 3).all()
    costs = pd.read_csv(out / "straddles_costs.csv")
    assert (costs["status"] == "ok").all() and len(costs) == 3 * 3
    models = pd.read_csv(out / "models_summary.csv")
    assert set(models["model"]) == {"ssvi", "svi", "sabr", "spline"}
    inf = pd.read_csv(out / "inference.csv")
    assert set(inf["primary_method"]) <= {"nonoverlap_t_lower", "stationary_bootstrap_lower"}
    assert {"lag1_vrp", "phi_calibrated_overlap30", "coverage_overlap30", "coverage_ar1_raw_lag1"} <= set(inf)
    power = pd.read_csv(out / "power.csv").set_index("endpoint")
    assert power.at["vrp", "n_holdout"] == run_design.n_holdout()
    har = pd.read_csv(out / "har_qlike.csv")
    assert np.isfinite(har["qlike_har"]).all()
    # resume: a second call skips every stage (outputs exist) and still passes the gate
    assert run_design.main(smoke=True, out=out) == 0


def test_gate_stops_before_hedge(locked, tmp_path):
    plan = run_design.make_plan(smoke=True, out=tmp_path / "r")
    plan.out.mkdir(parents=True)
    pd.DataFrame({"at": [str(s) for s in plan.starts], "var30": 0.36, "dvol": 50.0, "gap": 10.0, "rv": 0.3,
                  "vrp": 0.06, "src1": "future", "src2": "interp", "reason": "", "beyond_share": 0.01,
                  "var30_3sd": 0.35, "var30_5sd": 0.37}).to_csv(plan.out / "vrp.csv", index=False)
    assert run_design.main(smoke=True, stages=["hedge"], out=tmp_path / "r") == run_design.EXIT_GATE
    assert (plan.out / "dvol_investigation.md").exists()
    assert not (plan.out / "straddles_hedge.csv").exists()


def test_full_plan_stays_in_design():
    plan = run_design.make_plan(smoke=False, out=Path("/nonexistent"))
    run_design.check_plan(plan)
    assert max(plan.starts).normalize() == periods.DESIGN_LAST_START
    assert max(plan.snapshot_hours) <= periods.DESIGN_OUTCOME_END
    assert max(plan.starts) + pd.Timedelta(days=periods.MAX_OUTCOME_DAYS) <= periods.DESIGN_OUTCOME_END
    assert len(plan.select_hours) == 4 * len(plan.starts)
    assert {t.hour for t in plan.select_hours} == {2, 8, 14, 20}
    assert run_design.n_holdout() == (periods.HOLDOUT_LAST_START - periods.HOLDOUT_START).days + 1


def test_check_plan_rejects_holdout_range():
    plan = run_design.make_plan(smoke=False, out=Path("/nonexistent"))
    plan.starts = [*plan.starts, periods.HOLDOUT_START + pd.Timedelta(hours=8)]
    with pytest.raises(ValueError):
        run_design.check_plan(plan)


def _sel_df(n_hours, scored):
    """selection_hourly-like frame: cfg -> (rmse, set of hours where it scored)."""
    rows = []
    for k, (rmse, hrs) in scored.items():
        for h in range(n_hours):
            rows.append({"at": pd.Timestamp("2025-01-01", tz=UTC) + pd.Timedelta(hours=h), "cfg": k,
                         "oos_ssvi": rmse + 1e-4 * (h % 3) if h in hrs else float("nan")})
    return pd.DataFrame(rows)


def test_selection_excludes_cfgs_scoring_on_fewer_than_95pct_of_hours():
    full, most = set(range(100)), set(range(94))  # 94 < 0.95 x 100: excluded although its RMSE is lowest
    df = _sel_df(100, {"a": (0.02, full), "b": (0.01, most), "c": (0.03, set(range(96)))})
    best, med, keep = run_design.select_cfg(df, ["a", "b", "c"])
    assert keep == ["a", "c"] and best == "a"
    assert np.isnan(med["b"]) and med["a"] < med["c"]
    # with b at 95 hours it survives and wins, compared on the 95 hours all three scored
    df = _sel_df(100, {"a": (0.02, full), "b": (0.01, set(range(95))), "c": (0.03, set(range(96)))})
    best, med, keep = run_design.select_cfg(df, ["a", "b", "c"])
    assert keep == ["a", "b", "c"] and best == "b" and len(run_design._common(df, keep)) == 95


@pytest.mark.parametrize("phi", [0.2, 0.6])
def test_calibrate_phi_recovers_planted_phi_on_average(phi):
    """Design-like series (n = 330 overlapping 30-day means of a daily AR(1)): the calibration of each one's SAMPLE
    lag-1 recovers the planted phi on average (matching the population lag-1 instead understates it)."""
    n, overlap = 330, 30
    rng = np.random.default_rng(123)
    got = []
    for _ in range(40):
        e = rng.standard_normal((1, run_design.PHI_CAL_BURN + n + overlap - 1))
        z = run_design.lfilter([1.0], [1.0, -phi], e, axis=1)[0, run_design.PHI_CAL_BURN:]
        m = pd.Series(z).rolling(overlap).mean().dropna().to_numpy()
        got.append(run_design.calibrate_phi(run_design.lag1(m), n)[0])
    assert np.mean(got) == pytest.approx(phi, abs=0.06)
    assert run_design.calibrate_phi(0.5, n) == (0.0, pytest.approx(run_design.calibrate_phi(0.5, n)[1]))
    assert run_design.calibrate_phi(float("nan"), n)[0] == 0.0


def test_calibrate_phi_targets_sample_not_population_lag1():
    n = 330
    phi, achieved = run_design.calibrate_phi(0.97, n)
    e = np.random.default_rng(0).standard_normal((1, run_design.PHI_CAL_BURN + 200_000))
    assert run_design._mean_sample_lag1(phi, e, 30) > 0.97 + 0.005  # population lag-1 at that phi is higher
    assert achieved == pytest.approx(0.97, abs=1e-6)


def test_code_sha256_needs_no_git_and_tracks_content(tmp_path):
    repo = Path(run_design.SCRIPT_REPO)
    for rel in [*(p.relative_to(repo) for p in (repo / "src" / "volsurface").rglob("*.py")),
                Path("scripts/run_design.py"), Path("configs/candidates.yaml")]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes((repo / rel).read_bytes())
    assert not (tmp_path / ".git").exists()
    assert run_design.code_sha256(tmp_path) == run_design.code_sha256()
    (tmp_path / "src" / "volsurface" / "ledger.py").write_text("# changed\n", encoding="utf-8")
    assert run_design.code_sha256(tmp_path) != run_design.code_sha256()


def test_cache_manifest_mismatch_refuses_unless_cleared(locked, tmp_path):
    plan = run_design.make_plan(smoke=True, out=tmp_path / "r")
    run_design.check_cache(plan)
    m = __import__("json").loads((plan.cache / "manifest.json").read_text())
    (plan.cache / "junk.pkl").write_bytes(b"x")
    (plan.cache / "manifest.json").write_text(__import__("json").dumps({**m, "git_head_info": "other"}))
    run_design.check_cache(plan)  # git HEAD is informational only
    (plan.cache / "manifest.json").write_text(__import__("json").dumps({**m, "code_sha256": "0" * 64}))
    with pytest.raises(RuntimeError, match="clear-cache"):
        run_design.check_cache(plan)
    plan.out.mkdir(parents=True, exist_ok=True)
    for files in run_design.OUTPUTS.values():
        for f in files:
            (plan.out / f).write_text("x")
    run_design.check_cache(plan, clear=True)
    assert not (plan.cache / "junk.pkl").exists()
    gone = {"snapshots", *run_design.downstream("snapshots")}
    for st, files in run_design.OUTPUTS.items():
        for f in files:
            assert (plan.out / f).exists() == (st not in gone), f
    run_design.check_cache(plan)  # fresh manifest matches
    run_design.stamp_hourly_cfg(plan, run_design.SnapshotCfg(1, 5.0, True))
    with pytest.raises(RuntimeError, match="clear-cache"):
        run_design.stamp_hourly_cfg(plan, run_design.SnapshotCfg(3, 5.0, True))


def _prereqs(out, plan, vrp_cfg="w1_c5_da", snapshots=True):
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"cfg": ["w1_c5_da"], "window_h": [1], "weight_cap": [5.0], "direction_aware": [True],
                  "chosen": [True]}).to_csv(out / "selection_summary.csv", index=False)
    pd.DataFrame({"at": [str(s) for s in plan.starts], "var30": 0.36, "dvol": 60.0, "gap": 0.0, "rv": 0.3,
                  "vrp": 0.06, "reason": "", "cfg": vrp_cfg}).to_csv(out / "vrp.csv", index=False)
    if snapshots:
        pd.DataFrame({"at": [str(plan.starts[0])], "cfg": ["w1_c5_da"]}).to_csv(out / "snapshots_hourly.csv",
                                                                               index=False)


@pytest.mark.parametrize("stage", ["var30", "hedge", "costs", "power"])
def test_stages_require_hourly_snapshots(locked, tmp_path, stage):
    out = tmp_path / "r"
    plan = run_design.make_plan(smoke=True, out=out)
    _prereqs(out, plan, snapshots=False)
    if stage == "var30":
        (out / "vrp.csv").unlink()
    with pytest.raises(RuntimeError, match="snapshots"):
        run_design.main(smoke=True, stages=[stage], out=out)


def test_stage_refuses_vrp_built_with_another_cfg(locked, tmp_path):
    out = tmp_path / "r"
    plan = run_design.make_plan(smoke=True, out=out)
    _prereqs(out, plan, vrp_cfg="w6_c20_nd")
    with pytest.raises(RuntimeError, match="w6_c20_nd"):
        run_design.main(smoke=True, stages=["power"], out=out)


def test_stage_refuses_when_hourly_cache_manifest_lacks_cfg(locked, tmp_path):
    out = tmp_path / "r"
    plan = run_design.make_plan(smoke=True, out=out)
    _prereqs(out, plan)  # snapshots_hourly.csv and vrp.csv stamped, but the (fresh) cache never built that cfg
    with pytest.raises(RuntimeError, match="snapshots stage"):
        run_design.main(smoke=True, stages=["power"], out=out)


def test_dependency_map():
    assert run_design.downstream("models") == [] and run_design.downstream("fwdsens") == []
    assert run_design.downstream("select") == [s for s in run_design.STAGES if s != "select"]
    assert run_design.downstream("var30") == ["gate", "hedge", "costs", "power", "inference", "terciles", "har",
                                              "funding"]
    assert run_design.downstream("costs") == ["funding"]
    assert set(run_design.DEPENDS) == set(run_design.STAGES)


@pytest.mark.parametrize("stage", ["var30", "models", "select"])
def test_running_a_stage_invalidates_downstream_outputs(locked, tmp_path, stage):
    plan = run_design.make_plan(smoke=True, out=tmp_path / "r")
    plan.out.mkdir(parents=True)
    for files in run_design.OUTPUTS.values():
        for f in files:
            (plan.out / f).write_text("x")
    run_design.invalidate(plan, stage)
    after = run_design.downstream(stage)
    for st, files in run_design.OUTPUTS.items():
        for f in files:
            assert (plan.out / f).exists() == (st not in after), f


def _hedge_df(ok_counts):
    rows = []
    starts = [pd.Timestamp("2025-01-01 08:00", tz=UTC) + pd.Timedelta(days=i) for i in range(100)]
    for (kind, val), (n_ok, pnl) in ok_counts.items():
        for i, s in enumerate(starts):
            ok = i < n_ok
            rows.append({"at": str(s), "rule_kind": kind, "rule_value": val, "status": "ok" if ok else "missing",
                         "pnl_norm": pnl + 0.001 * (i % 5) if ok else float("nan")})
    return pd.DataFrame(rows)


def test_hedge_rules_exclusion_and_common_starts():
    rules = [run_design.straddle.HedgeRule("interval", 1), run_design.straddle.HedgeRule("interval", 4),
             run_design.straddle.HedgeRule("band", 0.1)]
    df = _hedge_df({("interval", 1): (100, 0.10), ("interval", 4): (94, 0.50), ("band", 0.1): (96, 0.20)})
    s, keep, common = run_design.rank_rules(df, rules)
    assert keep == [rules[0], rules[2]] and len(common) == 96
    r4 = s.set_index("rule_value").loc[4]
    assert r4["excluded"] and np.isnan(r4["median_pnl_norm_common"])
    assert s.loc[s["chosen"], "rule_kind"].tolist() == ["band"]
    s, keep, common = run_design.rank_rules(_hedge_df({("interval", 1): (0, 0.1), ("interval", 4): (0, 0.1),
                                                        ("band", 0.1): (0, 0.1)}), rules)
    assert not common and not s["chosen"].any()


def test_holdout_read_propagates_out_of_main(locked, tmp_path, monkeypatch):
    monkeypatch.setenv("VOLSURFACE_DATA", str(tmp_path / "data"))
    real = run_design.make_plan

    def leaky(*a, **k):
        plan = real(*a, **k)
        plan.select_hours = [*plan.select_hours, periods.HOLDOUT_START + pd.Timedelta(hours=8)]
        return plan

    monkeypatch.setattr(run_design, "make_plan", leaky)
    monkeypatch.setattr(run_design, "check_plan", lambda plan: None)
    with pytest.raises(HoldoutLocked):
        run_design.main(smoke=True, stages=["select"], out=tmp_path / "r")
