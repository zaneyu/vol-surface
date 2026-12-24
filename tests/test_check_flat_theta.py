"""Pins the numbers in RESULTS.md, "Flaw found after the holdout: flat theta", to the committed CSVs."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volsurface import black76, ssvi, stats

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("check_flat_theta", ROOT / "scripts" / "check_flat_theta.py")
check = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(check)

BTC, ETH = ROOT / "results" / "holdout" / "BTC", ROOT / "results" / "holdout" / "ETH"
NINE = ["2026-02-21", "2026-03-01", "2026-05-03", "2026-05-30", "2026-05-31", "2026-07-26", "2026-08-02",
        "2026-08-30", "2026-10-25"]


@pytest.fixture(scope="module")
def btc():
    return check.load(BTC, "interval", 24)


def _days(index):
    return [a[:10] for a in index]


def test_atm_vol_falls_as_one_over_root_T_past_the_last_expiry():
    p = ssvi.SSVIParams({0.02: 0.25 * 0.02, 0.04: 0.25 * 0.04}, -0.2, 0.5, 0.4)  # flat 50% ATM vol where fitted
    vol = [float(np.sqrt(p.w(0.0, T) / T)) for T in (0.03, 0.04, 0.16)]
    assert vol == pytest.approx([0.5, 0.5, 0.25])


def test_entry_vol_inverts_the_straddle_price():
    premium = 70_000 * sum(black76.price_coin(70_000, 71_000, 0.07, 0.42, k) for k in "CP")
    assert check.entry_vol(70_000, 71_000, 0.07, premium) == pytest.approx(0.42)


def test_btc_flagged_starts(btc):
    bad = btc[btc["flagged"]]
    assert btc["ratio"].count() == 185
    assert _days(bad.index) == NINE
    assert set(bad["vrp_reason"]) == {"no_bracket"} and bad["vrp"].isna().all()
    # any cutoff between these two flags the same nine
    assert bad["ratio"].max() == pytest.approx(0.621, abs=5e-4)
    assert btc.loc[~btc["flagged"], "ratio"].min() == pytest.approx(0.880, abs=5e-4)


def test_btc_means_with_and_without(btc):
    published = json.loads((BTC / "summary.json").read_text())["secondary"]
    full, rest = check.summary(btc), check.summary(check.without_flagged(btc))
    for key, name in (("n", "n"), ("mean", "mean"), ("m", "m"), ("window_mean", "window_mean"), ("lower", "lower")):
        assert full[key] == pytest.approx(published[name])
    assert _days(btc.index[::30][btc["flagged"].iloc[::30]]) == ["2026-03-01", "2026-05-30"]
    assert (rest["n"], rest["m"]) == (176, 10)
    assert [rest[k] for k in ("mean", "window_mean", "lower")] == pytest.approx([0.001, -0.032, -0.220], abs=5e-4)
    mde = check.mde_at(published["mde"], 12, 10)
    assert mde == pytest.approx(0.243, abs=5e-4)
    assert stats.decide(rest["lower"], mde, published["delta"]) == published["decision"] == "underpowered"


def test_btc_other_reported_numbers(btc):
    bad = btc.index[btc["flagged"]]
    s = pd.read_csv(BTC / "straddles_hedge.csv").query("status == 'ok'")
    rules = s[~s["at"].isin(bad)].groupby(["rule_kind", "rule_value"])["pnl_norm"].mean()
    assert rules[("interval", 1)] == rules.min() == pytest.approx(-0.073, abs=5e-4)
    assert (rules < 0).sum() == 5 and rules.idxmax() == ("interval", 24)
    ok = btc[(btc["status"] == "ok") & ~btc["flagged"]]
    assert (ok["attr_volga"] / ok["premium_usd"]).mean() == pytest.approx(-0.796, abs=5e-4)
    assert (ok["attr_residual"] / ok["premium_usd"]).mean() == pytest.approx(0.217, abs=5e-4)
    assert ok["matched_vrp"].mean() == pytest.approx(-0.021, abs=5e-4)
    gap = pd.read_csv(BTC / "entry_gap.csv").set_index("at")["gap_frac_of_leg_premium"].dropna()
    assert _days(gap.index.intersection(bad)) == ["2026-03-01", "2026-05-30", "2026-08-02"]
    assert gap[gap.index.isin(bad)].tolist() == pytest.approx([-1.03, -1.29, -1.35], abs=5e-3)
    assert gap[~gap.index.isin(bad)].min() == pytest.approx(-0.080, abs=5e-4)
    assert gap[~gap.index.isin(bad)].mean() == pytest.approx(-0.002, abs=5e-4)


def test_eth_and_design():
    eth = check.load(ETH, "band", 0.05)
    full, rest = check.summary(eth), check.summary(check.without_flagged(eth))
    assert (eth["flagged"].sum(), full["n"], full["m"], rest["m"]) == (36, 176, 12, 8)
    assert set(eth.loc[eth["flagged"], "vrp_reason"]) == {"no_bracket"}
    assert [full[k] for k in ("mean", "window_mean", "lower")] == pytest.approx([-0.443, -1.008, -1.954], abs=5e-4)
    assert [rest[k] for k in ("mean", "window_mean", "lower")] == pytest.approx([-0.043, -0.045, -0.176], abs=5e-4)
    btc_design = check.load(ROOT / "results" / "design", "interval", 24)
    eth_design = check.load(ROOT / "results" / "design" / "eth", "band", 0.05)
    assert (btc_design["flagged"].sum(), btc_design["ratio"].count()) == (0, 174)
    assert (eth_design["flagged"].sum(), eth_design["ratio"].count()) == (5, 174)
    assert eth_design["flagged"].iloc[::30].sum() == 1
