"""Tests of the phase C inputs table and of the scoring (`report_ground.py`, `inputs_ground.py`): synthetic cases with known answers, and the frozen inputs when they exist."""

import re

import numpy as np
import pytest

from analyses.motion.model import inputs_ground as ig
from analyses.motion.model import numbers as nb
from analyses.motion.model import report_ground as rg
from analyses.motion.model import simulate as sm


def test_groups_are_disjoint_and_the_test_group_holds_no_input():
    names = [p for g in rg.GROUPS.values() for p in g]
    assert len(names) == len(set(names))
    assert "RateTbOpen" in rg.GROUPS["input"] and "PZeroOpenTenKm" in rg.GROUPS["input"]
    for p in ("AlphaFlightNineThreeFiveZero", "ShareRet", "ShareBtw", "RateTbRet", "HalfCrossMinRet", "RetraceOneDiffAll", "ReachShareFiveZeroKmOpen"):
        assert p in rg.GROUPS["test"]


def test_measures_are_differences_for_alpha_and_shares_and_log_ratios_for_rates():
    assert rg.measure("AlphaFlightNineThreeFiveZero", 0.60, 0.65) == pytest.approx(-0.05)
    assert rg.measure("ShareRet", 30.0, 43.0) == pytest.approx(-13.0)  # points
    assert rg.measure("ReachShareFiveZeroKmOpen", 0.40, 0.30) == pytest.approx(10.0)  # a fraction, in points
    assert rg.measure("RateTbRet", 2.0, 8.0) == pytest.approx(np.log(0.25))
    assert rg.measure("RateTbRet", 0.0, 8.0) is None and rg.measure("RateTbRet", np.nan, 8.0) is None


def test_rows_of_marks_the_value_of_the_data_as_inside_with_zero_measure():
    M = nb.macros()
    metrics = {p + c: M[p + c] for g in rg.GROUPS.values() for p in g for c in ("LL", "LM", "HM") if p + c in M}
    rows = rg.rows_of(metrics, {})
    assert rows
    for n, r in rows.items():
        assert r["measure"] == pytest.approx(0.0, abs=1e-9) and r["close"]
        if r["data_band"] is not None:
            assert r["inside_data_band"] in (True, False)


def test_contrast_is_the_difference_between_terrains_and_flags_the_sign():
    rows = {"AlphaFlightNineThreeFiveZeroLL": {"model": 0.9, "data": 0.97}, "AlphaFlightNineThreeFiveZeroHM": {"model": 0.5, "data": 0.33},
            "RateTbRetLL": {"model": 1.0, "data": 6.0}, "RateTbRetHM": {"model": 2.0, "data": 2.5}}
    c = rg.contrasts(rows)
    a = c["AlphaFlightNineThreeFiveZero"]
    assert a["model"] == pytest.approx(-0.4) and a["data"] == pytest.approx(-0.64) and a["same_sign"] and not a["within_25pct"]
    r = c["RateTbRet"]
    assert r["model"] == pytest.approx(np.log(2.0)) and r["data"] == pytest.approx(np.log(2.5 / 6.0)) and not r["same_sign"]


def test_effects_of_an_ingredient_are_the_shifts_beyond_the_tolerance():
    def run(a, s):
        return {"rows": {"ShareRetLL": {"group": "test", "kind": "points", "measure": s, "measure_model_band": None},
                         "AlphaFlightNineThreeFiveZeroLL": {"group": "test", "kind": "diff", "measure": a, "measure_model_band": [a - 0.01, a + 0.01]}}}
    runs = {"g4": run(0.0, 1.0), "g_loo_home": run(0.30, -20.0), "g_loo_bend": run(0.01, 2.0)}
    e = rg.effects(runs)
    assert set(e["homing"]) == {"ShareRetLL", "AlphaFlightNineThreeFiveZeroLL"}
    assert e["bending"] == {}  # shifts of 0.01 and 1 point stay under the tolerances


# ------------------------------------------------------------------------------------------------------------ the frozen inputs
need_inputs = pytest.mark.skipif(not ((nb.LOCAL / "outward_legs.json").exists() and (nb.LOCAL / "calibration_ground.json").exists()), reason="frozen ground inputs not built")


@need_inputs
def test_ground_inputs_are_sane_for_the_three_terrains():
    I = ig.terrain_inputs_ground("all")
    M = nb.macros()
    for code, t in I.items():
        P = t["P"]
        assert len(P) == 17 and P[sm.VBAR] == pytest.approx(M[f"MeanSpeed{code}"]) and P[sm.ELL_PHI] > 1e17 and P[sm.KAPPA_H] > 0 and P[sm.T_H] < 0
        assert t["legS"][0] == 1.0 and np.all(np.diff(t["legS"]) <= 1e-12) and np.all(np.diff(t["legx"]) > 0)
        assert t["q_T"] == pytest.approx(1 - M[f"ShareOpen{code}"] / 100)
        assert P[sm.S_END] == t["legS"][-1] and P[sm.X_END] == t["legx"][-1] and P[sm.TAIL_P] > 0


def test_open_vs_all_pairs_the_two_runs_by_observable():
    row = lambda m: {"group": "test", "kind": "diff", "model": m, "data": 0.5, "measure": m - 0.5}
    runs = {"g4": {"rows": {"AlphaFlightNineThreeFiveZeroLL": row(0.9)}}, "g4_open": {"rows": {"AlphaFlightNineThreeFiveZeroLL": row(0.95)}}}
    out = rg.open_vs_all(runs)["AlphaFlightNineThreeFiveZeroLL"]
    assert out["all_outward"] == 0.9 and out["open_only"] == 0.95 and out["measure_open"] == pytest.approx(0.45)
    assert rg.open_vs_all({"g4": runs["g4"]}) is None


# ------------------------------------------------------------------------------------------------------------ data values come from the current motion macros; the macros of the model paper
TARGETS = rg.OUT / "targets_ground.json"
if not TARGETS.exists():
    TARGETS = rg.SHARED / "targets_ground.json"
need_targets = pytest.mark.skipif(not TARGETS.exists(), reason="frozen targets_ground.json not built")


@need_targets
def test_frozen_data_values_and_bands_are_the_current_motion_macros():
    import json

    res = json.loads(TARGETS.read_text())
    M = nb.macros()
    n = 0
    for run, r in res["runs"].items():
        for name, row in r["rows"].items():
            v, lo, hi = M.get(name), M.get(name + "Lo"), M.get(name + "Hi")
            assert (row["data"] is None if v is None else row["data"] == pytest.approx(v)) and (row["data_band"] is None if lo is None else row["data_band"] == pytest.approx([lo, hi])), (run, name)
            n += 1
    assert n > 100
    import hashlib

    assert res["params"]["motion_numbers_sha256"] == hashlib.sha256(nb.TEX.read_bytes()).hexdigest()
    assert res["runs"]["g4"]["rows"]["AlphaFlightNineThreeFiveZeroHM"]["data_band"] == pytest.approx([M["AlphaFlightNineThreeFiveZeroHMLo"], M["AlphaFlightNineThreeFiveZeroHMHi"]])


@need_targets
def test_model_numbers_ground_tex_is_the_generator_output_of_the_frozen_targets():
    import json

    res = json.loads(TARGETS.read_text())
    written = {m: v for m, v in re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", rg.TEX.read_text())}
    rows = rg.tex_lines(res)
    assert len(rows) > 300 and len(written) == len(rows)
    for name, val, _ in rows:
        assert written[name] == val, name


def test_tex_lines_carry_break_speed_eta_outward_rates_and_the_frame_counts():
    cell = lambda r: {"flights": 10, "rate_per_100km": {"value": r, "band": [r - 0.1, r + 0.1]}, "legs": {}}
    inputs = {c: {"outward": {"open": cell(0.1), "nonopen": cell(2.6), "all": cell(0.15)}, "calibrated": {"kappa": 3.0}, "break_speed_ground": 4.16, "eta_median_nonopen": 0.55} for c in ("LL", "LM", "HM")}
    avg = {c: {"air": {"flights": 5, "turnbacks": 1927, "km_after": 111325.0, "rate_per_100km": 1.731, "rate_band": [1.6, 1.8]},
               "ground": {"flights": 5, "turnbacks": 291, "km_after": 194609.0, "rate_per_100km": 0.15, "rate_band": [0.1, 0.2]}} for c in ("LL", "LM", "HM")}
    rows = {n: v for n, v, _ in rg.tex_lines({"runs": {}, "inputs": inputs, "air_vs_ground": avg})}
    assert rows["MGBreakSpeedLL"] == "4.16" and rows["MGEtaMedianHM"] == "0.55"
    assert rows["MGOutwardRateOpenLL"] == "0.1" and rows["MGOutwardRateNonopenLM"] == "2.6" and rows["MGOutwardRateAllHM"] == "0.15"
    assert rows["MGFrameAirTbCountLL"] == "1927" and rows["MGFrameGroundTbCountLL"] == "291" and rows["MGFrameAirKmLL"] == "111325" and rows["MGFrameAirTbRateLLLo"] == "1.6"
    assert all(re.fullmatch(r"[A-Za-z]+", n) for n in rows)


@need_targets
def test_new_macros_are_the_numbers_of_the_frozen_inputs():
    import json

    res = json.loads(TARGETS.read_text())
    rows = {n: v for n, v, _ in rg.tex_lines(res)}
    brk, eta, legs = nb.frozen("break_speed.json"), nb.frozen("eta.json"), nb.frozen("air_legs.json")["cells"]
    full = {"LL": "lowland", "LM": "low mountains", "HM": "high mountains"}
    for code, name in full.items():
        assert float(rows[f"MGBreakSpeed{code}"]) == pytest.approx(brk["terrains"][name]["v_ground_mean"]["value"], rel=5e-3)
        assert float(rows[f"MGEtaMedian{code}"]) == pytest.approx(eta["terrains"][name]["not_open"]["median"]["value"], rel=5e-3)
        assert int(rows[f"MGFrameAirTbCount{code}"]) == legs[f"{code}/open/40-80km"]["a"]["turnbacks"] and int(rows[f"MGFrameGroundTbCount{code}"]) == legs[f"{code}/open/40-80km"]["g"]["turnbacks"]
        assert 0.0 < float(rows[f"MGOutwardRateOpen{code}"]) < float(rows[f"MGOutwardRateNonopen{code}"]) * 1.0001 + 1e-9
    assert int(rows["MGFrameAirTbCountLL"]) == 1927 and int(rows["MGFrameGroundTbCountLL"]) == 291


# ------------------------------------------------------------------------------------------------------------ the draw bands are centred on the point (M6)
def test_centred_band_carries_the_spread_of_the_draws_to_the_point():
    draws = np.r_[np.linspace(1.0, 2.0, 41), np.nan]  # a subsample bias: the draws sit around 1.5, the point at 3
    lo, hi = rg.centred_band(draws, 3.0)
    assert lo < 3.0 < hi and (hi - lo) == pytest.approx(0.95, abs=0.02)  # the 2.5-97.5% range of linspace(1, 2) is 0.95 wide
    assert (lo + hi) / 2 == pytest.approx(3.0, abs=1e-6)  # symmetric draws: the band is symmetric around the point
    assert rg.centred_band(draws, None) is None and rg.centred_band(draws, np.nan) is None and rg.centred_band([np.nan], 1.0) is None


@need_targets
def test_every_model_point_lies_inside_its_centred_band():
    import json

    res = json.loads(TARGETS.read_text())
    n = 0
    for run, r in res["runs"].items():
        for name, row in r["rows"].items():
            if row["model_band"] is not None:
                lo, hi = row["model_band"]
                assert lo <= row["model"] <= hi, (run, name, row["model"], row["model_band"])
                n += 1
    assert n > 60
    for key in ("contrast_g4", "contrast_phaseB"):
        for name, c in res.get(key, {}).items():
            if c.get("model_band"):
                assert c["model_band"][0] <= c["model"] <= c["model_band"][1], (key, name)
