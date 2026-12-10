"""Tests of the phase C inputs table and of the scoring (`report_ground.py`, `inputs_ground.py`): synthetic cases with known answers, and the frozen inputs when they exist."""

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
