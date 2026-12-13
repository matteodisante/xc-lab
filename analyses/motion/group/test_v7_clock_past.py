"""Tests of v7_clock_past.py (clock of the past-only label): every outcome on a toy window with known phases, the label masks against v6_past's own Contacts, the comparison on toy windows, then (skipped when the
caches or the JSON are not built) the phase features recomputed by a plain loop on real windows and the identities of the JSON.

    common/memguard.sh 4 uv run pytest analyses/motion/group/test_v7_clock_past.py
"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from analyses.motion.group import v4, v6_past as v6
from analyses.motion.group import v7_clock_past as v7

COL = v7.COL


# --- the geometry of the phases ----------------------------------------------------------------------------------------------------------------

def test_phase_geometry_straight_descent_and_a_gap():
    # flight 0: 1 Hz fixes t = 0..99, going east at 10 m/s and losing 0.5 m/s, a gap of 20 s between t = 59 and t = 80 (no step across it); flight 1: 1 Hz, t = 0..9, 5 m/s north, climbing 2 m/s
    t0 = np.r_[np.arange(0, 60), np.arange(80, 100)].astype(float)
    t1 = np.arange(10, dtype=float)
    code = np.r_[np.zeros(len(t0), int), np.ones(len(t1), int)]
    t = np.r_[t0, t1]
    E = np.r_[10.0 * t0, np.zeros(len(t1))]
    N = np.r_[np.zeros(len(t0)), 5.0 * t1]
    z = np.r_[1000 - 0.5 * t0, 2.0 * t1]
    # phases: flight 0 [10, 40) (30 s run: fixes 10..39), flight 0 across the gap [50, 90) (holds no step over the gap), flight 1 [0, 10) the climb; flight 1 [20, 30): no fix
    ph_code = np.array([0, 0, 1, 1])
    start, end = np.array([10.0, 50.0, 0.0, 20.0]), np.array([40.0, 90.0, 10.0, 30.0])
    dz, dist, span, ok = v7.phase_geometry(code, t, z, E, N, ph_code, start, end)
    assert ok.tolist() == [True, True, True, False]
    assert dz[0] == pytest.approx(-0.5 * 29) and dist[0] == pytest.approx(290.0) and span[0] == pytest.approx(29.0)  # fixes 10..39
    # [50, 90): fixes 50..59 and 80..89; the step 59 -> 80 is longer than STEP_MAX_S and does not count: 9 + 9 steps of 10 m
    assert dz[1] == pytest.approx(-0.5 * (89 - 50)) and dist[1] == pytest.approx(180.0) and span[1] == pytest.approx(39.0)
    assert dz[2] == pytest.approx(2.0 * 9) and dist[2] == pytest.approx(45.0) and span[2] == pytest.approx(9.0)
    assert dz[3] == dist[3] == span[3] == 0.0


def test_phase_geometry_does_not_leak_to_the_next_flight():
    # two flights back to back on codes 0 and 1: the step between the last fix of 0 and the first of 1 is not counted in the phase of flight 1
    t = np.r_[np.arange(5.0), np.arange(5.0)]
    code = np.r_[np.zeros(5, int), np.ones(5, int)]
    E = np.r_[np.arange(5.0) * 10, 1000 + np.arange(5.0) * 10]
    z = np.zeros(10)
    dz, dist, span, ok = v7.phase_geometry(code, t, z, E, np.zeros(10), np.array([1]), np.array([0.0]), np.array([5.0]))
    assert ok[0] and dist[0] == pytest.approx(40.0) and span[0] == pytest.approx(4.0)


# --- the phases of a window ------------------------------------------------------------------------------------------------------------------

def toy_table():
    """Flight 7 (cell 0), viewer clock:
        glide 0-100 (dz -10, dist 400, span 99), search found 100-160, climb 160-260 (dz +200, span 99), glide 260-360 (dz -30, dist 1000, span 99), search failed 360-400,
        glide 400-500 (dz -10, dist 300, span 99), search exit 500-540 (outcome: glide), glide 540-600 (dz -6, dist 240, span 59)
    Flight 9 (cell 1): one climb 0-100 (dz 100, span 99), nothing else."""
    rows = [(7, "glide", "", 100, 0, -10, 400, 99), (7, "search", "found", 60, 100, 0, 0, 0), (7, "climb", "", 100, 160, 200, 0, 99), (7, "glide", "", 100, 260, -30, 1000, 99),
            (7, "search", "failed", 40, 360, 0, 0, 0), (7, "glide", "", 100, 400, -10, 300, 99), (7, "search", "exit", 40, 500, 0, 0, 0), (7, "glide", "", 60, 540, -6, 240, 59),
            (9, "climb", "", 100, 0, 100, 0, 99)]
    return pd.DataFrame(rows, columns=["flight_id", "kind", "cls", "duration", "t_start", "dz", "dist", "span"])


def test_window_features_and_every_outcome_on_a_toy_window():
    pw = v7.PhaseWindows(toy_table(), {7: 0, 9: 1})
    # window [50, 450): overlaps glide 50 + 100 + 50 = 200, search 60 + 40 = 100 (found, failed fully inside), climb 100
    X = pw.features([0, 1], [50.0, 50.0], 400)
    x = dict(zip(v7.COLS, X[0]))
    assert (x["o_glide"], x["o_search"], x["o_climb"]) == (50 + 100 + 50 + 0, 60 + 40, 100)  # glide 0-100: 50; 260-360: 100; 400-500: 50
    # phases that START in [50, 450): search 100 (found), climb 160, glide 260, search 360 (failed), glide 400  -> glide 2, search 2, climb 1
    assert (x["n_glide"], x["n_search"], x["n_climb"]) == (2, 2, 1)
    assert x["d_search"] == 100 and x["n_found"] == 1 and x["n_failed"] == 1 and x["n_s_climb"] == 1 and x["n_s_glide"] == 1
    assert x["dz_climb"] == 200 and x["span_climb"] == 99
    assert x["dz_glide"] == -40 and x["dist_glide"] == 1300 and x["span_glide"] == 198
    # the second flight does not see the first
    y = dict(zip(v7.COLS, X[1]))
    assert (y["o_climb"], y["o_glide"], y["n_climb"], y["dz_climb"]) == (50, 0, 0, 0)
    q = v7.quantities(X[:1])
    tot = 200 + 100 + 100
    assert q["share_glide"][0] == pytest.approx(200 / tot) and q["share_search"][0] == pytest.approx(100 / tot) and q["share_climb"][0] == pytest.approx(100 / tot)
    assert q["rate_glide"][0] == pytest.approx(2 / (tot / 3600)) and q["rate_climb"][0] == pytest.approx(1 / (tot / 3600)) and q["rate_search"][0] == pytest.approx(2 / (tot / 3600))
    assert q["search_found"][0] == pytest.approx(0.5) and q["search_end_climb"][0] == pytest.approx(0.5)
    assert q["mean_search"][0] == pytest.approx(50.0)
    assert q["climb_rate"][0] == pytest.approx(200 / 99)
    assert q["glide_loss"][0] == pytest.approx(40 / 1.3)  # 40 m over 1.3 km
    assert q["glide_speed"][0] == pytest.approx(1300 / 198 * 3.6)


def test_glide_length_and_duration_on_a_toy_window():
    pw = v7.PhaseWindows(toy_table(), {7: 0, 9: 1})
    # window [0, 700) of flight 7: the glides start at 0 (100 s, 400 m), 260 (100 s, 1000 m), 400 (100 s, 300 m), 540 (60 s, 240 m): 1940 m and 360 s over 4 glides
    q = v7.quantities(pw.features([0], [0.0], 700))
    assert q["glide_length"][0] == pytest.approx(1.94 / 4) and q["glide_duration"][0] == pytest.approx(360 / 4)
    # window [50, 450): the glides that start in it are 260 and 400 (the one at 0 started before the window): 0.65 km and 100 s
    q = v7.quantities(pw.features([0], [50.0], 400))
    assert q["glide_length"][0] == pytest.approx(0.65) and q["glide_duration"][0] == pytest.approx(100.0)
    # no glide starts in [100, 250): undefined
    q = v7.quantities(pw.features([0], [100.0], 150))
    assert np.isnan(q["glide_length"][0]) and np.isnan(q["glide_duration"][0])
    # a glide without geometry still counts in the duration, not in the length (the mean is over the glides that have a path)
    t = toy_table()
    t.loc[3, ["dz", "dist", "span"]] = np.nan  # the glide 260-360
    q = v7.quantities(v7.PhaseWindows(t, {7: 0, 9: 1}).features([0], [50.0], 400))
    assert q["glide_length"][0] == pytest.approx(0.3) and q["glide_duration"][0] == pytest.approx(100.0)


def test_glide_tail_thresholds_counts_and_shares_on_a_toy_window():
    pw = v7.PhaseWindows(toy_table(), {7: 0, 9: 1})
    # glides with a geometry of flight 7: 400, 1000, 300, 240 m (starting at 0, 260, 400, 540). Two overlapping windows of one terrain see each glide once: [0, 700) and [50, 750)
    cell, a, terr = np.array([0, 0, 0]), np.array([0.0, 50.0, 260.0]), np.array(["high", "high", "low"])
    assert sorted(pw.glide_lengths(cell[:2], a[:2], 700)) == [240, 300, 400, 1000]
    thr = v7.tail_thresholds(pw, cell, a, 700, terr, np.ones(3, bool))
    d = np.array([240.0, 300.0, 400.0, 1000.0])
    assert thr["high"] == pytest.approx(tuple(np.percentile(d, [75, 90, 97.5])))
    assert thr["high"] == pytest.approx((550.0, 820.0, 955.0))  # linear interpolation between the sorted lengths
    assert thr["low"] == pytest.approx((650.0, 860.0, 965.0))  # window [260, 960): the glides 1000, 300, 240 m
    assert np.isnan(thr["lowland"]).all()  # no window of that terrain
    # a window that does not pass the filter does not count in the thresholds
    thr_f = v7.tail_thresholds(pw, cell, a, 700, terr, np.array([True, True, False]))
    assert np.isnan(thr_f["low"]).all()
    # counts and shares: window [0, 700) of the high terrain -> only the 1000 m glide is above every threshold (strictly); a low-terrain window with the threshold 500 m
    X = pw.features([0, 0], [0.0, 50.0], 650, np.array(["high", "low"]), {"high": (550.0, 820.0, 955.0), "low": (500.0, 500.0, 500.0)})
    x0, x1 = dict(zip(v7.COLS, X[0])), dict(zip(v7.COLS, X[1]))
    assert (x0["n_glide_geo"], x0["n_glide_gt_q75"], x0["n_glide_gt_q90"], x0["n_glide_gt_q975"]) == (4, 1, 1, 1)
    assert (x1["n_glide_geo"], x1["n_glide_gt_q75"], x1["n_glide_gt_q90"], x1["n_glide_gt_q975"]) == (3, 1, 1, 1)  # glides 260 (1000), 400 (300), 540 (240): one above 500
    q = v7.quantities(X)
    assert q["glide_tail_q75"] == pytest.approx([0.25, 1 / 3]) and q["glide_tail_q975"] == pytest.approx([0.25, 1 / 3])
    # strictly longer: a glide exactly at the threshold is not in the tail; a glide without geometry is neither in the tail nor in the denominator
    X = pw.features([0], [0.0], 700, np.array(["high"]), {"high": (400.0, 1000.0, 1000.0)})
    assert dict(zip(v7.COLS, X[0]))["n_glide_gt_q75"] == 1 and dict(zip(v7.COLS, X[0]))["n_glide_gt_q90"] == 0
    t = toy_table()
    t.loc[3, ["dz", "dist", "span"]] = np.nan
    pw2 = v7.PhaseWindows(t, {7: 0, 9: 1})
    X = pw2.features([0], [0.0], 700, np.array(["high"]), {"high": (350.0, 350.0, 350.0)})
    assert dict(zip(v7.COLS, X[0]))["n_glide_geo"] == 3 and dict(zip(v7.COLS, X[0]))["n_glide_gt_q75"] == 1  # only the 400 m glide
    # without thresholds the tail columns stay at zero
    assert not pw.features([0], [0.0], 700)[:, [COL[f"n_glide_gt_{q}"] for q in v7.TAIL_PCT]].any()


def test_glide_tail_flows_through_compare_and_has_no_relief_reading():
    U, A, ref, oth = toy_universe()
    A[:, COL["n_glide_geo"]] = 10
    A[ref, COL["n_glide_gt_q90"]], A[oth, COL["n_glide_gt_q90"]] = 3, 1
    r = v7.compare(U, A, ref, oth, np.ones((6, 4)), [("elapsed", 1)])
    w = r["w"]["glide_tail_q90"]
    assert w["ref"]["value"] == pytest.approx(0.3) and w["oth"]["value"] == pytest.approx(0.1) and w["diff"]["value"] == pytest.approx(0.2)
    res = {"1000": {"yardstick": {"HM-LL": {k: (None if k in v7.TAIL_QUANTITIES else {"value": 1.0, "band": [0.5, 1.5]}) for k in v7.QUANTITIES}},
                    "high": {"600": {"real": {"w": {k: {"diff": {"value": 0.2, "band": [0.1, 0.3]}} for k in v7.QUANTITIES}}}}}}
    cell = v7.add_ratios(res)["1000"]["high"]["600"]["real"]["w"]
    assert cell["glide_tail_q90"]["vs_relief"] is None and cell["glide_tail_q90"]["excludes_zero"] is True
    assert cell["share_glide"]["vs_relief"]["gap_over_contrast"] == pytest.approx(0.2)


def test_a_search_inside_a_thermal_counts_in_end_climb_only_and_a_window_cuts_phases():
    pw = v7.PhaseWindows(toy_table(), {7: 0, 9: 1})
    # window [480, 580): glide 480-500 (20), search exit 500-540 (40), glide 540-580 (40); starts: search 500 (exit), glide 540
    x = dict(zip(v7.COLS, pw.features([0], [480.0], 100)[0]))
    assert (x["o_glide"], x["o_search"], x["o_climb"]) == (60, 40, 0)
    assert (x["n_glide"], x["n_search"], x["n_climb"]) == (1, 1, 0)
    assert x["n_s_glide"] == 1 and x["n_s_climb"] == 0 and x["n_found"] == 0 and x["n_failed"] == 0
    q = v7.quantities(pw.features([0], [480.0], 100))
    assert q["search_end_climb"][0] == 0.0 and np.isnan(q["search_found"][0])  # no search from a glide in the window: undefined
    assert q["glide_loss"][0] == pytest.approx(6 / 0.24) and q["climb_rate"][0] != q["climb_rate"][0]  # no climb: NaN


def test_a_window_inside_one_phase_and_a_window_outside_every_phase():
    pw = v7.PhaseWindows(toy_table(), {7: 0, 9: 1})
    x = dict(zip(v7.COLS, pw.features([0], [170.0], 50)[0]))  # inside the climb 160-260
    assert (x["o_glide"], x["o_search"], x["o_climb"]) == (0, 0, 50) and x["n_climb"] == 0 and x["span_climb"] == 0
    z = pw.features([0, 0], [700.0, -400.0], 100)  # after the last phase, and before the first
    assert not z.any()


def test_geometry_missing_is_zero_in_both_sums():
    t = toy_table()
    t.loc[3, ["dz", "dist", "span"]] = np.nan  # the glide 260-360 has no fixes
    pw = v7.PhaseWindows(t, {7: 0, 9: 1})
    x = dict(zip(v7.COLS, pw.features([0], [50.0], 400)[0]))
    assert x["n_glide"] == 2 and x["dist_glide"] == 300 and x["span_glide"] == 99 and x["dz_glide"] == -10  # the glide still counts in time and rate, not in speed or loss
    assert pw.geometry_missing > 0


# --- the label ----------------------------------------------------------------------------------------------------------------------------------

def test_labels_reuse_the_v6_contacts_and_their_exclusions():
    real = v6.Contacts([0, 0, 1], [1000, 5000, 0], [3000, 5200, 400])
    near = v6.Contacts([0, 2, 3], [1500, 0, 100], [3000, 5000, 5000])
    cell = np.array([0, 0, 0, 1, 2, 3, 0])
    utc = np.array([2500, 3200, 5200, 500, 3000, 3000, 9000])
    old = np.array([0, 0, 0, 0, 0, 0, 2])
    D = 600
    t_real, g, a, p, a_clean = v7.labels(real, near, cell, utc, old, D)
    # window 0 (cell 0, t 2500): past [1900, 2500] inside the real contact [1000, 3000]: G, not A, not P
    # window 1 (t 3200): past [2600, 3200] overlaps the contact (ends 3000) but is not covered: neither G nor A; near covers? [1500, 3000] ends before 3200: no
    # window 2 (t 5200): past [4600, 5200]: real [5000, 5200] touches it, not covered: neither; window 3 (cell 1, t 500): past [-100, 500]: real [0, 400] touched, not covered
    # window 4 (cell 2, t 3000): no real contact; near covers [2400, 3000]: P, not A_clean, A
    # window 5 (cell 3, t 3000): same with a near contact: P; window 6: old label G: nothing is A or P
    assert t_real.tolist() == [True, True, True, True, False, False, False]
    assert g.tolist() == [True, False, False, False, False, False, False]
    assert a.tolist() == [False, False, False, False, True, True, False]
    assert p.tolist() == [False, False, False, False, True, True, False]
    assert a_clean.tolist() == [False, False, False, False, False, False, False]
    # the old rule of v6_past.main: a = ~touched & (old != 2); a_clean also has no near-miss contact touching the past
    t_real2, g2, a2, p2, a_clean2 = v7.labels(real, near, np.array([0, 5]), np.array([20000, 20000]), np.array([0, 0]), D)
    assert a2.tolist() == [True, True] and a_clean2.tolist() == [True, True] and not p2.any() and not g2.any()


# --- the comparison on toy windows --------------------------------------------------------------------------------------------------------------

def toy_universe():
    """Four flights: two windows each; G windows (ref) have glide 300 s + climb 100 s, A windows (oth) have glide 350 s + climb 50 s; one bin (elapsed has one class)."""
    n = 8
    flight = np.repeat(np.arange(4), 2)
    cell = flight.copy()
    U = SimpleNamespace(flight=flight, cell=cell, elapsed=np.arange(n, dtype=float))
    A = np.zeros((n, len(v7.COLS)))
    ref, oth = np.arange(0, n, 2), np.arange(1, n, 2)
    A[ref, COL["o_glide"]], A[ref, COL["o_climb"]], A[ref, COL["n_glide"]], A[ref, COL["n_climb"]] = 300, 100, 3, 1
    A[oth, COL["o_glide"]], A[oth, COL["o_climb"]], A[oth, COL["n_glide"]], A[oth, COL["n_climb"]] = 350, 50, 2, 1
    A[ref, COL["dz_climb"]], A[ref, COL["span_climb"]] = 150, 100
    A[oth, COL["dz_climb"]], A[oth, COL["span_climb"]] = 50, 50
    return U, A, ref, oth


def test_compare_gives_the_difference_of_ratios_of_sums():
    U, A, ref, oth = toy_universe()
    Dm = np.ones((6, 4))  # point estimate and 5 draws, all weights 1
    r = v7.compare(U, A, ref, oth, Dm, [("elapsed", 1)])
    w = r["w"]
    assert w["share_glide"]["ref"]["value"] == pytest.approx(0.75) and w["share_glide"]["oth"]["value"] == pytest.approx(350 / 400)
    assert w["share_glide"]["diff"]["value"] == pytest.approx(0.75 - 0.875) and w["share_climb"]["diff"]["value"] == pytest.approx(0.25 - 0.125)
    assert w["share_glide"]["diff"]["value"] + w["share_climb"]["diff"]["value"] + w["share_search"]["diff"]["value"] == pytest.approx(0.0)
    assert w["rate_glide"]["ref"]["value"] == pytest.approx(3 / (400 / 3600)) and w["rate_glide"]["ratio"]["value"] == pytest.approx(1.5)
    assert w["climb_rate"]["ref"]["value"] == pytest.approx(1.5) and w["climb_rate"]["oth"]["value"] == pytest.approx(1.0) and w["climb_rate"]["diff"]["value"] == pytest.approx(0.5)
    assert r["counts"]["flights"] == 4 and r["counts"]["ref_windows"] == 4 and r["counts"]["ref_hours"] == pytest.approx(400 * 4 / 3600)
    assert r["raw"]["share_glide"]["diff"]["value"] == pytest.approx(w["share_glide"]["diff"]["value"])
    assert v7.compare(U, A, ref, oth[:0], Dm, [("elapsed", 1)]) is None


def test_the_other_set_is_reweighted_to_the_reference_bins():
    # two bins (elapsed < 3, >= 3): reference windows 3 in the first, 1 in the second; other 1 and 3 -> the weights 3 and 1/3 make the other set look like the reference
    n = 8
    flight = np.arange(n)
    U = SimpleNamespace(flight=flight, cell=flight.copy(), elapsed=np.array([0, 1, 2, 5, 0, 5, 6, 7], float))
    A = np.zeros((n, len(v7.COLS)))
    ref, oth = np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7])
    A[:, COL["o_glide"]] = 100
    A[:, COL["o_climb"]] = np.where(np.isin(np.arange(n), [4, 0, 1, 2]), 100, 300)  # the climb time depends on the bin, not on the group
    Dm = np.ones((4, n))
    r = v7.compare(U, A, ref, oth, Dm, [("elapsed", [3.0])])
    assert r["w"]["share_climb"]["diff"]["value"] == pytest.approx(0.0, abs=1e-12)
    assert r["raw"]["share_climb"]["diff"]["value"] != pytest.approx(0.0, abs=1e-3)


def test_relief_reading():
    gap, contrast = {"value": 0.01, "band": [-0.02, 0.03]}, {"value": 0.1, "band": [0.05, 0.15]}
    r = v7.read_ratios(gap, contrast)
    assert r["gap_over_contrast"] == pytest.approx(0.1) and r["far_end_over_contrast"] == pytest.approx(0.3) and r["contrast_excludes_zero"]
    assert not v7.read_ratios(gap, {"value": 0.1, "band": [-0.1, 0.3]})["contrast_excludes_zero"]
    assert v7.excludes_zero({"value": 1, "band": [0.1, 2]}) and not v7.excludes_zero(gap) and not v7.excludes_zero({"value": 0, "band": [np.nan, 1]})


# --- on the real phases and windows (skipped when the caches are not built) ------------------------------------------------------------------------

GEOM_OK = v7.GEOM.exists()
needs_geom = pytest.mark.skipif(not GEOM_OK, reason="phase_geom.parquet not built (v7_clock_past.py --geometry)")
JSON = v7.OUT if v7.OUT.exists() else v7.OUT.with_name("clock_past.json")
needs_json = pytest.mark.skipif(not JSON.exists(), reason="v7 JSON not built")


@needs_geom
def test_geometry_values_are_those_of_flying():
    g = pd.read_parquet(v7.GEOM)
    assert g["ok"].mean() > 0.95
    g = g[g["ok"] & (g["span"] > 30)]
    climb, glide = g[g["kind"] == "climb"], g[g["kind"] == "glide"]
    assert 0.5 < climb["dz"].sum() / climb["span"].sum() < 3.5  # m/s, a thermal climb
    assert 25 < glide["dist"].sum() / glide["span"].sum() * 3.6 < 60  # km/h, a paraglider
    assert 50 < -glide["dz"].sum() / (glide["dist"].sum() / 1000) < 250  # m/km: glide ratio 4 to 20


@needs_geom
def test_window_features_equal_a_plain_loop_on_real_phases():
    from analyses.motion.group.phase_states import PATH

    ft = v4.flight_table()
    ph = pd.read_parquet(PATH, columns=["flight_id", "kind", "cls", "duration", "t_start"])
    ph = ph[ph["flight_id"].isin(ft.index[:300]) & ph["kind"].isin(v7.KINDS)].astype({"kind": str, "cls": str})
    geom = pd.read_parquet(v7.GEOM)
    ph = ph.merge(geom[geom["ok"]].drop(columns="ok"), on=["flight_id", "t_start", "kind"], how="left")
    pw = v7.PhaseWindows(ph, ft["cell"])
    rng = np.random.default_rng(1)
    pick = ph.iloc[rng.integers(0, len(ph), 60)]
    a = pick["t_start"].to_numpy() + rng.uniform(-300, 300, len(pick))
    L = 2000
    cells = ft["cell"].reindex(pick["flight_id"]).to_numpy()
    X = pw.features(cells, a, L)
    for k in range(len(pick)):
        f = ph[ph["flight_id"] == pick["flight_id"].iat[k]]
        s, e = f["t_start"].to_numpy(float), f["t_start"].to_numpy(float) + f["duration"].to_numpy(float)
        ov = np.clip(np.minimum(e, a[k] + L) - np.maximum(s, a[k]), 0, None)
        for j, kind in enumerate(v7.KINDS):
            assert X[k, j] == pytest.approx(ov[f["kind"].to_numpy() == kind].sum(), abs=5.0)  # 5 s: the few phases that overlap their neighbour by a second or more
        st = (s >= a[k]) & (s < a[k] + L)
        for j, kind in enumerate(v7.KINDS):
            assert X[k, COL["n_" + kind]] == (st & (f["kind"].to_numpy() == kind)).sum()
        gl = st & (f["kind"].to_numpy() == "glide")
        assert X[k, COL["dist_glide"]] == pytest.approx(np.nan_to_num(f["dist"].to_numpy(float))[gl].sum(), rel=1e-6, abs=1e-3)


@needs_json
def test_json_identities():
    res = json.loads(JSON.read_text())
    Ls = [L for L in res if L != "params"]
    assert Ls
    n_cells = 0
    for L in Ls:
        y = res[L]["yardstick"]
        for t in ("lowland", "low", "high"):  # shares of a terrain add to 1
            assert sum(y[t][f"share_{k}"]["value"] for k in v7.KINDS) == pytest.approx(1.0)
        assert y["HM-LL"]["share_glide"]["value"] == pytest.approx(y["high"]["share_glide"]["value"] - y["lowland"]["share_glide"]["value"])
        for t in ("lowland", "low", "high"):
            for D, cell in res[L].get(t, {}).items():
                for kind in v7.COMPARISONS:
                    c = cell.get(kind)
                    if not c:
                        continue
                    n_cells += 1
                    w = c["w"]
                    s = sum(w[f"share_{k}"]["diff"]["value"] for k in v7.KINDS)
                    assert np.isnan(s) or s == pytest.approx(0.0, abs=1e-9)  # NaN: a cell with no common support at the point estimate
                    for q in (q for q in v7.QUANTITIES if q in w):  # a JSON older than the glide outcomes lacks them
                        r, o, d = w[q]["ref"]["value"], w[q]["oth"]["value"], w[q]["diff"]["value"]
                        if np.isfinite(r) and np.isfinite(o):
                            assert d == pytest.approx(r - o, abs=1e-9)
                        lo, hi = w[q]["diff"]["band"]
                        if np.isfinite(lo) and np.isfinite(hi):
                            assert lo <= hi
    assert n_cells > 0
