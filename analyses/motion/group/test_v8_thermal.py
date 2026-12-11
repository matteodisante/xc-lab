"""Tests of v8_thermal.py (arrivals at a thermal marked by another pilot): the three classes on a toy timeline, the arrival and climb-start rules, "found" and the other outcomes on toy phases, the occupant altitude, the
within-set estimator on a toy with a known effect, and (skipped when the caches are not built) the counts of the gate reproduced on lowland.

    common/memguard.sh 2 uv run pytest analyses/motion/group/test_v8_thermal.py
"""

import numpy as np
import pandas as pd
import pytest

from analyses.motion.group import v8_thermal as v8

OCC, REC, COLD, MIX = v8.OCC, v8.REC, v8.COLD, v8.MIX
PRE = 300.0


def pts(rows):
    """Points (group, pilot, t, climb) from rows."""
    g, p, t, c = (np.array(x) for x in zip(*rows))
    return g.astype(np.int64), p.astype(np.int64), t.astype(float), c.astype(bool)


# --- the three classes -------------------------------------------------------------------------------------------------------------------------------

def test_classes_on_a_toy_timeline():
    # group 0: pilot 2 climbs at t = 1000, pilot 3 flies through (no climb) at t = 3900; group 1: pilot 1 climbs alone at t = 1050
    g, p, t, c = pts([(0, 2, 1000, 1), (0, 3, 3900, 0), (1, 1, 1050, 1)])
    arr = np.array([(0, 1, 1100), (0, 1, 2000), (0, 1, 5000), (0, 1, 4000), (1, 1, 1100), (0, 1, 1300), (0, 1, 1301)], float)
    cls = v8.classify(g, p, t, c, arr[:, 0].astype(int), arr[:, 1].astype(int), arr[:, 2], PRE)
    assert cls.tolist() == [OCC,  # pilot 2 climbed 100 s before
                            REC,  # nobody inside in the last 300 s, pilot 2 climbed 1000 s before (in [t - 1200, t - 300))
                            COLD,  # nothing in the last 1200 s
                            MIX,  # pilot 3 flew through 100 s before, nobody climbed in the last 300 s (and nobody earlier)
                            COLD,  # the only climb is the arriving pilot's own: it does not count
                            OCC,  # the climb at 1000 is 300 s before 1300: [1000, 1300) holds it (left end included)
                            REC]  # 301 s before: outside the last 300 s, inside the 20 min before


def test_class_windows_have_closed_left_and_open_right_ends():
    # pilot 2 climbs at t = 1000 (group 0); pilot 3 flies through without a climb at 2150 (group 1, where pilot 2 climbs at 1000 too)
    g, p, t, c = pts([(0, 2, 1000, 1), (1, 2, 1000, 1), (1, 3, 2150, 0)])
    arr = np.array([(0, 1, 1300), (0, 1, 1301), (0, 1, 2200), (0, 1, 2201), (1, 1, 2200), (1, 1, 2300)], float)
    cls = v8.classify(g, p, t, c, arr[:, 0].astype(int), arr[:, 1].astype(int), arr[:, 2], PRE)
    assert cls.tolist() == [OCC,  # [1000, 1300) holds the climb
                            REC,  # 1301: the climb is 301 s before, in [101, 1001)
                            REC,  # 2200: the climb is exactly 1200 s before, left end of the 20 min included
                            COLD,  # 2201: 1201 s before, out
                            MIX,  # pilot 3 inside [1900, 2200) and nobody climbing there: mixed, whatever happened earlier
                            MIX]  # [2000, 2300) holds pilot 3


def test_classes_one_group_does_not_see_the_other():
    g, p, t, c = pts([(0, 2, 1000, 1), (1, 2, 1000, 0)])
    cls = v8.classify(g, p, t, c, np.array([1, 2]), np.array([1, 1]), np.array([1100.0, 1100.0]), PRE)
    assert cls.tolist() == [MIX, COLD]


# --- arrivals, climb starts, found ---------------------------------------------------------------------------------------------------------------------

def test_visits_and_climb_starts():
    grp = np.zeros(8, int)
    fl = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    t = np.array([100, 105, 110, 300, 305, 100, 105, 110], float)
    c = np.array([0, 0, 1, 0, 1, 1, 1, 0], bool)
    first = np.array([100.0] * 5 + [50.0] * 3)
    arr = v8.visits(grp, fl, t, c, first)
    # flight 0: the first point is not an arrival (it is the first track point); 300 is (gap > 120 s, not in a climb); flight 1: the first point is in a climb, 100 > first + 1 but climbing: no arrival
    assert arr.tolist() == [False, False, False, True, False, False, False, False]
    st = v8.climb_starts(grp, fl, t, c)
    # flight 0: 110 starts a climb (105 not climbing, 5 s before); 305 too (300 not climbing); flight 1: 100 enters in a climb (no previous point): no start
    assert st.tolist() == [False, False, True, False, True, False, False, False]
    # a gap of more than NEXT_GAP_S between the point and the previous one: the climb is not known to start there
    st2 = v8.climb_starts(np.zeros(3, int), np.zeros(3, int), np.array([0.0, 50.0, 55.0]), np.array([False, True, True]))
    assert st2.tolist() == [False, False, False]


def toy_found():
    # flight 7: track every 5 s from 0 to 3000, going east at 10 m/s; climb phases [100, 400) (dz 300 over 299 s; first 3 min: dz 150 over 179 s) and [2000, 2050) (50 s: dz 20, first 3 min the same, span 49)
    ids = np.array([7])
    tf = np.arange(0.0, 3005.0, 5.0)
    full = {"ids": ids, "key": 0 * v8.BIGF + tf, "flight": np.full(len(tf), 7), "tf": tf, "x": 10.0 * tf, "y": np.zeros(len(tf))}
    climbs = pd.DataFrame({"f": [7, 7], "t0": [100.0, 2000.0], "t1": [400.0, 2050.0], "dz": [300.0, 20.0], "span": [299.0, 49.0], "dz3": [150.0, 20.0], "span3": [179.0, 49.0]})
    return full, climbs, np.array([3000.0])


def test_found_and_outcomes_on_toy_phases():
    full, climbs, last = toy_found()
    # arrivals at t = 50 (climb starts at 100, track point 100: found after 50 s), t = 1000 (no start after it in the toy lookup), t = 1850 (start at 2000 is 150 s later: found, short climb), t = 2800 (the flight
    # ends at 3000 < 2800 + 300: found is NaN; no t + 2000 point: speed NaN), t = 50 again with a start 400 s later (not within 300 s: found 0)
    a_tf = np.array([50.0, 1000.0, 1850.0, 2800.0, 50.0])
    s_fid = np.array([7, -1, 7, -1, 7])
    s_tf = np.array([100.0, 0.0, 2000.0, 0.0, 450.0])
    a_fid = np.full(5, 7)
    out = v8.outcomes_of(a_fid, a_tf, 10.0 * a_tf, np.zeros(5), s_fid, s_tf, climbs, last, full)
    assert out["found"][:3].tolist() == [1.0, 0.0, 1.0]
    assert np.isnan(out["found"][3])
    assert out["found"][4] == 0.0  # the start track point at 450 s belongs to no climb of the toy (the climb [100, 400) ended): not a found climb
    assert out["t_climb"][0] == pytest.approx(50.0) and out["t_climb"][2] == pytest.approx(150.0)
    assert np.isnan(out["t_climb"][1]) and np.isnan(out["t_climb"][3])
    assert out["rate3"][0] == pytest.approx(150.0 / 179.0)
    assert out["dz"][0] == pytest.approx(300.0)
    assert out["dz"][2] == pytest.approx(20.0)
    # the second climb has 49 s of fixes (more than 30 s): its rate is kept
    assert out["rate3"][2] == pytest.approx(20.0 / 49.0)
    # net speed: east at 10 m/s over 2000 s = 36 km/h where the flight is still recorded at t + 2000
    assert out["speed"][0] == pytest.approx(36.0) and out["speed"][1] == pytest.approx(36.0)
    assert np.isnan(out["speed"][2]) and np.isnan(out["speed"][3])  # 1850 + 2000 > 3000


def test_next_start_takes_the_first_start_within_300_s_of_the_same_flight():
    ks = np.array([10 * v8.BIG + 100.0, 10 * v8.BIG + 900.0, 11 * v8.BIG + 50.0])
    a = np.array([10 * v8.BIG + 50.0, 10 * v8.BIG + 500.0, 10 * v8.BIG + 950.0, 11 * v8.BIG + 40.0])
    assert v8.next_start(ks, a).tolist() == [0, -1, -1, 2]  # 500 -> 900 is 400 s later; 950: the next start is another flight; 11*BIG + 40 -> + 50


def test_occupant_z_skips_the_arriving_pilots_own_points():
    grp = np.zeros(4, int)
    pilot = np.array([2, 3, 1, 1])
    t = np.array([100.0, 150.0, 190.0, 195.0])
    z = np.array([1500.0, 2200.0, 1000.0, 1010.0])
    c = np.ones(4, bool)
    # arrival of pilot 1 at 200: the last climbing point of another pilot is pilot 3's at 150 (z 2200); at 160 the same; at 120 pilot 2's (1500); at 90 nothing
    zz = v8.occupant_z(grp, pilot, t, z, c, np.zeros(4, int), np.ones(4, int), np.array([200.0, 160.0, 120.0, 90.0]), PRE)
    assert zz[:3].tolist() == [2200.0, 2200.0, 1500.0] and np.isnan(zz[3])


# --- the within-set estimator on a toy with a known effect ---------------------------------------------------------------------------------------------

def toy_arrivals(rows):
    """rows: (set, cls, flight, rate3). The other outcomes are NaN."""
    d = pd.DataFrame(rows, columns=["set", "cls", "flight", "rate3"])
    for k in v8.OUTCOMES:
        if k != "rate3":
            d[k] = np.nan
    d["ab"] = -1
    return d


def test_within_set_difference_with_a_known_effect_and_set_weights():
    # set 0: 1 occupied + 1 cold, effect +1 on a base of 1; set 1: 3 occupied + 1 cold, effect +3 on a base of 5 (a place effect that a pooled difference would carry); set 2: occupied only (not used)
    rows = [(0, OCC, 0, 2.0), (0, COLD, 1, 1.0), (1, OCC, 2, 8.0), (1, OCC, 3, 8.0), (1, OCC, 4, 8.0), (1, COLD, 5, 5.0), (2, OCC, 6, 100.0)]
    df = toy_arrivals(rows)
    out = v8.contrast_table(df, lambda b: np.ones(7), 3, df["flight"].to_numpy())
    r = out["oc"]["rate3"]
    assert r["est"] == pytest.approx((2 * 1.0 + 4 * 3.0) / 6)  # weights = arrivals of both classes in the set
    assert r["sets"] == 2 and r["n_1"] == 4 and r["n_0"] == 2
    assert r["mean_1"] == pytest.approx((2 * 2.0 + 4 * 8.0) / 6) and r["mean_0"] == pytest.approx((2 * 1.0 + 4 * 5.0) / 6)
    assert r["band"][0] == pytest.approx(r["est"]) and r["band"][1] == pytest.approx(r["est"])  # unit weights in every draw: no spread
    assert out["or"]["sets"] == 0 and out["rc"]["sets"] == 0
    # a pooled difference would be mean(2, 8, 8, 8, 100) - mean(1, 5): not the within-set one
    assert abs(r["est"] - (np.mean([2, 8, 8, 8, 100]) - np.mean([1, 5]))) > 1


def test_draw_weights_drop_a_flight_and_an_outcome_nan_is_left_out():
    rows = [(0, OCC, 0, 3.0), (0, OCC, 1, 9.0), (0, COLD, 2, 1.0), (1, OCC, 3, np.nan), (1, COLD, 4, 0.0), (2, OCC, 5, 4.0), (2, COLD, 6, 2.0)]
    df = toy_arrivals(rows)
    frow = df["flight"].to_numpy()
    side = v8.side_of(df, "cls", OCC, COLD)
    U = v8.units_of(df, side, frow)
    est, m1, m0, nset = v8.set_estimates(U, np.ones(len(U["set"])))
    k = v8.OUTCOMES.index("rate3")
    # set 1 has no valid occupied rate: out; set 0: mean 6 - 1 = 5, weight 3; set 2: 4 - 2 = 2, weight 2
    assert nset[k] == 2 and est[k] == pytest.approx((3 * 5.0 + 2 * 2.0) / 5)
    w = np.ones(7)
    w[1] = 0.0  # a draw without flight 1: set 0 is 3 - 1 = 2, weight 2
    est2 = v8.set_estimates(U, w[U["frow"]])[0][k]
    assert est2 == pytest.approx((2 * 2.0 + 2 * 2.0) / 4)
    w[[0, 1]] = 0.0  # a draw without both occupied flights of set 0: the set drops out
    assert v8.set_estimates(U, w[U["frow"]])[0][k] == pytest.approx(2.0)


def test_above_below_contrast_reads_only_occupied_arrivals():
    d = toy_arrivals([(0, OCC, 0, 5.0), (0, OCC, 1, 3.0), (0, COLD, 2, 100.0)])
    d["ab"] = [1, 0, -1]
    out = v8.contrast_table(d, lambda b: np.ones(3), 2, d["flight"].to_numpy())
    assert out["ab"]["rate3"]["est"] == pytest.approx(2.0)


# --- the replication of the gate (needs the caches) ----------------------------------------------------------------------------------------------------

def test_gate_counts_reproduced_on_lowland():
    import json

    gate = v8.v2.OUT / "v2_gate.json"
    parts = sorted((v8.CACHE / "arrivals").glob("full_LL_*.json")) if v8.CACHE.exists() else []
    if not gate.exists() or not parts:
        pytest.skip("gate output or arrivals cache not built")
    g = json.loads(gate.read_text())["B"]["LL"]
    c = {k: sum(json.loads(p.read_text())[k] for p in parts) for k in ("arrivals", "occupied", "recent", "cold", "mixed")}
    assert c["arrivals"] == g["arrivals"] and c["occupied"] == g["occupied"] and c["mixed"] == g["mixed"]
    assert c["recent"] + c["cold"] == g["empty"]
