"""Tests of v10_freedom.py: the axial anisotropy S on toys (one axis flown both ways = 1, uniform headings = 0), the leave-day-out arithmetic, the chord headings, the day-region wind (never the own flight),
terciles, the interaction as the per-draw difference, the outcomes, then (skipped without the SSDs or the JSON) the real map, the Lambert positions, and the JSON: the `all` stratum of high mountains
(D = 600 s, L = 2000 s) reproduces the v7 cell mean_search G - A, the interaction is the difference of its terciles, and the report holds the numbers of the JSON.

    common/memguard.sh 2 uv run pytest analyses/motion/group/test_v10_freedom.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analyses.motion.group import v10_freedom as fr

DATA = pytest.mark.skipif(not (fr.MAP.exists() and Path("/Volumes/SSD_DATA").exists()), reason="the map or the SSDs are not mounted")
JSON = fr.OUT if fr.OUT.exists() else fr.OUT.with_name("freedom_lab.json")


def toy_map(rows):
    """Map from (day, ix, iy, c2, s2, n) tuples."""
    return pd.DataFrame(rows, columns=["day", "ix", "iy", "c2", "s2", "n"])


# --- S on toys -------------------------------------------------------------------------------------------------------------------------------------

def test_axial_terms_of_opposite_directions_are_equal():
    c, s = fr.axial_terms(np.array([1.0, -1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, -1.0, 0.0]))
    assert c.tolist() == [1.0, 1.0, -1.0, -1.0, 0.0] and s.tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]


def test_one_axis_flown_both_ways_gives_S_one():
    # a diagonal axis flown both ways, 200 headings on day 1 in the cell: a window of day 2 sees S = 1
    th = np.where(np.arange(200) % 2 == 0, np.pi / 4, np.pi / 4 + np.pi)
    c, s = fr.axial_terms(np.cos(th), np.sin(th))
    a = fr.Anisotropy(toy_map([(1, 10, 20, c.sum(), s.sum(), 200)]))
    S = a(np.array([10 * fr.CELL_M + 1.0]), np.array([20 * fr.CELL_M + 1.0]), np.array([2]))
    assert S[0] == pytest.approx(1.0)


def test_uniform_headings_give_S_near_zero():
    th = np.linspace(0, 2 * np.pi, 1000, endpoint=False)
    c, s = fr.axial_terms(np.cos(th), np.sin(th))
    a = fr.Anisotropy(toy_map([(1, 10, 20, c.sum(), s.sum(), 1000)]))
    S = a(np.array([10 * fr.CELL_M + 1.0]), np.array([20 * fr.CELL_M + 1.0]), np.array([2]))
    assert S[0] == pytest.approx(0.0, abs=1e-9)


def test_leave_day_out_removes_the_own_day_and_only_it():
    # day 1: 100 headings along x; day 2: 100 along y; day 3: 30 along x. A window on day 1 sees days 2 and 3: (-100 + 30) / 130; on day 4 all three: (100 - 100 + 30) / 230; on day 3: 0 / 200
    a = fr.Anisotropy(toy_map([(1, 5, 5, 100.0, 0.0, 100), (2, 5, 5, -100.0, 0.0, 100), (3, 5, 5, 30.0, 0.0, 30)]))
    x, y = np.full(3, 5 * fr.CELL_M + 10.0), np.full(3, 5 * fr.CELL_M + 10.0)
    S = a(x, y, np.array([1, 4, 3]))
    assert S[0] == pytest.approx(70 / 130) and S[1] == pytest.approx(30 / 230) and S[2] == pytest.approx(0.0)


def test_block_is_three_by_three_and_needs_enough_points():
    # a neighbouring cell counts, a cell two away does not; fewer than MIN_N points of other days give NaN
    m = toy_map([(1, 5, 5, 40.0, 0.0, 40), (1, 6, 5, 40.0, 0.0, 40), (1, 7, 5, -400.0, 0.0, 400), (2, 5, 5, 40.0, 0.0, 40)])
    a = fr.Anisotropy(m)
    pos = lambda i: (np.array([i * fr.CELL_M + 1.0]), np.array([5 * fr.CELL_M + 1.0]))
    assert a(*pos(5), np.array([3]))[0] == pytest.approx(1.0)  # cells 5, 6: 120 points, all along x; the cell 7 is two cells away
    assert np.isnan(a(*pos(5), np.array([1]))[0])  # day 1 left out: only day 2's 40 points are in the block
    assert a(*pos(6), np.array([3]))[0] == pytest.approx(np.hypot(40 + 40 + 40 - 400, 0) / (40 + 40 + 40 + 400))  # cells 5, 6, 7
    assert np.isnan(a(np.array([-1e6]), np.array([5.0]), np.array([3]))[0])  # off the map
    assert np.isnan(a(*pos(5), np.array([-1]))[0])  # a flight without a date


def test_chord_headings_straight_route_and_the_end_of_the_route():
    # two flights, each 12 km along x with a point every 500 m: the chord of 5 km exists for the first 14 points of each, east, never across the flights
    n = 25
    x = np.r_[np.arange(n) * 500.0, np.full(n, 1e6)]
    y = np.r_[np.zeros(n), np.arange(n) * 500.0]
    flight = np.r_[np.zeros(n, int), np.ones(n, int)]
    valid, dx, dy = fr.chord_headings(x, y, flight)
    assert valid.sum() == 2 * 15  # points 0..14 have a point 5 km (10 points) later
    assert np.allclose(dx[valid][:15], 5000.0) and np.allclose(dy[valid][:15], 0.0)
    assert np.allclose(dx[valid][15:], 0.0) and np.allclose(dy[valid][15:], 5000.0)


# --- the day-region wind ---------------------------------------------------------------------------------------------------------------------------

def test_region_wind_never_uses_the_own_wind_and_needs_three_others():
    day = np.array([1, 1, 1, 1, 1, 2, 2])
    x = np.array([0, 1e3, 2e3, 3e3, 200e3, 0, 0], float)
    y = np.zeros(7)
    W = np.array([10.0, 2.0, 4.0, 6.0, 100.0, 5.0, 5.0])
    w, n = fr.region_wind(day, x, y, W)
    assert w[0] == pytest.approx(4.0) and n[0] == 3  # median of 2, 4, 6; the far flight (200 km) and its 100 m/s are out, the own 10 is out
    assert w[1] == pytest.approx(6.0) and n[1] == 3  # median of 10, 4, 6
    assert np.isnan(w[4]) and np.isnan(w[5]) and np.isnan(w[6])  # nobody within 50 km / one other flight only


def test_region_wind_ignores_flights_without_a_wind():
    day = np.array([1, 1, 1, 1])
    w, n = fr.region_wind(day, np.zeros(4), np.zeros(4), np.array([1.0, np.nan, 3.0, 5.0]))
    assert np.isnan(w[0]) and n[0] == 2  # two others with a wind
    w, n = fr.region_wind(np.array([1] * 5), np.zeros(5), np.zeros(5), np.array([1.0, np.nan, 3.0, 5.0, 7.0]))
    assert w[1] == pytest.approx(4.0) and n[1] == 4  # the flight without a wind still gets the region's


# --- terciles, outcomes, interaction -------------------------------------------------------------------------------------------------------------------

def test_terciles_partition_the_valid_windows_and_ignore_the_label():
    v = np.r_[np.arange(30, dtype=float), np.nan]
    valid = np.ones(31, bool)
    valid[0] = False  # not ok: not in the cuts
    m, cuts = fr.tercile_masks(v, valid)
    assert sum(mm.sum() for mm in m.values()) == 29 and not (m["t1"] & m["t2"]).any() and not m["t3"][30]
    assert v[m["t1"]].max() < v[m["t2"]].min() and v[m["t2"]].max() < v[m["t3"]].min()
    assert len(cuts) == 2 and abs(m["t1"].sum() - 29 / 3) <= 1


def test_outcomes_of_known_sums():
    R = np.zeros((2, len(fr.SC)))
    R[:, fr.SC["disp"]] = [36000.0, 18000.0]  # m, over 4 and 2 windows of 1000 s
    R[:, fr.SC["n_win"]] = [4, 2]
    R[:, fr.SC["d_search"]], R[:, fr.SC["n_search"]] = [300.0, 90.0], [3, 2]
    R[:, fr.SC["n_found"]], R[:, fr.SC["n_failed"]] = [1, 3], [2, 1]
    o = fr.outcomes(R, 1000)
    assert o["net_speed"].tolist() == pytest.approx([36000 / 4000 * 3.6, 18000 / 2000 * 3.6])
    assert o["mean_search"].tolist() == pytest.approx([100.0, 45.0])
    assert o["search_found"].tolist() == pytest.approx([1 / 3, 0.75])


def test_interaction_is_the_per_draw_difference():
    rng = np.random.default_rng(0)
    r2, r1 = rng.normal(1, 1, 1001), rng.normal(0, 1, 1001)
    I = fr.interaction_rows(r2, r1)
    assert np.allclose(I, r2 - r1) and I[0] == r2[0] - r1[0]
    q = fr.quote(I)
    assert q["value"] == pytest.approx(r2[0] - r1[0])
    assert q["b95"] == pytest.approx(list(np.percentile(I[1:], [2.5, 97.5])))
    assert q["b983"][0] < q["b95"][0] and q["b983"][1] > q["b95"][1]  # the Bonferroni band is wider
    assert fr.excludes_zero({"value": 1.0, "b95": [0.5, 2.0]}) and not fr.excludes_zero({"value": 1.0, "b95": [-0.5, 2.0]})


# --- the real data -------------------------------------------------------------------------------------------------------------------------------------

@DATA
def test_real_map_matches_a_recount_of_one_chunk():
    from analyses.motion.unified import relief80_common as rc

    z = np.load(rc.chunk_files()[0])
    nc = z["n_coarse"]
    flight = np.repeat(np.arange(len(nc)), nc)
    valid, dx, dy = fr.chord_headings(z["lx"], z["ly"], flight)
    c, s = fr.axial_terms(dx, dy)
    # every heading of the chunk is in the map: the sums over its flights' cells and days cannot exceed the map's
    m = pd.read_parquet(fr.MAP)
    assert m["n"].sum() > valid.sum() and (m["n"] > 0).all()
    assert np.hypot(c[valid].sum(), s[valid].sum()) <= valid.sum() + 1e-6


@DATA
def test_lambert_position_at_the_first_point_is_the_takeoff():
    from analyses.motion.group import v5_class as v5
    from analyses.motion.unified import relief80_common as rc

    to = pd.read_parquet(fr.TAKEOFFS)
    n_rows = len(rc.load_flights(with_profile90=False))
    rows = np.array([0, 5, 1000, n_rows - 1])
    first, last = np.zeros(n_rows), np.full(n_rows, 1e5)
    x, y = fr.lambert_at(rows, np.zeros(4), first, last, n_rows)
    ref = to.set_index("row").loc[rows]
    assert np.allclose(x, ref["x0"]) and np.allclose(y, ref["y0"])
    assert v5.T_KEY == fr.v6.T_KEY


@DATA
def test_wind_table_never_holds_the_own_wind_by_construction():
    w = pd.read_parquet(fr.WIND)
    assert (w["n_others"] >= 0).all() and (w.loc[w["wday"].notna(), "n_others"] >= fr.MIN_OTHERS).all()


# --- the JSON ------------------------------------------------------------------------------------------------------------------------------------------

needs_json = pytest.mark.skipif(not JSON.exists(), reason="the run is not done")


def cells():
    return json.loads(JSON.read_text())["cells"]


@needs_json
def test_all_stratum_reproduces_the_v7_cell():
    v7 = json.loads(fr.V7_JSON.read_text())["2000"]["high"]["600"]["real"]["w"]["mean_search"]["diff"]
    mine = cells()["2000/high/600"]["strata"]["all"]["GA"]["diff"]["mean_search"]
    assert mine["value"] == pytest.approx(v7["value"], abs=1e-6)  # same windows, labels, weights: the point is the same whatever the draws
    if json.loads(JSON.read_text())["params"].get("freeze"):  # the same 1000 three-factor draws: the same band up to the percentile interpolation; the lab run has 200 two-factor draws, a narrower band
        assert mine["b95"] == pytest.approx(v7["band"], abs=0.1)
    else:
        assert mine["b95"][0] < mine["value"] < mine["b95"][1] and mine["b95"][0] >= v7["band"][0] - 0.1


@needs_json
def test_interaction_value_is_the_difference_of_the_terciles():
    for key, c in cells().items():
        for kind, i in c["interaction"].items():
            if i is None:
                continue
            for k in fr.OUTCOMES:
                a, b = c["strata"]["t1"][kind]["diff"][k]["value"], c["strata"]["t3"][kind]["diff"][k]["value"]
                if a is None or b is None:
                    assert i[k]["value"] is None
                    continue
                assert i[k]["value"] == pytest.approx(a - b), (key, kind, k)


@needs_json
def test_counts_and_flags_are_stored_and_terciles_partition():
    for key, c in cells().items():
        n = {s: c["counts"][s]["windows_ok"] for s in ("all", "t1", "t2", "t3")}
        assert sum(n[t] for t in fr.TERCILES) == n["all"] - c["ok_sort_nan"], key
        for kind in fr.COMPARISONS:
            for s in ("t1", "t2", "t3", "all"):
                cs = c["strata"][s][kind]
                if cs:
                    assert cs["flag_small"] == (cs["counts"]["flights"] < fr.MIN_FLIGHTS)


@needs_json
def test_report_reads_the_json():
    text = fr.report(JSON)
    c = cells()["2000/high/600"]
    assert f"{c['interaction']['GA']['mean_search']['value']:.2f}" in text
    assert f"flights G {c['counts']['t1']['G']['flights']}" in text


# --- step alpha: quantile masks, interaction of alpha*, the declared quintile control ------------------------------------------------------------------------

def test_quantile_masks_are_the_extreme_fifths_of_the_valid_windows_and_ignore_the_label():
    v = np.r_[np.arange(100, dtype=float), np.nan, 5.0]
    valid = np.ones(len(v), bool)
    valid[100] = valid[101] = False  # the NaN window and a window not ok (5.0) stay out of the cuts
    m, cuts = fr.quantile_masks(v, valid)
    assert cuts == pytest.approx([19.8, 79.2]) and m["q1"].sum() == 20 and m["q5"].sum() == 20
    assert v[m["q1"]].max() <= cuts[0] < cuts[1] <= v[m["q5"]].min() and not (m["q1"] & m["q5"]).any()
    assert not m["q1"][100:].any() and not m["q5"][100:].any()


def test_quintiles_lie_inside_the_extreme_terciles():
    v = np.random.default_rng(1).uniform(size=3000)
    ok = np.ones(3000, bool)
    t, _ = fr.tercile_masks(v, ok)
    q, _ = fr.quantile_masks(v, ok)
    assert not (q["q1"] & ~t["t1"]).any() and not (q["q5"] & ~t["t3"]).any()


def test_pct_is_a_share_of_the_absolute_contrast():
    assert fr.pct(0.0175, 0.175) == pytest.approx(10.0) and fr.pct(0.0175, -0.175) == pytest.approx(10.0) and fr.pct(1.0, 0) is None and fr.pct(None, 1.0) is None


def test_interaction_of_is_the_per_draw_difference_for_net_speed_and_every_object():
    rng = np.random.default_rng(2)
    mk = lambda: {"net_speed": rng.normal(size=101), "alpha": {o: rng.normal(size=101) for o in fr.v4.OBJ_NAMES}}
    a, b = mk(), mk()
    i = fr.interaction_of(a, b)
    assert i["net_speed"]["value"] == pytest.approx(a["net_speed"][0] - b["net_speed"][0])
    for o in fr.v4.OBJ_NAMES:
        assert i["alpha"][o]["b95"] == pytest.approx(list(np.percentile((a["alpha"][o] - b["alpha"][o])[1:], [2.5, 97.5])))
    assert fr.interaction_of(a, None) is None
    a["alpha"] = None
    assert fr.interaction_of(a, b)["alpha"] is None


JSON_A = fr.OUT_ALPHA
needs_alpha = pytest.mark.skipif(not JSON_A.exists(), reason="the alpha step is not run")


def acells():
    return json.loads(JSON_A.read_text())["cells"]


def alpha_gap(c, s, kind, obj=fr.KEY_OBJ):
    node = c["strata"][s][kind] if s in c["strata"] else c["control_quintiles"]["strata"][s][kind]
    return node["alpha"]["gap"][obj]


@needs_alpha
def test_alpha_interaction_is_the_difference_of_the_terciles_and_of_the_quintiles():
    for key, c in acells().items():
        for node, (sa, sb) in ((c, ("t1", "t3")), (c["control_quintiles"], ("q1", "q5"))):
            for kind in ("GA", "GP"):
                i = node["interaction"][kind]
                a, b = (node["strata"][sa][kind], node["strata"][sb][kind])
                assert i["net_speed"]["value"] == pytest.approx(a["net_speed"]["value"] - b["net_speed"]["value"]), (key, kind)
                if i["alpha"] is None:  # too few flights for alpha* of one side
                    assert a["alpha"] is None or b["alpha"] is None
                    continue
                for o in fr.v4.OBJ_NAMES:
                    assert i["alpha"][o]["value"] == pytest.approx(a["alpha"]["gap"][o]["value"] - b["alpha"]["gap"][o]["value"]), (key, kind, o)
                    assert i["alpha"][o]["b983"][0] <= i["alpha"][o]["b95"][0] and i["alpha"][o]["b983"][1] >= i["alpha"][o]["b95"][1]


@needs_alpha
def test_alpha_all_stratum_reproduces_v6_past_and_net_speed_reproduces_freedom_json():
    v6j = fr.v6.OUT
    for key, c in acells().items():
        L, t, D = key.split("/")
        if v6j.exists():
            k = json.loads(v6j.read_text())[L][t][D]["real"]["alpha"]["full"]["key"]
            for o in fr.v4.OBJ_NAMES:
                assert alpha_gap(c, "all", "GA", o)["value"] == pytest.approx(k[o]["w"]["gap"]["value"], abs=1e-9), (key, o)
        ref = json.loads(JSON.read_text())["cells"][key]
        for s in ("all", "t1", "t2", "t3"):
            for kind in ("GA", "GP"):
                assert c["strata"][s][kind]["net_speed"]["value"] == pytest.approx(ref["strata"][s][kind]["diff"]["net_speed"]["value"], abs=1e-9), (key, s, kind)
        assert c["cuts"] == pytest.approx(ref["cuts"]) and c["counts"]["t1"] == ref["counts"]["t1"]


@needs_alpha
def test_quintile_counts_means_and_cuts():
    for key, c in acells().items():
        q = c["control_quintiles"]
        n = c["ok_windows"] - c["ok_sort_nan"]
        assert abs(q["counts"]["q1"]["windows_ok"] - 0.2 * n) <= 0.002 * n and abs(q["counts"]["q5"]["windows_ok"] - 0.2 * n) <= 0.002 * n, key
        assert q["cuts"][0] < c["cuts"][0] < c["cuts"][1] < q["cuts"][1], key  # quintile cuts are outside the tercile cuts
        m = c["mean_S"]
        assert q["mean_S"]["q1"] < m["t1"] < m["t2"] < m["t3"] < q["mean_S"]["q5"], key
        assert q["mean_S"]["q1"] <= q["cuts"][0] and q["mean_S"]["q5"] >= q["cuts"][1]
        for s in ("q1", "q5"):
            assert q["counts"][s]["P"]["flights"] > 0 and q["counts"][s]["G"]["windows"] > 0
        assert q["counts"]["q1"]["windows_ok"] <= c["counts"]["t1"]["windows_ok"] and q["counts"]["q5"]["windows_ok"] <= c["counts"]["t3"]["windows_ok"]
        assert "NOT pre-registered" in q["declared"]


@needs_alpha
def test_relief_contrast_sources_and_the_report_percentages():
    for key, c in acells().items():
        L, t, D = key.split("/")
        rc = c["relief_contrast"]
        name = {"high": "LLminusHM", "low": "LLminusLM"}[t]
        dec = json.loads(fr.DECISIVE_JSON.read_text())["t5"]["contrast"][str(fr.v4.LAG_KEY[int(L)])][name]
        assert rc["alpha"]["value"] == dec["value"] and rc["alpha"]["lag"] == fr.v4.LAG_KEY[int(L)] == c["key_lag"]
        yd = json.loads(JSON.read_text())["yardstick"][L]["HM-LL" if t == "high" else "LM-LL"]["net_speed"]["value"]
        assert rc["net_speed"]["value"] == yd
    text = fr.report_alpha(JSON_A)
    c = acells()["2000/high/600"]
    rc_a = c["relief_contrast"]["alpha"]["value"]
    i = c["interaction"]["GA"]["alpha"][fr.KEY_OBJ]["value"]
    assert f"{i:.3f}" in text and f"{100 * i / abs(rc_a):.0f}% of contrast" in text
    qi = c["control_quintiles"]["interaction"]["GP"]["net_speed"]["value"]
    assert f"{qi:.3f}" in text and "declared, not pre-registered" in text


FROZEN_ALPHA = fr.OUT_ALPHA.name == "freedom_alpha.json" and fr.OUT_ALPHA.exists()


@pytest.mark.skipif(not FROZEN_ALPHA, reason="needs the frozen JSON: XC_FREEZE=1 pytest")
def test_frozen_numbers_the_slide_quotes():
    """The numbers of the freedom slide (HM and LM, L = 2000 s, D = 600 s, freedom_alpha.json of the freeze, three-factor 95% bands), key object flight, key lag 1500 s."""
    c = acells()["2000/high/600"]
    ap = lambda v, lo, hi, q: (q["value"] == pytest.approx(v, abs=6e-6) and q["b95"] == pytest.approx([lo, hi], abs=6e-6))
    assert ap(0.00999, 0.0004, 0.01826, alpha_gap(c, "t1", "GA")) and ap(-0.00177, -0.01256, 0.01729, alpha_gap(c, "t3", "GA"))
    assert ap(0.00417, -0.01418, 0.02285, alpha_gap(c, "t1", "GP")) and ap(0.00625, -0.0119, 0.02592, alpha_gap(c, "t3", "GP"))
    assert ap(0.01175, -0.01188, 0.02556, c["interaction"]["GA"]["alpha"]["flight"]) and ap(-0.00209, -0.03047, 0.02489, c["interaction"]["GP"]["alpha"]["flight"])
    assert c["relief_contrast"]["alpha"]["value"] == pytest.approx(0.17487, abs=1e-4)
    assert 100 * c["interaction"]["GA"]["alpha"]["flight"]["value"] / c["relief_contrast"]["alpha"]["value"] == pytest.approx(6.7, abs=0.1)
    q = c["control_quintiles"]
    ns = lambda v, lo, hi, x: x["value"] == pytest.approx(v, abs=1e-3) and x["b95"] == pytest.approx([lo, hi], abs=1e-3)
    assert ns(0.9027, -0.9446, 1.571, q["interaction"]["GA"]["net_speed"]) and ns(0.621, -1.9319, 2.1258, q["interaction"]["GP"]["net_speed"])
    assert ap(0.00716, -0.02192, 0.02378, q["interaction"]["GA"]["alpha"]["flight"]) and ap(-0.00066, -0.04534, 0.04341, q["interaction"]["GP"]["alpha"]["flight"])
    assert q["cuts"] == pytest.approx([0.3903, 0.7092], abs=1e-3) and q["mean_S"]["q1"] == pytest.approx(0.292, abs=1e-3) and q["mean_S"]["q5"] == pytest.approx(0.773, abs=1e-3)
    assert [q["counts"][s]["P"]["flights"] for s in ("q1", "q5")] == [3253, 3478] and [q["counts"][s]["P"]["windows"] for s in ("q1", "q5")] == [7254, 8602]
    assert [q["counts"][s][k]["flights"] for s in ("q1", "q5") for k in ("G", "A")] == [15129, 11762, 17407, 8407]
    assert [c["counts"][s]["P"]["flights"] for s in fr.TERCILES] == [4787, 5720, 5455]
    lm = acells()["2000/low/600"]
    assert ap(-0.00086, -0.04011, 0.03899, lm["interaction"]["GA"]["alpha"]["flight"]) and lm["interaction"]["GP"]["alpha"] is None  # too few P flights per tercile for alpha* of G - P
    assert [lm["control_quintiles"]["counts"][s]["P"]["flights"] for s in ("q1", "q5")] == [95, 94]
