"""Tests of the departure-cut rerun of the motion paper (run_dep3km.py, relief80dep_*.py, the hooks in selection.py, phases.py, relief80_legs.py): functions on synthetic inputs,
and sanity checks of out/relief80dep_*.json against each other and against the raw JSONs of the runs (skipped when the outputs are not built).

Run with the cut environment for the tests of run_dep3km:  MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km uv run pytest analyses/motion/paper/test_relief80dep.py
"""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion.decomposition import selection
from analyses.motion.durations import phases
from analyses.motion import freeze as fz
from analyses.motion.paper import relief80dep_compare as rcmp
from analyses.motion.paper import relief80dep_rest as rrest
from analyses.motion.unified import relief80_legs as rl

OUT = rcmp.OUT  # the lab outputs (out/: uncut and cut, 90% bands), which relief80dep_compare.py compares
FROZEN = rrest.OUTD  # out/freeze/ under XC_FREEZE=1 (the paper's numbers), else out/
lab_only = pytest.mark.skipif(fz.FREEZE, reason="compares the lab (uncut / cut, 90%) outputs of out/: run with XC_FREEZE=0")
HAVE = {k: (OUT / f).exists() for k, f in (("summary", "relief80dep_summary.json"), ("opening", "relief80dep_opening.json"), ("vs", "relief80dep_vs_uncut.json"))}
DEP_ENV = selection.DEP == "dep3km"


# ------------------------------------------------------------------------------------------------ hooks in shared code
def test_selection_names_follow_the_departure_switch(monkeypatch):
    monkeypatch.setattr(selection, "MODE", "relief80")
    monkeypatch.setattr(selection, "DEP", "")
    assert selection.cache_name("refit_declared_dt5_mask90_q05-4") == "refit_declared_dt5_relief80_q05-4"
    monkeypatch.setattr(selection, "DEP", "dep3km")
    monkeypatch.setattr(selection, "OUT_MODE", "relief80dep3km")
    assert selection.cache_name("refit_declared_dt5_mask90_q05-4") == "refit_declared_dt5_relief80_dep3km_q05-4"
    assert selection.cache_name("refit_declared_dt5_mask90_glide1_h10m_u15_v1-300s_clock3600") == "refit_declared_dt5_relief80_dep3km_glide1_h10m_u15_v1-300s_clock3600"
    assert selection.out_dir("base", "lowland").name == "lowland" and selection.out_dir("base", "lowland").parent.name == "relief80dep3km"


def test_cut_route_keeps_the_route_after_s_dep():
    cs = np.array([0.0, 500, 1000, 1500, 2000])
    cx, cy = cs.copy(), np.zeros(5)
    tb_s, tb_ang = np.array([250.0, 1250.0, 1800.0]), np.array([1.0, 2.0, 3.0])
    s, x, y, ts, ta = rl.cut_route(cs, cx, cy, tb_s, tb_ang, 800.0)
    assert s[0] == 0 and np.allclose(s, [0, 200, 700, 1200]) and np.allclose(x, [800, 1000, 1500, 2000]) and np.allclose(y, 0)
    assert np.allclose(ts, [450, 1000]) and np.allclose(ta, [2.0, 3.0])  # the turn-back before the departure is gone, the others shifted
    s0 = rl.cut_route(cs, cx, cy, tb_s, tb_ang, 0.0)[0]
    assert np.allclose(s0, cs)  # departure at the start: the whole route
    assert rl.cut_route(cs, cx, cy, tb_s, tb_ang, 2000.0) is None  # nothing after the last coarse point


def test_cut_filter_keeps_phases_that_start_after_departure_in_cut_pieces():
    t = pd.DataFrame({"flight_id": [1, 1, 1, 1, 2], "piece": [0, 0, 1, 2, 0], "t_start": [10.0, 400.0, 500.0, 600.0, 50.0], "duration": [5, 6, 7, 8, 9]})
    key = pd.DataFrame({"flight_id": [1, 1, 2], "piece": [0, 1, 0], "pilot": [0, 0, 1], "block": [3, 3, 4], "t_dep_viewer": [300.0, 300.0, 100.0]})
    out = phases.cut_filter(t, key)
    assert out[["flight_id", "piece", "t_start"]].values.tolist() == [[1, 0, 400.0], [1, 1, 500.0]]  # t_start < t_dep out; piece 2 not in the cut cache; flight 2 starts before t_dep
    assert out["pilot"].tolist() == [0, 0] and out["block"].tolist() == [3, 3]


# ------------------------------------------------------------------------------------------------ run_dep3km
@pytest.mark.skipif(not DEP_ENV, reason="needs MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km")
def test_flight_records_cut_the_piece_at_the_departure():
    from analyses.motion.paper import run_dep3km as rd

    n = 600
    xy = np.column_stack([np.arange(n) * 10.0, np.zeros(n)])
    glide = np.zeros(n, bool)
    glide[100:300] = glide[400:550] = True
    piece = dict(segment=0, t0=1000.0, xy=xy, glide=glide)
    row = type("Row", (), dict(flight_id=7, pilot="p", date="2020-01-01", block=1, sampling_s=1.0, label="lowland/other/open/p80"))
    zero = (np.zeros((2, 2), bool), 0.0, 0.0, 1000.0)
    rd._STATE["masks"] = {"alps": zero, "pyrenees": zero}
    rd.NOCUT = False
    d, m, n_cut = rd.flight_records(row, [piece], np.nan)
    assert d == [] and m == [] and n_cut == 0  # no departure: no pieces
    d, m, n_cut = rd.flight_records(row, [piece], 1250.0)
    assert n_cut == 1 and len(d) == 1 and len(m) == 1
    assert d[0]["t0"] == 1250.0 and d[0]["piece"] == 0 and d[0]["T"] == pytest.approx(349.0, abs=1.0)  # 350 s left (n - 250 samples)
    assert d[0]["n_glides"] == 2 and m[0]["n_glides"] == 2 and m[0]["T"] == d[0]["T"]
    d, m, n_cut = rd.flight_records(row, [piece], 1590.0)  # 10 s left: dropped
    assert n_cut == 0 and d == []
    d, m, _ = rd.flight_records(row, [piece], 1350.0)  # the first glide (100-300) ended, the second one stays
    assert d[0]["n_glides"] == 1
    d2, m2, _ = rd.flight_records(row, [piece], 1560.0)  # 40 s left, no glide: a decomposition piece, no model piece
    assert len(d2) == 1 and d2[0]["n_glides"] == 0 and m2 == []


# ------------------------------------------------------------------------------------------------ comparison helpers
def test_pair_shift_and_band():
    p = rcmp.pair(0.5, 0.6, [0.45, 0.55], [0.58, 0.62])
    assert p["shift"] == pytest.approx(0.1) and p["inside_band"] is False
    assert rcmp.pair(0.5, 0.52, [0.45, 0.55], None)["inside_band"] is True
    assert rcmp.pair(0.5, None)["shift"] is None


def test_quote_and_nearest_lag_and_runs():
    q = {"value": [1.0, None, 0.5], "band": [[0.9, 0.0, 0.4], [1.1, 0.0, 0.6]]}
    assert rcmp.quote(q, [10, 20, 30], 30) == (0.5, [0.4, 0.6])
    assert rcmp.quote(q, [10, 20, 30], 20) == (None, None) and rcmp.quote(q, [10, 20, 30], 40) == (None, None)
    assert rcmp.nearest_lag([60, 140, 170, 1000], 150) == 140  # log scale: 150 / 140 < 170 / 150
    assert rcmp.runs([1, 2, 3, 4, 5, 6], [False, True, True, False, True, True]) == [[2, 3], [5, 6]]
    assert rcmp.runs([1, 2, 3], [False, False, False]) == []


def test_clock_leads_ranges():
    lags = [10, 20, 30, 40]
    term = lambda v: {"value": v}
    t = {"alpha": {"lags": lags}, "terms": {"series": {"topology": term([0.1, 0.3, 0.2, 0.1]), "dynamics": term([0.2, 0.1, 0.3, 0.4])},
                                              "dominant": ["breaks", "topology", "dynamics", "dynamics"]}}
    r = rcmp.clock_leads(t)
    assert r["dynamics_above_topology"] == [[10, 10], [30, 40]] and r["dynamics_dominant"] == [[30, 40]] and r["last_lag"] == 40


# ------------------------------------------------------------------------------------------------ outputs
@pytest.mark.skipif(not (HAVE["summary"] and HAVE["vs"]), reason="relief80dep_summary.json / relief80dep_vs_uncut.json not built")
@lab_only
def test_comparison_agrees_with_the_two_summaries():
    U = json.loads((OUT / "relief80_summary.json").read_text())
    C = json.loads((OUT / "relief80dep_summary.json").read_text())
    V = json.loads((OUT / "relief80dep_vs_uncut.json").read_text())["summary"]
    assert set(C) == set(U) or set(C) <= set(U)  # the cut summary has the keys of the uncut one (sections of skipped subsets are empty)
    for t in rcmp.TERRAINS:
        for k in rcmp.OBJECTS:
            a = V["alpha"][t][k]["1000"]
            lu, lc = U["terrains"][t]["alpha"]["lags"], C["terrains"][t]["alpha"]["lags"]
            assert a["uncut"] == U["terrains"][t]["alpha"]["series"][k]["value"][lu.index(1000)]
            assert a["cut"] == C["terrains"][t]["alpha"]["series"][k]["value"][lc.index(1000)]
            assert a["shift"] == pytest.approx(a["cut"] - a["uncut"])
        assert V["counts"][t]["flights"]["cut"] <= V["counts"][t]["flights"]["uncut"]  # the cut leaves flights out, never adds
        assert 0 < V["counts"][t]["flights"]["cut"]
        for ph, d in V["durations"][t].items():
            assert d["cut"] == C["terrains"][t]["durations"]["phases"][ph]["km"]["median"]["value"]


@pytest.mark.skipif(not (HAVE["opening"] and HAVE["vs"]), reason="relief80dep_opening.json / relief80dep_vs_uncut.json not built")
@lab_only
def test_opening_comparison_and_rates():
    U = json.loads((OUT / "relief80_opening.json").read_text())
    C = json.loads((OUT / "relief80dep_opening.json").read_text())
    V = json.loads((OUT / "relief80dep_vs_uncut.json").read_text())["opening"]
    assert set(C) >= {"counts", "rho_hist", "rate_per_100km", "legs", "alpha"}
    for key, r in C["rate_per_100km"].items():
        assert r["band90"][0] <= r["per_100km"] <= r["band90"][1]
        assert r["n_flights"] <= U["rate_per_100km"][key]["n_flights"]  # flights with a departure only
        assert r["length_km"] < U["rate_per_100km"][key]["length_km"]  # the route after departure is shorter than the whole route
        assert V["rates"][key]["cut"] == r["per_100km"] and V["rates"][key]["uncut"] == U["rate_per_100km"][key]["per_100km"]
    for t in ("lowland", "low mountains", "high mountains"):
        n = C["counts"]["by_terrain"][t]
        assert n["all"] == n["returned"] + n["between"] + n["open"] and n["all"] <= U["counts"]["by_terrain"][t]["all"]
    for key, g in C["legs"]["groups"].items():
        assert g["n_flights"] <= U["legs"]["groups"][key]["n_flights"]


@pytest.mark.skipif(not (HAVE["summary"] and HAVE["vs"]), reason="relief80dep_summary.json / relief80dep_vs_uncut.json not built")
@lab_only
def test_comparison_terms_memory_clock_and_leads_match_the_summaries():
    U = json.loads((OUT / "relief80_summary.json").read_text())
    C = json.loads((OUT / "relief80dep_summary.json").read_text())
    V = json.loads((OUT / "relief80dep_vs_uncut.json").read_text())["summary"]
    for t in rcmp.TERRAINS:
        u, c = U["terrains"][t], C["terrains"][t]
        for k in rcmp.TERMS:
            for lag, p in V["terms"][t][k].items():
                lu, lc = u["alpha"]["lags"], c["alpha"]["lags"]
                if int(lag) in lu:
                    assert p["uncut"] == u["terms"]["series"][k]["value"][lu.index(int(lag))] or p["uncut"] is None
                if int(lag) in lc and p["cut"] is not None:
                    assert p["cut"] == c["terms"]["series"][k]["value"][lc.index(int(lag))]
        assert V["memory"][t]["ell_m"]["cut"] == c["memory"]["regime"]["ell_m"] and V["memory"][t]["min_C"]["uncut"] == u["memory"]["regime"]["min_C"]
        for km, p in V["memory"][t]["at_km"].items():
            if p["cut"] is not None:
                assert p["cut"] == c["memory"]["at"][km]["value"]
        for q, p in V["clock_rates"][t].items():
            assert p["cut"] == c["clock"]["quantities"][q]["value"] and p["uncut"] == u["clock"]["quantities"][q]["value"]
        # the clock leads: every lag of a run lies on the grid and dynamics > topology there
        lags = c["alpha"]["lags"]
        for a, b in V["clock_leads"][t]["cut"]["dynamics_above_topology"]:
            for lag in lags[lags.index(a):lags.index(b) + 1]:
                i = lags.index(lag)
                assert c["terms"]["series"]["dynamics"]["value"][i] > c["terms"]["series"]["topology"]["value"][i]


@pytest.mark.skipif(not (HAVE["summary"]), reason="relief80dep_summary.json not built")
@lab_only
def test_cut_summary_has_the_keys_of_the_uncut_one_and_sane_values():
    U = json.loads((OUT / "relief80_summary.json").read_text())
    C = json.loads((OUT / "relief80dep_summary.json").read_text())
    assert set(C["terrains"]["lowland"]) == set(U["terrains"]["lowland"]) and set(C) == set(U)
    assert C["params"]["departure"] == "dep3km" and U["params"].get("departure") is None
    for t in rcmp.TERRAINS:
        a = C["terrains"][t]["alpha"]
        for k in rcmp.OBJECTS:
            s = a["series"][k]
            assert len(s["value"]) == len(a["lags"]) and all(lo <= v <= hi for v, lo, hi in zip(s["value"], *s["band"]) if v is not None and lo is not None)
        assert a["lags"][-1] <= U["terrains"][t]["alpha"]["lags"][-1]  # the cut flights are shorter: the lag grid does not reach further
        assert 0.2 < C["terrains"][t]["clock"]["quantities"]["share_glide"]["value"] < 0.8


# ------------------------------------------------------------------------------------------------ relief80dep_extra.py (decomposition, cohorts, flown rate on the cut routes)
from analyses.motion.paper import relief80dep_extra as rx  # noqa: E402

EXTRA = FROZEN / "relief80dep_extra.json"


def test_flown_rows_cut_the_route_and_count_km_and_turnbacks_by_class(monkeypatch):
    cs = np.arange(0.0, 6001, 1000)  # a straight route of 6 km east, class 1 for x < 3000 m, class 4 beyond
    cx, cy = cs.copy(), np.zeros(7)
    monkeypatch.setattr(rx.pop, "cell_class", lambda terrain, x, y: np.where(np.asarray(x) < 3000, 1, 4))
    tb = np.array([500.0, 2500.0, 4500.0])
    km, n = rx.flown_rows(cs, cx, cy, tb, 0.0, None)
    assert np.allclose(km[[1, 4]], [3.0, 3.0]) and km.sum() == pytest.approx(6.0) and n[1] == 2 and n[4] == 1  # whole route (steps are classed by their midpoint)
    km, n = rx.flown_rows(cs, cx, cy, tb, 2000.0, None)  # from 2 km on: 1 km in class 1, 3 km in class 4, the first turn-back is dropped
    assert np.allclose(km[[1, 4]], [1.0, 3.0]) and n[1] == 1 and n[4] == 1
    km, n = rx.flown_rows(cs, cx, cy, tb, 6000.0, None)
    assert km.sum() == 0 and n.sum() == 0  # nothing left after the departure


@pytest.mark.skipif(not EXTRA.exists(), reason="relief80dep_extra.json not built")
def test_extra_legs_are_the_cut_opening_legs_and_compare_with_the_uncut_ones():
    E = json.loads(EXTRA.read_text())
    G = json.loads((OUT / "relief80dep_opening_legs.json").read_text())["groups"]
    U = json.loads((OUT / "relief80_opening_legs.json").read_text())["groups"]
    T = json.loads((OUT / "relief80_turns.json").read_text())["legs_and_decomposition"]
    for g, v in E["legs_and_decomposition"].items():
        d = G[g]["decomp_flight"]
        assert v["n_flights"] == G[g]["n_flights"] <= U[g]["n_flights"]
        for k in rx.AT_KM:
            assert v["at_km_flight_weighted"][k]["10"] == pytest.approx(d["at_km"][k]["10"]["value"], abs=1e-12)
        c = E["vs_uncut"]["legs"][g]
        assert c["C_all_10km"]["cut"] == pytest.approx(d["at_km"]["C_all"]["10"]["value"], abs=1e-12) and c["C_all_10km"]["uncut"] == pytest.approx(U[g]["decomp_flight"]["at_km"]["C_all"]["10"]["value"], abs=1e-12)
        assert c["C_all_10km"]["shift"] == pytest.approx(c["C_all_10km"]["cut"] - c["C_all_10km"]["uncut"])
        assert c["lobe_min_C_all"]["cut"] == pytest.approx(d["min_C_all"]["C"]["value"], abs=1e-12)
        # sum_n p_n C_n of the pairs: the weights p_n sum to one, so C_sum lies between the extreme class means
        p = [v["at_km_flight_weighted"][k]["10"] for k in ("p_0", "p_1")]
        assert 0 < p[0] < 1 and 0 <= p[1] <= 1 - p[0] + 1e-9
        assert abs(v["at_km_flight_weighted"]["C_sum"]["10"] - v["at_km_flight_weighted"]["C_all"]["10"]) < 0.05  # the weighting of pairs against flights moves C by < 0.05
        for k, r in v["route_cohorts"].items():
            assert r["n"] > 0 and r["lobe_min"]["value"] is not None  # (routes are shorter after the cut: flights move to a lower length class, so the counts are not ordered)
    for t in ("lowland", "low mountains", "high mountains"):  # whole-flight uncut legs of the opening file are those of relief80_turns.json (same estimator, same flights)
        assert E["legs_and_decomposition_uncut"][f"{t}/all"]["at_km_flight_weighted"]["C_all"]["10"] == pytest.approx(T[t]["at_km_flight_weighted"]["C_all"]["10"], abs=1e-6)
        assert E["legs_and_decomposition_uncut"][f"{t}/all"]["n_flights"] == T[t]["n_flights"]


@pytest.mark.skipif(not EXTRA.exists(), reason="relief80dep_extra.json not built")
def test_extra_flown_uncut_is_the_published_rate_and_cut_is_close_to_the_opening_rates():
    E = json.loads(EXTRA.read_text())["flown"]
    T = json.loads((OUT / "relief80_turns.json").read_text())["flown"]["by_profile_80"]
    R = json.loads((OUT / "relief80dep_opening_rates.json").read_text())
    names = {"lowland": "lowland", "low mountains": "low mountains", "high mountains": "high mountains"}
    for t, key in names.items():
        assert E["uncut"]["by_profile_80"][t]["per_100km"] == pytest.approx(T[t]["per_100km"], rel=1e-9)  # the same flights and routes as the uncut study
        c = E["cut"]["by_profile_80"][t]
        assert c["band90"][0] <= c["per_100km"] <= c["band90"][1] and c["n_flights"] < E["uncut"]["by_profile_80"][t]["n_flights"]
        assert c["per_100km"] == pytest.approx(R[f"{key}/all"]["per_100km"], rel=0.05)  # turn-backs by position (here) and by time (opening rates) after the departure
        assert c["n_turnbacks"] == pytest.approx(R[f"{key}/all"]["n_turnbacks"], rel=0.05)
    for blk in ("uncut", "cut"):
        a = E[blk]["by_class_flown"]["all"]
        tot_km = sum(v["length_km"] for v in a.values())
        tot_prof = sum(E[blk]["by_profile_80"][t]["length_km"] for t in names)
        assert 0.99 * tot_prof < tot_km <= tot_prof * (1 + 1e-9)  # km over the four Hammond classes: all of the route but the steps outside the map
        for v in a.values():
            assert v["band90"][0] <= v["per_100km"] <= v["band90"][1]
    for name, v in E["cut"]["by_class_flown"].items():
        assert all(c in v for c in ("plains", "hills", "low mountains", "high mountains"))


@pytest.mark.skipif(not HAVE["summary"] or not json.loads((OUT / "relief80dep_summary.json").read_text())["regions"], reason="regions not aggregated with the cut")
@lab_only
def test_cut_regions_are_parts_of_high_mountains():
    C = json.loads((OUT / "relief80dep_summary.json").read_text())
    U = json.loads((OUT / "relief80_summary.json").read_text())
    assert set(C["regions"]) == set(U["regions"]) == {"high/alps", "high/pyrenees"}
    high = C["terrains"]["high"]["counts"]["flights"]
    assert sum(r["counts"]["flights"] for r in C["regions"].values()) <= high  # a flight is in one region at most (the others are in neither)
    for k, r in C["regions"].items():
        assert r["counts"]["flights"] <= U["regions"][k]["counts"]["flights"]  # the cut leaves flights out
        lags = r["alpha"]["lags"]
        for lag in (60, 1000, 9350):
            q = r["alpha"]["at"]["flight"][str(lag)]
            assert q["band"][0] <= q["value"] <= q["band"][1] and q["value"] == r["alpha"]["series"]["flight"]["value"][lags.index(lag)]
        c = r["memory"]["at"]["10"]
        assert c["band"][0] <= c["value"] <= c["band"][1] and abs(c["u_m"] - 10e3) < 1e3


@pytest.mark.skipif(not EXTRA.exists(), reason="relief80dep_extra.json not built")
def test_extra_region_terms_match_the_decomposition_json_and_add_up():
    E = json.loads(EXTRA.read_text())["regions_terms"]
    for reg, d in E.items():
        raw = json.loads((rx.HERE.parent / "decomposition" / "out" / selection.OUT_MODE / reg.replace("/", "_") / "decomposition.json").read_text())
        i = raw["chain"]["lags"].index(1000)
        assert d["cut"]["terms"]["topology"]["1000"]["value"] == raw["terms"]["topology"]["value"][i]
        for mode in ("cut", "uncut"):
            for lag in ("1000", "9350"):
                t = {k: d[mode]["terms"][k][lag]["value"] for k in ("topology", "dynamics", "breaks", "composition", "flight")}
                assert sum(t[k] for k in ("topology", "dynamics", "breaks", "composition")) == pytest.approx(t["flight"], abs=5e-3)  # -ln alpha* = sum of the terms
        assert d["cut"]["flights"] <= d["uncut"]["flights"]


# ------------------------------------------------------------------------------------------------ relief80dep_chunks.py / relief80dep_rest.py / relief80dep_selection.py
# (same pilots, detector null, come-back, thermal reuse and selection test 1 on the routes after departure)
from analyses.motion.paper import relief80dep_chunks as rch  # noqa: E402

REST = rrest.OUT


def test_cut_arrays_start_at_the_departure_and_shift_the_turnbacks():
    cs = np.array([0.0, 500, 1000, 1500, 2000])
    cx, ct = cs * 2, cs / 10
    got = rch.cut_arrays(800.0, cs, [cx, ct], np.array([250.0, 1250.0, 1800.0]), np.array([1.0, 2.0, 3.0]))
    (ccs, ccx, cct), ts, ta = got
    assert np.allclose(ccs, [0, 200, 700, 1200]) and np.allclose(ccx, [1600, 2000, 3000, 4000]) and np.allclose(cct, [80, 100, 150, 200])  # interpolated first point, arrays follow
    assert np.allclose(ts, [450, 1000]) and np.allclose(ta, [2.0, 3.0])  # the turn-back before the departure is gone, the others shifted
    assert rch.cut_arrays(np.nan, cs, [cx], np.zeros(0), np.zeros(0)) is None and rch.cut_arrays(2000.0, cs, [cx], np.zeros(0), np.zeros(0)) is None
    assert np.allclose(rch.cut_arrays(0.0, cs, [cx], np.zeros(0), np.zeros(0))[0][0], cs)  # departure at the start: the whole route


def test_cut_chunk_counts_and_lengths():
    n = 3
    z = dict(i=np.arange(n), n_coarse=np.array([5, 5, 2]), n_tb=np.array([2, 0, 0]), cs=np.r_[np.arange(5) * 500.0, np.arange(5) * 500.0, [0.0, 500.0]], cx=np.r_[np.arange(5) * 500.0, np.zeros(5), [0.0, 500.0]],
             cy=np.zeros(12), ct=np.r_[np.arange(5) * 50.0, np.arange(5) * 50.0, [0.0, 50.0]], lx=np.zeros(12), ly=np.zeros(12), tb_s=np.array([300.0, 1700.0]), tb_ang=np.array([3.0, 3.0]), tb_flight=np.array([0, 0]))
    c = rch.cut_chunk(z, np.array([1000.0, np.nan, 600.0]))
    assert c["n_coarse"].tolist() == [3, 0, 0] and c["n_tb"].tolist() == [1, 0, 0]  # flight 1: no departure; flight 2: departs after its last point
    assert c["L_c"].tolist() == [1000.0, 0.0, 0.0] and c["chord"][0] == pytest.approx(1000.0) and c["duration"][0] == pytest.approx(100.0)
    assert c["tb_s"].tolist() == [700.0] and c["tb_flight"].tolist() == [0]


def test_pair_reads_values_and_bands_of_both_layouts():
    p = rrest.pair({"value": 0.5, "band": [0.4, 0.6]}, [0.7, [0.6, 0.8]])
    assert p == {"uncut": {"value": 0.5, "band": [0.4, 0.6]}, "cut": {"value": 0.7, "band": [0.6, 0.8]}}
    assert rrest.pair(None, [1, None])["uncut"] == {"value": None, "band": None}


DISK = rch.CUT_CHUNKS.exists() and rch.FEATURES.exists()


@pytest.mark.skipif(not DISK, reason="cut chunks not built (SSD_DATA not mounted?)")
def test_cut_chunks_match_the_departure_table_and_the_uncut_chunks():
    from analyses.motion.paper import departure as dp
    from analyses.motion.unified import relief80_common as rc

    t = pd.read_parquet(dp.TABLE, columns=["flight_id", "s_dep", "L", "t_dep"])
    f = pd.read_parquet(rch.FEATURES)
    assert (f["flight_id"].to_numpy() == t["flight_id"].to_numpy()).all()
    dep = t["t_dep"].notna().to_numpy()
    assert (f["L_c"].to_numpy()[~dep] == 0).all() and (f["n_tb"].to_numpy()[~dep] == 0).all()
    assert np.allclose(f["L_c"].to_numpy()[dep], (t["L"] - t["s_dep"]).to_numpy()[dep], atol=1.0)  # route after the departure
    assert (f["n_tb"] <= pd.concat([pd.Series(np.load(g)["n_tb"]) for g in rc.chunk_files()], ignore_index=True).to_numpy()).all()  # the cut never adds turn-backs
    for u in rch.LAGS_KM:
        assert (f[f"cc_{u}"] >= 0).all() and (f[f"cc_{u}"][f["L_c"] < u * 1e3] == 0).all()  # no pair at a lag longer than the route
        assert (f[f"cn_{u}"].abs() <= f[f"cc_{u}"] + 1e-6).all()  # sum of cosines <= number of pairs


@pytest.mark.skipif(not rrest.EVENTS_CUT.exists() or not DISK, reason="cut events not built")
def test_cut_events_k_follow_the_sorted_turnbacks_of_the_cut_route():
    from analyses.motion.paper import departure as dp
    from analyses.motion.unified import relief80_common as rc

    ev = pd.read_parquet(rrest.EVENTS_CUT, columns=["flight_id", "k", "s_m"]).set_index(["flight_id", "k"])["s_m"]
    t = pd.read_parquet(dp.TABLE, columns=["flight_id", "s_dep"])
    ids, sdep = t["flight_id"].to_numpy(), t["s_dep"].to_numpy()
    files = sorted(rch.CUT_CHUNKS.glob("chunk_*.npz"))
    base = sum(len(np.load(g)["i"]) for g in files[:30])
    z = np.load(files[30])
    ot = np.r_[0, np.cumsum(z["n_tb"])]
    n = 0
    for r in range(len(z["i"])):
        for k, s in enumerate(np.sort(z["tb_s"][ot[r]:ot[r + 1]])):
            assert abs(ev.loc[(ids[base + r], k)] - sdep[base + r] - s) < 1.0
            n += 1
    assert n > 100


SAMEJ, NULLJ, BACKJ, THERMJ = rrest.SAME, rrest.NULL, rrest.BACK, rrest.THERM


@pytest.mark.skipif(not SAMEJ.exists(), reason="relief80dep_same_pilots.json not built")
def test_same_pilots_cut_bands_and_populations():
    C = json.loads(SAMEJ.read_text())["pairs"]
    U = json.loads((OUT / "relief80_extra.json").read_text())["same_pilots"]["pairs"]
    assert set(C) == set(U)
    for k, c in C.items():
        assert c["flights"]["all_A"] <= U[k]["flights"]["all_A"] and c["flights"]["all_B"] <= U[k]["flights"]["all_B"]  # flights with a departure only
        for s, st in c["stats"].items():
            for name, q in st.items():
                if q["value"] is not None:
                    assert q["band"][0] <= q["value"] <= q["band"][1] or name.startswith(("diff", "ratio")) and q["band"][0] - 1e-9 <= q["value"] <= q["band"][1] + 1e-9
    r = C["open/lowland|high mountains"]["stats"]["rate_per_100km"]
    assert r["all_A"]["value"] < U["open/lowland|high mountains"]["stats"]["rate_per_100km"]["all_A"]["value"]  # the cut removes the launch turn-backs of the lowland
    assert r["ratio_all"]["value"] == pytest.approx(r["all_B"]["value"] / r["all_A"]["value"])


@pytest.mark.skipif(not NULLJ.exists(), reason="relief80dep_null_compare.json not built")
def test_detector_null_cut_real_minus_null_is_the_diff_and_c1_is_negative():
    d = json.loads(NULLJ.read_text())
    for mode in ("cut", "uncut"):
        for g, r in d[mode].items():
            for km in ("10", "30"):
                x = r["at_km"]["C_1"][km]
                assert x["diff"]["value"] == pytest.approx(x["real"]["value"] - x["null"]["value"], abs=1e-9)
                assert x["real"]["band"][0] <= x["real"]["value"] <= x["real"]["band"][1]
            assert r["at_km"]["C_1"]["10"]["real"]["value"] < 0 and r["at_km"]["C_1"]["10"]["null"]["value"] < 0  # C_1 < 0 is the detector, in the data and in the null
    for g in d["cut"]:
        assert d["cut"][g]["real"]["n_flights"] <= d["uncut"][g]["real"]["n_flights"]
    U = json.loads((rch.rc.OUT / "null_compare.json").read_text())["groups"]  # the uncut run of this module on the cells of relief80_legs.py is the published one
    for g in ("lowland", "high mountains"):
        assert d["uncut"][g]["at_km"]["C_1"]["10"]["real"]["value"] == pytest.approx(U[g]["at_km"]["C_1"]["10"]["real"]["value"], abs=1e-9)


@pytest.mark.skipif(not BACKJ.exists(), reason="relief80dep_comeback.json not built")
def test_comeback_cut_has_the_keys_of_the_uncut_one_and_fewer_turnbacks():
    C = json.loads(BACKJ.read_text())["cells"]
    U = json.loads((OUT / "relief80_comeback.json").read_text())["cells"]
    assert set(C) == set(U)
    for k, c in C.items():
        assert c["n_kept"] <= U[k]["n_kept"] and c["n_flights"] <= U[k]["n_flights"]
        for s in ("idx1", "idx3"):
            v, (lo, hi) = c[s]["data"]
            assert lo <= v <= hi and 0 <= v <= 1
            assert c[s]["diff"][0] == pytest.approx(c[s]["data"][0] - c[s]["null"][0])
    a = C["high mountains/alps|all|return"]
    assert a["idx1"]["diff"][1][0] > 0 and a["C_10_10"]["data"][0] < 0  # the Alpine way back runs near the way out, with the reversed heading


@pytest.mark.skipif(not THERMJ.exists(), reason="relief80dep_thermals.json not built")
def test_thermal_reuse_cut_shares_and_differences():
    C = json.loads(THERMJ.read_text())["cells"]
    U = json.loads((OUT / "relief80_thermals.json").read_text())["cells"]
    assert set(C) == set(U)
    for c, sets in C.items():
        for s, e in sets.items():
            assert e["n_turnbacks"] <= U[c][s]["n_turnbacks"]
            for name in ("own500", "same_day500", "other_day500", "null500"):
                v, (lo, hi) = e[name]
                assert 0 <= lo <= v <= hi <= 1
            assert e["diff_own500_minus_other_day500"][0] == pytest.approx(e["own500"][0] - e["other_day500"][0])
    assert C["high mountains/alps"]["matched"]["own500"][0] > 3 * C["high mountains/alps"]["matched"]["null500"][0]  # the corridor, not the geometry, explains most of the reuse


@pytest.mark.skipif(not REST.exists(), reason="relief80dep_rest.json not built")
def test_rest_json_quotes_the_component_files():
    R = json.loads(REST.read_text())
    S = json.loads(SAMEJ.read_text())["pairs"]
    p = R["same_pilots"]["open/lowland|high mountains"]
    assert p["C_30km_diff_all"]["cut"]["value"] == S["open/lowland|high mountains"]["stats"]["C_30km"]["diff_all"]["value"]
    assert p["rate_ratio_same"]["cut"]["band"] == S["open/lowland|high mountains"]["stats"]["rate_per_100km"]["ratio_same"]["band"]
    N = json.loads(NULLJ.read_text())
    assert R["detector_null"]["all"]["C_1_10km_real"]["cut"]["value"] == N["cut"]["all"]["at_km"]["C_1"]["10"]["real"]["value"]
    B = json.loads(BACKJ.read_text())["cells"]
    assert R["comeback"]["high mountains/alps|all"]["idx1_data"]["cut"]["value"] == B["high mountains/alps|all|return"]["idx1"]["data"][0]
    T = json.loads(THERMJ.read_text())["cells"]
    assert R["thermal_reuse"]["high mountains/alps"]["own500"]["cut"]["value"] == T["high mountains/alps"]["matched"]["own500"][0]
    if "selection_test1" in R:
        for key, a in R["selection_test1"]["alpha"].items():
            for part in ("whole", "outward"):
                v = a["cut"][part]["3000"]
                assert a["cut"][part]["3000"]["lag"] == 2760 and v["band"][0] <= v["value"] <= v["band"][1]


SELJ = FROZEN / "relief80dep_selection.json"


@pytest.mark.skipif(not SELJ.exists(), reason="relief80dep_selection.json not built")
def test_selection_cut_outward_is_straighter_than_whole_for_returned_flights():
    A = json.loads(SELJ.read_text())["alpha"]
    for terr in ("lowland", "low mountains", "high mountains"):
        a = A[f"{terr}/returned"]["cut"]
        assert a["outward"]["3000"]["value"] > a["whole"]["3000"]["value"]  # the way back lowers alpha*: cut at the farthest point it stays high
        assert a["outward"]["3000"]["value"] > 0.5
        assert a["outward"]["flights_total"] <= a["whole"]["flights_total"]
