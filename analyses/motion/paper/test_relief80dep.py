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
from analyses.motion.paper import relief80dep_compare as rcmp
from analyses.motion.unified import relief80_legs as rl

OUT = rcmp.OUT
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
