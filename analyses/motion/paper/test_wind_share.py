"""Tests of wind_share.py: the share / histogram code on a synthetic table, and the frozen JSON against a recount of the per-flight table (skipped without the disks)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analyses.motion import freeze as fz
from analyses.motion.paper import wind_share as ws
from analyses.motion.paper import wind_terrain as wt

JSON_FILE = fz.PAPER_OUT / "freeze" / "relief80_wind_share.json"
DISK = Path("/Volumes/SSD_DATA").exists()


def synthetic(n=3000, seed=1):
    """A flight table with the columns wind_share reads: three terrains, wind exponential per terrain, come-home probability falling with the wind in LL only."""
    rng = np.random.default_rng(seed)
    prof = rng.choice(["lowland", "low mountains", "high mountains"], n)
    W = rng.exponential({"lowland": 4.0, "low mountains": 3.0, "high mountains": 1.5}[prof[0]], n) * np.where(prof == "lowland", 1.0, 0.8)
    W[rng.random(n) < 0.1] = np.nan  # no wind estimate
    p_home = np.where(prof == "lowland", 0.1, 0.5)
    rho = np.where(rng.random(n) < p_home, rng.uniform(0, 0.8, n), rng.uniform(0.8, 1, n))
    cls = np.where(rho < 0.2, "returned", np.where(rho > 0.8, "open", "between"))
    t = pd.DataFrame({"flight_id": np.arange(n), "pilot": rng.integers(0, 60, n), "date": rng.choice([f"2020-01-{d:02d}" for d in range(1, 29)], n), "profile_80": prof, "cls": cls, "W": W})
    t["wcls"] = wt.wind_class(t["W"].to_numpy())
    return t


def recount(t, tt, weighted):
    """Flights of terrain tt with a wind and a rho class, with the weight column w (a recount in pandas, independent of wind_share: n / n_with_wind of the (terrain, rho class) cell, or 1)."""
    d = t[(t["profile_80"] == ws.PROFILE[tt]) & t["cls"].isin(["returned", "between", "open"])]
    cell = d.groupby("cls")["wcls"].agg(n="size", nw=lambda x: int((x >= 0).sum()))
    d = d[d["wcls"] >= 0].copy()
    d["w"] = d["cls"].map(cell["n"] / cell["nw"]) if weighted else 1.0
    return d


def wmean(d, flag):
    return float((d["w"] * flag).sum() / d["w"].sum())


def test_bins_are_half_ms_and_the_last_is_open():
    assert ws.bin_index([0.0, 0.49, 0.5, 7.49, 7.5, 30.0]).tolist() == [0, 0, 1, 14, 15, 15]


def test_weighted_median_of_sorted_values():
    assert ws.weighted_median(np.array([1.0, 2.0, 3.0]), np.ones(3)) == 2.0
    assert ws.weighted_median(np.array([1.0, 2.0, 3.0]), np.array([5.0, 1.0, 1.0])) == 1.0
    assert np.isnan(ws.weighted_median(np.array([]), np.array([])))


def test_stats_on_a_hand_made_terrain():
    t = pd.DataFrame({"profile_80": ["lowland"] * 6, "cls": ["returned", "between", "open", "open", "open", "returned"], "W": [0.5, 1.0, 2.5, 3.5, 5.0, 9.0], "wcls": [0, 0, 1, 2, 3, 3]})
    a = ws.terrain_arrays(t, np.ones(6, bool))
    s = ws.stats(a, np.ones(6))
    assert s["class_share"].tolist() == pytest.approx([2 / 6, 1 / 6, 1 / 6, 2 / 6])
    assert s["hist"].sum() == pytest.approx(1) and s["hist"][15] == pytest.approx(1 / 6) and s["hist"][1] == pytest.approx(1 / 6) and s["hist"][0] == 0
    assert s["home"].tolist() == pytest.approx([1.0, 0.0, 0.0, 0.5]) and s["ret"].tolist() == pytest.approx([0.5, 0.0, 0.0, 0.5])
    assert s["home_all"] == pytest.approx(3 / 6) and s["ret_all"] == pytest.approx(2 / 6)
    assert s["median"] == 2.5  # weights 1: the first sorted value whose cumulative weight reaches half of the total (3 of 6) is the 3rd (the lower median)
    w = np.array([1, 1, 1, 1, 1, 0.0])  # a zero weight (flight not drawn) drops the flight
    s0 = ws.stats(a, w)
    assert s0["class_share"][3] == pytest.approx(1 / 5) and s0["home_all"] == pytest.approx(2 / 5)


def test_json_shares_sum_to_one_cells_are_null_under_30_and_match_a_recount():
    t = synthetic()
    j = ws.analysis_json(t, n_boot=40)
    for tt in ws.TERRAINS:
        for b, weighted in ((j["terrains"][tt], True), (j["terrains"][tt]["unweighted"], False)):
            d = recount(t, tt, weighted)
            assert sum(c["value"] for c in b["class_share"].values()) == pytest.approx(1.0)
            assert sum(c["value"] for c in b["histogram"]["share"]) == pytest.approx(1.0)
            assert sum(c["flights"] for c in b["class_share"].values()) == b["flights_with_wind"] == len(d)
            for k, flag in (("come_home", d["cls"] != "open"), ("returned", d["cls"] == "returned")):
                assert b[k]["pooled"]["value"] == pytest.approx(wmean(d, flag))
                for j_, c in enumerate(ws.CLASSES):
                    mc = d["wcls"] == j_
                    cell = b[k][c]
                    assert cell["flights"] == int(mc.sum()) and b["class_share"][c]["value"] == pytest.approx(d.loc[mc, "w"].sum() / d["w"].sum())
                    if mc.sum() >= ws.MIN_FLIGHTS:
                        assert cell["value"] == pytest.approx(wmean(d[mc], flag[mc]))
                    else:
                        assert cell["value"] is None and cell["band"] == [None, None]


def test_unweighted_median_is_the_lower_median_of_the_flights_with_wind():
    t = synthetic(seed=3)
    j = ws.analysis_json(t, n_boot=10)
    for tt in ws.TERRAINS:
        W = np.sort(t.loc[(t["profile_80"] == ws.PROFILE[tt]) & (t["wcls"] >= 0), "W"].to_numpy())
        v = j["terrains"][tt]["unweighted"]["median_wind"]["value"]
        assert v == W[(len(W) - 1) // 2] and v <= W[len(W) // 2]  # the lower median


def test_coverage_weights_restore_a_class_that_is_under_covered():
    t = synthetic(n=6000, seed=2)
    drop = (t["cls"] == "between") & (np.random.default_rng(5).random(len(t)) < 0.7)  # 70% of the between flights have no wind
    t.loc[drop, ["W", "wcls"]] = [np.nan, -1]
    cov, v = ws.coverage_json(t)
    for tt in ws.TERRAINS:
        assert cov[tt]["between"]["share"] == pytest.approx(0.3 * 0.9, abs=0.08)
        assert cov[tt]["open"]["share"] == pytest.approx(0.9, abs=0.05)
    a, ai = ws.terrain_arrays(t, ws.terrain_mask(t, "HM")), ws.terrain_arrays(t, ws.terrain_mask(t, "HM"), v)
    m = ws.terrain_mask(t, "HM")
    truth = (t.loc[m, "cls"] != "open").mean()
    assert abs(ws.stats(ai, np.ones(len(ai["rows"])))["home_all"] - truth) < abs(ws.stats(a, np.ones(len(a["rows"])))["home_all"] - truth)


def test_paper_check_reports_the_difference_in_points():
    blk = {"come_home": {"pooled": {"value": 0.6}}, "returned": {"pooled": {"value": 0.3}}}
    blocks = {tt: {"flights_with_wind": 10, **blk, "unweighted": {"come_home": {"pooled": {"value": 0.5}}, "returned": {"pooled": {"value": 0.4}}}} for tt in ws.TERRAINS}
    c = {"all": 100, "returned": 25, "between": 30, "open": 45}
    r = ws.paper_check(blocks, {"counts": {"by_terrain": {n: c for n in ws.PROFILE.values()}}})
    assert r["LL"]["come_home"]["paper"] == pytest.approx(0.55) and r["LL"]["come_home"]["difference_pp"] == pytest.approx(5.0)
    assert r["HM"]["returned"]["difference_pp"] == pytest.approx(5.0) and r["HM"]["returned"]["unweighted_difference_pp"] == pytest.approx(15.0)


def test_figure_draws_from_a_json(tmp_path):
    t = synthetic()
    j = ws.analysis_json(t, n_boot=20)
    src = tmp_path / "s.json"
    src.write_text(json.dumps(j))
    cell = lambda v: {"flights": 100, "route_length_air_over_ground": {"value": v, "band": [v - 0.05, v + 0.05]}}  # noqa: E731
    air = tmp_path / "a.json"
    air.write_text(json.dumps({"cells": {tt: {"open": {"40-80km": {**{c: cell(0.6 + 0.05 * i) for i, c in enumerate(ws.CLASSES)}, "covered": cell(0.7)}}} for tt in ws.TERRAINS}}))
    ws.figure(src, dirs=(tmp_path,), air=air)
    assert (tmp_path / "wind_share.pdf").stat().st_size > 1000 and (tmp_path / "wind_share.png").exists()


def test_air_over_ground_reads_the_open_40_80_cells():
    c = {"flights": 50, "route_length_air_over_ground": {"value": 0.8, "band": [0.7, 0.9]}}
    r = ws.air_over_ground({"cells": {tt: {"open": {"40-80km": {"0-2": c, "covered": c}}} for tt in ws.TERRAINS}})
    assert r["HM"]["0-2"] == {"flights": 50, "value": 0.8, "band": [0.7, 0.9]} and "covered" in r["LL"]


# ------------------------------------------------------------------------------------------------------------ against the frozen run
needs_run = pytest.mark.skipif(not (DISK and JSON_FILE.exists()), reason="/Volumes/SSD_DATA not mounted or out/freeze/relief80_wind_share.json not built")


@pytest.fixture(scope="module")
def table():
    w = wt.read_windows()
    return wt.load_table(wt.flight_wind(w))


@needs_run
def test_frozen_json_equals_a_recount_of_the_per_flight_table(table):
    t, JJ = table, json.loads(JSON_FILE.read_text())["terrains"]
    for tt in ws.TERRAINS:
        for b, weighted in ((JJ[tt], True), (JJ[tt]["unweighted"], False)):
            d = recount(t, tt, weighted)
            assert b["flights_with_wind"] == len(d)
            for j, c in enumerate(ws.CLASSES):
                mc = d["wcls"] == j
                assert b["class_share"][c]["flights"] == int(mc.sum()) and b["class_share"][c]["value"] == pytest.approx(d.loc[mc, "w"].sum() / d["w"].sum())
                for k, flag in (("come_home", d["cls"] != "open"), ("returned", d["cls"] == "returned")):
                    cell = b[k][c]
                    assert cell["flights"] == int(mc.sum())
                    if mc.sum() >= ws.MIN_FLIGHTS:
                        assert cell["value"] == pytest.approx(wmean(d[mc], flag[mc])) and cell["band"][0] <= cell["value"] <= cell["band"][1]
                    else:
                        assert cell["value"] is None
            assert sum(c["value"] for c in b["class_share"].values()) == pytest.approx(1.0)
            assert sum(c["value"] for c in b["histogram"]["share"]) == pytest.approx(1.0)
            assert b["come_home"]["pooled"]["value"] == pytest.approx(wmean(d, d["cls"] != "open"))
            assert b["returned"]["pooled"]["value"] == pytest.approx(wmean(d, d["cls"] == "returned"))
        d = recount(t, tt, True)  # the weighted median of the headline: first sorted wind whose cumulative weight reaches half
        o = d.sort_values("W")
        assert JJ[tt]["median_wind"]["value"] == o["W"].to_numpy()[np.searchsorted(o["w"].cumsum().to_numpy(), 0.5 * o["w"].sum())]


@needs_run
def test_frozen_weighted_shares_reproduce_the_papers_and_the_unweighted_ones_do_not():
    """The wind cache holds ~10-15% of the between flights: without weights the returned share is far above the paper's; with the weights the pooled shares are the paper's (< 1 pp)."""
    p = json.loads(JSON_FILE.read_text())
    assert set(p["pooled_vs_paper"]) == set(ws.TERRAINS) and set(p["coverage"]) == set(ws.TERRAINS)
    for tt in ws.TERRAINS:
        for k in ("come_home", "returned"):
            r = p["pooled_vs_paper"][tt][k]
            assert r["difference_pp"] == pytest.approx(100 * (r["with_wind"] - r["paper"]))
            assert abs(r["difference_pp"]) < 1.0, (tt, k, r)
    assert p["pooled_vs_paper"]["HM"]["returned"]["unweighted_difference_pp"] > 10
