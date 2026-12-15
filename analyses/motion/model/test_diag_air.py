"""Tests of diag_air.py: the track measures on constructed tracks, and the numbers of out/icrw_open/diag_air.json against the records of the cache.

    MOTION_POPULATION=relief80 common/memguard.sh 3 python -m pytest analyses/motion/model/test_diag_air.py
"""

import json
import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pytest

from analyses.motion.model import diag_air as da
from analyses.motion.model import icrw_open as io

JSON = da.OUT / "diag_air.json"
needs = pytest.mark.skipif(not JSON.exists() or not (io.cache_dir() / "diag_air" / "sample.parquet").exists(), reason="diag_air run is not there")


def track(segments):
    """1 s track from [(seconds, vx, vy, glide)]."""
    v = np.vstack([np.tile([vx, vy], (n, 1)) for n, vx, vy, _ in segments])
    g = np.concatenate([np.full(n, gl, bool) for n, _, _, gl in segments])
    xy = np.vstack([[0.0, 0.0], np.cumsum(v, axis=0)])
    return xy, np.r_[g, g[-1]]


def test_backward_break_and_downwind_glides():
    xy, g = track([(400, 10.0, 0, True), (100, -2.0, 0, False), (400, 10.0, 0, True)])
    r = da.analyse_track([(0.0, xy, g)], 0.0, lambda t: (2.0, 0.0))  # wind to the east, the route goes east
    assert len(r["b_ang"]) == 1 and r["b_ang"][0] == pytest.approx(180.0) and r["b_cos"][0] == pytest.approx(-1.0)
    assert r["b_len"][0] == pytest.approx(200.0, rel=0.08)  # the leg shares its end fixes with the glides
    assert np.allclose(r["g_cos"], 1.0) and len(r["g_dur"]) == 2
    assert r["break_time_share"] == pytest.approx(100 / 901, rel=0.02)


def test_turnback_inside_a_break_and_inside_a_glide():
    # glide east 4 km, break: east 1.5 km then back west 3 km, then glide west: the reversal is in the break
    xy, g = track([(400, 10.0, 0, True), (300, 5.0, 0, False), (300, -10.0, 0, False), (400, -10.0, 0, True)])
    r = da.analyse_track([(0.0, xy, g)], 0.0, lambda t: (0.0, 0.0))
    assert r["n_tb"] == 1 and r["tb_win"][0] > 0.5 and r["tb_piv"][0] > 0.8
    # the same reversal made in a glide
    xy, g = track([(600, 10.0, 0, True), (600, -10.0, 0, True), (200, 0.0, 0, False)])
    r = da.analyse_track([(0.0, xy, g)], 0.0, lambda t: (0.0, 0.0))
    assert r["n_tb"] == 1 and r["tb_win"][0] < 0.2 and r["tb_piv"][0] == pytest.approx(0.0)


def test_departure_cut_wind_threshold_and_arc_split():
    xy, g = track([(300, 10.0, 0, True)] * 1 + [(60, 0.0, 0, False)] + [(300, 10.0, 0, True)] * 8 + [(60, 0.0, 0, False)] + [(300, 10.0, 0, True)])
    r = da.analyse_track([(0.0, xy, g)], 0.0, lambda t: (1.0, 0.0))
    ga = r["g_arc"]
    assert ga.min() < da.ARC_NEAR_M < da.ARC_FAR_M < ga.max()
    assert np.isnan(r["b_cos"]).sum() == 0
    r0 = da.analyse_track([(0.0, xy, g)], 0.0, lambda t: (0.1, 0.0))  # weak wind: no downwind direction
    assert len(r0["g_cos"]) == 0 and np.isnan(r0["b_cos"]).all() and len(r0["b_ang"]) == 2
    rc = da.analyse_track([(0.0, xy, g)], 700.0, lambda t: (1.0, 0.0))  # departure after the first break
    assert len(rc["b_ang"]) < len(r["b_ang"]) and rc["time_s"] < r["time_s"]


def test_stats_weighted_median_and_shares():
    assert da.wmedian(np.array([10.0, 20.0, 170.0]), np.array([1.0, 1.0, 5.0])) == 170.0
    rec = {"fid": 1, "n_tb": 2, "tb_win": np.array([0.9, 0.2]), "tb_piv": np.array([1.0, 0.0]), "break_time_share": 0.4, "time_s": 1000.0, "b_ang": np.array([30.0, 150.0]),
           "b_cos": np.array([0.5, -0.5]), "b_len": np.array([100.0, 300.0]), "g_dur": np.array([100.0, 300.0]), "g_cos": np.array([1.0, 0.0]), "g_arc": np.array([1000.0, 30000.0]), "g_rel": np.zeros(2),
           "b_sang": np.array([30.0, -150.0]), "b_next_break": np.array([-30.0, 150.0]), "b_next_prev": np.array([0.0, 10.0])}
    s = da.stats([rec])
    assert s["tb_share_window_mostly_break"] == 0.5 and s["route_break_time_share"] == 0.4
    assert s["break_share_backward"] == 0.5 and s["break_share_backward_chordweighted"] == 0.75
    assert s["break_cos_wind_mean"] == 0.0 and s["break_cos_wind_mean_chordweighted"] == pytest.approx(-0.25)
    assert s["glide_cos_downwind_timeweighted"] == pytest.approx(0.25) and s["glide_cos_downwind_first5km"] == 1.0 and s["glide_cos_downwind_after20km"] == 0.0
    assert s["n_breaks_with_next_glide"] == 2 and s["next_glide_closer_to_break_share"] == 0.0 and s["next_glide_vs_previous_glide_median_abs_deg"] == 5.0 and s["next_glide_vs_break_median_abs_deg"] == 90.0


@needs
def test_json_numbers_recompute_from_the_records():
    io.setup()
    cache = io.cache_dir()
    import pandas as pd

    smp = pd.read_parquet(cache / "diag_air" / "sample.parquet").set_index("flight_id")
    recs = da.read_records(cache)
    res = json.loads(JSON.read_text())
    for t, code in enumerate(io.TERR):
        for name, c in da.CLASSES.items():
            d = [r for r in recs if smp.loc[r["fid"], "ti"] == t and (smp.loc[r["fid"], "main"] if c is None else smp.loc[r["fid"], "wcls"] == c)]
            J = res["terrains"][code][name]["data"]
            if J is None:
                assert len(d) < da.MIN_CELL
                continue
            S = da.stats(d)
            assert J["n_flights"] == len(d) >= da.MIN_CELL and J["n_air_turnbacks"] == S["n_air_turnbacks"]
            for k, v in S.items():
                if not k.startswith("n_") and np.isfinite(v):
                    assert J[k]["value"] == pytest.approx(v, abs=1e-12), (code, name, k)
                    assert J[k]["lo"] <= v <= J[k]["hi"] or abs(J[k]["lo"] - v) < 0.02 or abs(J[k]["hi"] - v) < 0.02, (code, name, k)
    # the sample: 3000 main flights per terrain, all with a wind estimate
    for t in range(3):
        assert int(((smp["ti"] == t) & smp["main"]).sum()) == da.SAMPLE


@needs
def test_values_in_range_and_histograms_normalised():
    res = json.loads(JSON.read_text())
    for code in io.TERR:
        for cell in res["terrains"][code].values():
            for src in ("data", "model_B"):
                J = cell.get(src)
                if not J:
                    continue
                assert 0 <= J["tb_share_window_mostly_break"]["value"] <= 1 and 0 <= J["break_share_backward"]["value"] <= 1
                assert 0 <= J["break_angle_median_deg"]["value"] <= 180 and -1 <= J["glide_cos_downwind_timeweighted"]["value"] <= 1
        H = res["hist"][code]
        assert sum(H["break_angle_share"]) == pytest.approx(1.0) and sum(H["break_angle_share_chordweighted"]) == pytest.approx(1.0) and sum(H["glide_rel_share_timeweighted"]) == pytest.approx(1.0)


def test_signed_break_angle_and_next_glide_statistics():
    # glide east, break north-east (+45 deg), next glide east again: the break angle is +45, the next glide returns to the preceding glide
    xy, g = track([(400, 10.0, 0, True), (100, 4.0, 4.0, False), (400, 10.0, 0, True)])
    r = da.analyse_track([(0.0, xy, g)], 0.0, lambda t: (0.0, 0.0))
    assert r["b_sang"][0] == pytest.approx(45.0, abs=1.0) and r["b_ang"][0] == pytest.approx(abs(r["b_sang"][0]))
    assert r["b_next_prev"][0] == pytest.approx(0.0, abs=1.0) and r["b_next_break"][0] == pytest.approx(-45.0, abs=1.0)


@needs
def test_jump_quantiles_and_the_wind_classes_of_the_json():
    res = json.loads(JSON.read_text())
    for code in io.TERR:
        q = np.array(res["hist"][code]["jump_quantiles_deg"])
        assert len(q) == 1001 and np.all(np.diff(q) >= 0) and -180 <= q[0] and q[-1] <= 180 and abs(q[500]) < 10  # median near 0: forwards and backwards symmetric
        assert res["hist"][code]["n_jump_angles"] > 1000
        for name in ("all", "0-2", "2-3", "3-4", ">4"):
            J = res["terrains"][code][name]["data"]
            assert J["next_glide_vs_previous_glide_median_abs_deg"]["value"] < J["next_glide_vs_break_median_abs_deg"]["value"]  # the next glide goes back to the preceding glide
            assert J["next_glide_closer_to_break_share"]["value"] < 0.5
