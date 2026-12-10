"""Tests of air_legs.py: the arcs and angles on synthetic routes, the cache against the motion paper's air-frame cache (skipped without the disk), and every number of out/freeze/air_legs.json."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analyses.motion.model import air_legs as al
from analyses.motion.paper import wind_air as wa
from analyses.motion.paper import wind_terrain as wt

JSON = al.HERE / "out" / "freeze" / "air_legs.json"
if not JSON.exists():
    JSON = al.SHARED / "air_legs.json"  # the shared copy written by the freeze run (out/ is git-ignored)
MOTION_JSON = Path(os.environ.get("XC_MOTION_OUT", "/Users/matteodisante/local_master_thesis/xc-lab/analyses/motion/paper/out/freeze")) / "relief80_wind_air.json"
need_json = pytest.mark.skipif(not JSON.exists(), reason="run the analysis stage under XC_FREEZE=1")
need_cache = pytest.mark.skipif(not (al.CACHE.exists() and wa.AIR_ROUTE.exists() and len(list(al.CACHE.glob("chunk_*.npz"))) > 300), reason="needs the disks and the finished build")


# ------------------------------------------------------------------------------------------------------ synthetic routes
def out_and_back(wind_y=9.0, va=10.0, hours=1.0, dt=5.0):
    """East at va m/s through the air for `hours`, then west for `hours`, in a constant north wind: fixes every dt s, ground positions."""
    n = int(hours * 3600 / dt)
    v = np.r_[np.tile([va, wind_y], (n, 1)), np.tile([-va, wind_y], (n, 1))]
    t = np.arange(2 * n + 1) * dt
    pos = np.vstack([[0.0, 0.0], np.cumsum(v * dt, axis=0)])
    return t, pos[:, 0], pos[:, 1]


def test_reversal_arc_is_measured_from_the_departure():
    t, x, y = out_and_back(wind_y=0.0)  # turn-back after 36 km, route 72 km
    s, ang, L = al.route_arcs(t, x, y, 0.0)
    assert len(s) == 1 and s[0] == pytest.approx(36e3, abs=1500) and L == pytest.approx(72e3, abs=600)
    assert abs(abs(ang[0]) - np.pi) < 0.2
    s2, _, L2 = al.route_arcs(t, x, y, 1000.0)  # departure after 10 km
    assert s2[0] == pytest.approx(26e3, abs=1500) and L2 == pytest.approx(62e3, abs=600)


def test_turn_back_before_the_departure_is_not_a_leg_end():
    t, x, y = out_and_back(wind_y=0.0)
    s, _, L = al.route_arcs(t, x, y, 4000.0)  # departure after the turn-back
    assert len(s) == 0 and L == pytest.approx(72e3 - 40e3, abs=600)


def test_arcs_reproduce_the_counts_and_lengths_of_wind_air():
    """The same route, detector and cut as wind_air.route_numbers: same number of turn-backs after the departure and same route length, in both frames."""
    t, x, y = out_and_back()
    wins, fb = {0: (0.0, 9.0), 1: (0.0, 9.0)}, (0.0, 9.0)
    for t_dep in (0.0, 1500.0, 5000.0):
        got = al.flight_arcs(t, x, y, wins, fb, 0.0, t_dep)
        xa, ya = wa.air_positions(t, x, y, wins, fb, 0.0)
        for f, (px, py) in (("g", (x, y)), ("a", (xa, ya))):
            ref = wa.route_numbers(t, px, py, t_dep)
            assert len(got[f][0]) == ref["n_after"] and got[f][2] == pytest.approx(ref["L_after"])


def test_the_air_frame_sees_the_reversal_the_wind_hides():
    t, x, y = out_and_back(wind_y=9.0)
    got = al.flight_arcs(t, x, y, {0: (0.0, 9.0), 1: (0.0, 9.0)}, (0.0, 9.0), 0.0, 0.0)
    assert len(got["g"][0]) == 0 and len(got["a"][0]) == 1
    assert got["a"][0][0] == pytest.approx(36e3, abs=1500) and abs(abs(got["a"][1][0]) - np.pi) < 0.2


def test_a_straight_route_has_no_leg_end():
    t = np.arange(0, 7200.0, 5.0)
    s, ang, L = al.route_arcs(t, 10.0 * t, 0.0 * t, 0.0)
    assert len(s) == 0 and L == pytest.approx(72e3 - 50, rel=0.01)


# ------------------------------------------------------------------------------------------------------ the cache
@need_cache
def test_cache_equals_the_motion_air_cache_flight_by_flight():
    """Turn-back counts after the departure and route lengths of every flight, ground and air, equal those of paper/wind_air.py's cache (same flights, same code path)."""
    d, tbs = al.read_cache()
    m = wa.read_air().set_index("flight_id")
    assert set(d["flight_id"]) == set(m.index) and len(d) == len(m)
    m = m.loc[d["flight_id"]]
    for f in al.FRAMES:
        assert (d[f"n_tb_{f}"].to_numpy() == m[f"n_after_{f}"].to_numpy()).all()
        assert np.allclose(d[f"L_after_{f}"].to_numpy(), m[f"L_after_{f}"].to_numpy(), rtol=1e-9)
        assert len(tbs[f][1]) == d[f"n_tb_{f}"].sum() and (tbs[f][1] >= 0).all()


# ------------------------------------------------------------------------------------------------------ the frozen numbers
@pytest.fixture(scope="module")
def J():
    return json.loads(JSON.read_text())


@need_json
def test_stamp_is_a_freeze(J):
    p = J["params"]
    assert p["level"] == 0.95 and p["n_boot"] == 1000 and p["git_dirty"] is False and p["departure"] == "dep3km" and p["population"].startswith("relief80")


@need_json
def test_every_cell_and_the_ordering_of_its_numbers(J):
    assert set(J["cells"]) >= {f"{t}/{c}/all" for t in al.TERRAINS for c in al.CLASSES}
    for name, cell in J["cells"].items():
        for f in al.FRAMES:
            c = cell[f]
            r = c["rate_per_100km"]
            assert r["band"][0] <= r["value"] <= r["band"][1] and r["value"] == pytest.approx(1e5 * c["turnbacks"] / (c["km_after"] * 1e3))
            if "legs" in c:
                S = np.array(c["legs"]["S"]["value"])
                lo, hi = (np.array(b) for b in c["legs"]["S"]["band"])
                assert (np.diff(S) <= 1e-12).all() and (S >= 0).all() and S[0] <= 1
                assert (lo <= S + 1e-9).all() and (S <= hi + 1e-9).all()
                e = c["legs"]["S_end"]
                assert e["band"][0] <= e["value"] <= e["band"][1] and e["value"] == pytest.approx(S[c["legs"]["x_km"].index(c["legs"]["x_end_km"])])
                assert 0 <= c["legs"]["power_share_draws"] <= 1 and c["legs"]["kept"] in ("exp", "power")


@need_json
def test_ground_numbers_of_this_cohort_are_motions(J):
    """The 40-80 km open / returned cells (covered by a wind estimate) are the cells of motion's relief80_wind_air.json: same flights and the same value in both frames. Values only: motion refroze that file
    on 2026-12-10 with three-factor bands (a different bootstrap), so the bands of this file (pilot x day) are no longer the same numbers."""
    if not MOTION_JSON.exists():
        pytest.skip("motion's frozen wind_air JSON not found")
    M = json.loads(MOTION_JSON.read_text())
    for terr in al.TERRAINS:
        for cl in al.CLASSES:
            mine, theirs = J["cells"][f"{terr}/{cl}/40-80km"], M["cells"][terr][cl]["40-80km"]["covered"]
            for f in al.FRAMES:
                a, b = mine[f]["rate_per_100km"], theirs[f"{f}_rate_per_100km"]
                assert mine[f]["flights"] == theirs["flights"]
                assert a["value"] == pytest.approx(b["value"], rel=1e-6)


@need_json
@need_cache
def test_rate_and_leg_counts_recomputed_from_the_cache(J):
    """Open lowland, all lengths: the rate and the number of Kaplan-Meier events from the cache and the flight table, outside the code of the analysis."""
    t = wt.load_table(wt.flight_wind(wt.read_windows()))
    d, tbs = al.read_cache()
    rows = wa.rows_in(t, d)
    for terr, cl in (("LL", "open"), ("HM", "returned")):
        i = np.flatnonzero(wt.terrain_masks(t)[terr][rows] & (t["cls"].to_numpy()[rows] == cl))
        for f in al.FRAMES:
            c = J["cells"][f"{terr}/{cl}/all"][f]
            assert c["flights"] == len(i) and c["turnbacks"] == d[f"n_tb_{f}"].to_numpy()[i].sum()
            assert c["rate_per_100km"]["value"] == pytest.approx(1e5 * d[f"n_tb_{f}"].to_numpy()[i].sum() / d[f"L_after_{f}"].to_numpy()[i].sum())
            ok = d[f"L_after_{f}"].to_numpy()[i] > 0
            assert c["legs"]["n_events"] == d[f"n_tb_{f}"].to_numpy()[i][ok].sum()  # a leg ends at each turn-back
            assert c["legs"]["n_censored"] == ok.sum()  # the last leg of every flight with a route after the departure


@need_json
def test_draws_file_gives_the_bands_of_the_json(J):
    """air_legs_draws.npz (the per-draw inputs of the model) reproduces the quoted bands: percentiles 2.5 and 97.5 of the rate, of S at every bin, and the data cosine as draw 0."""
    z = np.load(JSON.parent / "air_legs_draws.npz")
    for name in ("LL/open/all", "HM/open/all", "LM/returned/all"):
        for f in al.FRAMES:
            c = J["cells"][name][f]
            assert np.percentile(z[f"rate_draws/{name}/{f}"], [2.5, 97.5]) == pytest.approx(c["rate_per_100km"]["band"])
            S = z[f"S_draws/{name}/{f}"]
            assert S.shape == (1000, len(c["legs"]["x_km"]))
            lo, hi = np.nanpercentile(S, [2.5, 97.5], axis=0)
            assert lo == pytest.approx(c["legs"]["S"]["band"][0]) and hi == pytest.approx(c["legs"]["S"]["band"][1])
            cos = z[f"cos_draws/{name}/{f}"]
            assert len(cos) == 1001 and cos[0] == pytest.approx(c["pairs"]["reversal"]["mean_cos"]["value"])
            assert np.nanpercentile(cos[1:], [2.5, 97.5]) == pytest.approx(c["pairs"]["reversal"]["mean_cos"]["band"])


@need_json
def test_reversal_angles_are_reversals(J):
    """Detected angles are >= 120 deg: the mean cosine is in [-1, -0.5], the histogram sums to 1, the mean |angle| in [120, 180]."""
    for name, cell in J["cells"].items():
        for f in al.FRAMES:
            r = cell[f].get("pairs", {}).get("reversal")
            if r is None:
                continue
            c = r["mean_cos"]
            assert -1 <= c["band"][0] <= c["value"] <= c["band"][1] <= -0.5
            assert sum(r["hist_share"]) == pytest.approx(1.0)
            assert 120 <= r["mean_abs_deg"]["value"] <= 180
