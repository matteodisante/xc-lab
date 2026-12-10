"""Tests of wind_terrain.py on tiny synthetic inputs, and a sanity pass over out/relief80_wind.json when it exists."""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion.paper import wind_terrain as wt
from analyses.motion.unified import relief80_common as rc


# ------------------------------------------------------------------------------------------------------ wind per flight
def test_wind_class_edges():
    k = wt.wind_class([0.0, 1.99, 2.0, 2.99, 3.0, 3.99, 4.0, 20.0, np.nan])
    assert k.tolist() == [0, 0, 1, 1, 2, 2, 3, 3, -1]


def test_flight_wind_median_and_mean_vector():
    w = pd.DataFrame({"flight_id": [1, 1, 1, 2], "window": [0, 1, 2, 0], "wx": [3.0, 0.0, 6.0, 1.0], "wy": [4.0, 0.0, 0.0, 0.0]})
    fw = wt.flight_wind(w)
    assert fw.loc[1, "W"] == 5.0 * 0 + np.median([5.0, 0.0, 6.0])  # median of the window speeds
    assert fw.loc[1, "wx"] == 3.0 and fw.loc[1, "n_win"] == 3
    assert fw.loc[2, "W"] == 1.0


# ------------------------------------------------------------------------------------------------------ glides in the air frame
def straight_flight(n=2400, va=10.0, wind=(0.0, 5.0), heading=(1.0, 0.0)):
    """One piece of n s at 1 s: all glide (state 0), air velocity va * heading, plus the wind: (grid, pos, st)."""
    grid = np.arange(n, dtype=float)
    v = va * np.asarray(heading) + np.asarray(wind)
    return [(grid, grid[:, None] * v[None, :], np.zeros(n, int))]


def test_glide_steps_remove_the_wind():
    pcs = straight_flight()
    g, a, dts = wt.glide_steps(pcs, {0: (0.0, 5.0)}, (0.0, 5.0))
    assert np.allclose(g[0], [10.0, 5.0]) and np.allclose(a[0], [10.0, 0.0])
    assert dts.sum() == pytest.approx(2399.0)
    # the null: wind turned by a quarter turn leaves the glide at 11.2 m/s, not 10
    _, an, _ = wt.glide_steps(pcs, {0: (0.0, 5.0)}, (0.0, 5.0), rot=np.pi / 2)
    assert np.hypot(*an[0]) != pytest.approx(10.0)


def test_climb_steps_are_dropped():
    grid = np.arange(100, dtype=float)
    st = np.r_[np.zeros(50, int), np.full(50, 2)]
    pos = np.column_stack([grid * 10.0, np.zeros(100)])
    g, _, dts = wt.glide_steps([(grid, pos, st)], {}, (0.0, 0.0))
    assert len(g) == 50 and dts.sum() == 50.0  # only the steps that start in a glide fix


def test_air_frame_straightens_a_route_bent_by_the_wind():
    """Pilot flies straight east through the air; the wind blows north in the first hour and south in the second: the ground route has a 2 x 30 degree kink, the air route none."""
    n = 7200
    grid = np.arange(n, dtype=float)
    wv = np.where(grid[:-1] < 3600, 8.0, -8.0)
    v = np.column_stack([np.full(n - 1, 10.0), wv])
    pos = np.vstack([[0, 0], np.cumsum(v, axis=0)])
    pcs = [(grid, pos, np.zeros(n, int))]
    wins = {0: (0.0, 8.0), 1: (0.0, -8.0)}
    r = wt.air_flight(pcs, wins, (0.0, 0.0), seed=1)
    ks = {u: i for i, u in enumerate(wt.U_KM)}
    c = lambda f, u: r[f"n_{f}_{u}"] / r[f"c_{f}_{u}"]  # noqa: E731
    assert c("a", 10) == pytest.approx(1.0, abs=1e-6)
    assert c("g", 30) < c("a", 30) - 0.05  # the kink costs the ground route at 30 km
    assert c("n", 10) < 1.0 and r["speed_air"] == pytest.approx(10.0, abs=1e-6) and r["speed_ground"] > r["speed_air"]
    assert set(ks) == set(wt.U_KM)


def test_route_sums_short_route_is_zero():
    n, c = wt.route_sums(np.array([0.0, 100.0]), np.array([0.0, 0.0]), [4, 20])
    assert n.sum() == 0 and c.sum() == 0


# ------------------------------------------------------------------------------------------------------ cells, ratios, standardisation
def synthetic_table(seed=1, n=3000):
    """LL and HM open 40-80 km flights, 3 wind classes; HM turn-back rate = 2 x LL in every class, but HM flights are mostly calm, LL mostly windy."""
    rng = np.random.default_rng(seed)
    rows = []
    for terr, p_class in (("lowland", [0.1, 0.3, 0.3, 0.3]), ("high mountains", [0.7, 0.2, 0.05, 0.05])):
        k = rng.choice(4, n, p=p_class)
        for i in range(n):
            L = rng.uniform(40e3, 80e3)
            rate = (1.0 + 0.5 * k[i]) * (2.0 if terr == "high mountains" else 1.0)  # per 100 km, grows with the class too
            rows.append(dict(flight_id=len(rows), pilot=f"p{rng.integers(0, 60)}", date=f"d{rng.integers(0, 50)}", profile_80=terr, region="alps" if terr != "lowland" else "other",
                             closed=False, L_c=L, cls="open", n_after=float(rng.poisson(rate * L / 1e5 * 0.9)), n_before=0.0, L_after=0.9 * L, cn10=0.8 * 100, cc10=100.0,
                             W=[1.0, 2.5, 3.5, 5.0][k[i]], wcls=int(k[i]), rho=0.9))
    return pd.DataFrame(rows)


def test_cells_ratios_and_standardisation():
    t = synthetic_table()
    cells = wt.build_cells(t)
    assert len(cells[("LL", "open", "40-80km", "covered")]) == 3000 and len(cells[("LL", "returned", "40-80km", "covered")]) == 0
    assert len(cells[("HM", "open", "40-80km", "none")]) == 0
    tw = rc.TwoWay(t, n_boot=60)
    point, draws = wt.cell_stats(t, cells, tw, 60)
    # per-class rate is what was put in
    ll0 = point[("LL", "open", "40-80km", "0")][0]
    assert ll0 == pytest.approx(1.0, rel=0.15)
    res = wt.ratios_json(t, point, draws, cells)["HM"]["open"]["40-80km"]
    for k in ("0-2", "2-3", "3-4", ">4"):
        r = res["per_class"][k]["rate_ratio"]
        assert r["value"] == pytest.approx(2.0, rel=0.3) and r["band"][0] < r["value"] < r["band"][1] * 1.01
    # unadjusted ratio is pulled down by the calm days of HM (rate rises with wind), the standardised one is back at 2
    un = res["covered_unadjusted"]["rate_ratio"]["value"]
    assert res["at_terrain_wind"]["rate_ratio"]["value"] == pytest.approx(2.0, rel=0.15)
    sd = res["at_lowland_wind"]["rate_ratio"]
    assert un < sd["value"] and sd["value"] == pytest.approx(2.0, rel=0.15)
    assert sd["band"][0] <= sd["value"] <= sd["band"][1]
    assert res["at_lowland_wind"]["classes"] == list(wt.CLASS_NAMES)
    assert res["at_lowland_wind"]["C_difference"]["value"] == pytest.approx(0.0, abs=1e-9)


def test_cells_under_min_flights_are_not_ratioed():
    t = synthetic_table(n=40)
    cells = wt.build_cells(t)
    tw = rc.TwoWay(t, n_boot=10)
    point, draws = wt.cell_stats(t, cells, tw, 10)
    res = wt.ratios_json(t, point, draws, cells)["HM"]["open"]["40-80km"]["per_class"]
    for k, v in res.items():
        a, b = wt.CLASS_NAMES.index(k), wt.CLASS_NAMES.index(k)
        assert len(cells[("HM", "open", "40-80km", str(a))]) >= wt.MIN_FLIGHTS and len(cells[("LL", "open", "40-80km", str(b))]) >= wt.MIN_FLIGHTS


def test_masks():
    t = pd.DataFrame({"profile_80": ["lowland", "high mountains", "high mountains", "low mountains"], "region": ["other", "alps", "pyrenees", "other"],
                      "L_c": [39e3, 40e3, 79.9e3, 80e3], "cls": ["open", "open", "returned", "open"]})
    m = wt.terrain_masks(t)
    assert m["HM"].tolist() == [False, True, True, False] and m["HM-Alps"].tolist() == [False, True, False, False] and m["HM-Pyr"].tolist() == [False, False, True, False]
    assert wt.cohort_mask(t, "40-80km").tolist() == [False, True, True, False] and wt.cohort_mask(t, "all").all()
    assert wt.course_mask(t, "returned").tolist() == [False, False, True, False]


# ------------------------------------------------------------------------------------------------------ the real table and the JSON
def test_load_table_counts_after_departure():
    if not wt.CACHE_WIND.exists() or not (wt.EXTRA / "features.parquet").exists():
        pytest.skip("disk not mounted")
    t = wt.load_table(pd.DataFrame({"W": [3.0], "wx": [3.0], "wy": [0.0], "n_win": [1]}, index=[int(pd.read_parquet(wt.EXTRA / "features.parquet", columns=["flight_id"])["flight_id"].iloc[0])]))
    assert len(t) == 126798
    assert (t["L_after"] >= 0).all() and (t["L_after"] <= t["L_c"] + 1).all()
    assert t["wcls"].ge(0).sum() == 1


@pytest.fixture(scope="module")
def J():
    if not wt.OUT.exists():
        pytest.skip("run the analysis first")
    return json.loads(wt.OUT.read_text())


def test_json_coverage_and_bands(J):
    for terr, row in J["coverage"].items():
        for name, v in row.items():
            assert 0 <= v["with_wind"] <= v["flights"]
    # the old cache covered 15% of high-mountain open flights of 40-80 km: the new one is far above
    assert J["coverage"]["HM"]["open_40-80km"]["share"] > 0.5
    n = 0
    for terr, courses in J["cells"].items():
        for course, cohorts in courses.items():
            for cohort, cl in cohorts.items():
                for k, c in cl.items():
                    for s in ("rate_per_100km", "C_10km"):
                        v, (lo, hi) = c[s]["value"], c[s]["band"]
                        if c["flights"] >= wt.MIN_FLIGHTS and v is not None and lo is not None:
                            assert lo - 1e-9 <= hi and lo - 0.3 * abs(v) - 1e-6 <= v <= hi + 0.3 * abs(v) + 1e-6
                            n += 1
                    if cohort == "40-80km" and k.isdigit():
                        assert c["flights"] <= J["coverage"][terr]["all_40-80km"]["flights"]
    assert n > 40


def test_json_cells_add_up(J):
    """The four classes add up to the flights with a wind; with the flights without one they give the course of the cohort."""
    for terr, courses in J["cells"].items():
        for course, cohorts in courses.items():
            for cohort, cl in cohorts.items():
                if "covered" in cl:
                    assert sum(cl[str(k)]["flights"] for k in range(4) if str(k) in cl) == cl["covered"]["flights"]
    for terr in J["cells"]:
        cl = J["cells"][terr]["open"]["40-80km"]
        assert cl["covered"]["flights"] + cl.get("none", {"flights": 0})["flights"] == J["coverage"][terr]["open_40-80km"]["flights"]


def test_json_air_frame(J):
    a = J["air_frame"]
    assert a["u_km"] == list(wt.U_KM)
    for terr, groups in a["terrains"].items():
        for g, c in groups.items():
            for fr in a["frames"].values():
                v = np.array(c[fr]["value"])
                assert np.all(np.abs(v) <= 1.0 + 1e-9)
                lo, hi = np.array(c[fr]["band"][0]), np.array(c[fr]["band"][1])
                assert np.all(lo <= hi + 1e-12)
            assert 6 < c["median_speed_air_ms"] < 16  # the airspeed of a paraglider in glide: the wind estimate is the right size


def test_json_matches_a_direct_recount(J):
    """Recompute two cells from the flight table without the cell machinery: HM open 40-80 km, wind 0-2 m/s: flights, km and turn-backs after departure, rate."""
    if not wt.CACHE_WIND.exists():
        pytest.skip("disk not mounted")
    t = wt.load_table()
    m = (t["profile_80"] == "high mountains") & (t["cls"] == "open") & t["L_c"].between(40e3, 80e3 - 1e-6) & (t["wcls"] == 0)
    c = J["cells"]["HM"]["open"]["40-80km"]["0"]
    assert c["flights"] == int(m.sum())
    assert c["turnbacks_after"] == int(t.loc[m, "n_after"].sum())
    assert c["km_after"] == pytest.approx(t.loc[m, "L_after"].sum() / 1e3)
    assert c["rate_per_100km"]["value"] == pytest.approx(1e5 * t.loc[m, "n_after"].sum() / t.loc[m, "L_after"].sum())
    # whole-route rate counts the turn-backs before the departure too
    assert c["rate_whole_per_100km"]["value"] == pytest.approx(1e5 * (t.loc[m, "n_after"] + t.loc[m, "n_before"]).sum() / t.loc[m, "L_c"].sum())
    # the standardised ratio is a weighted mean of the per-class rates, so it lies between the extreme class ratios of its own two rates
    s = J["ratios_vs_lowland"]["HM"]["open"]["40-80km"]["at_terrain_wind"]
    assert s["rate_per_100km_terrain"] > 0 and s["rate_per_100km_lowland"] > 0
    assert s["rate_ratio"]["value"] == pytest.approx(s["rate_per_100km_terrain"] / s["rate_per_100km_lowland"])
