"""Tests of wind_air.py: the air frame on synthetic routes, the ground frame against the caches (skipped without the disk), and the numbers of out/relief80_wind_air.json."""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion.paper import wind_air as wa
from analyses.motion.paper import wind_terrain as wt


# ------------------------------------------------------------------------------------------------------ synthetic routes
def two_leg_flight(wind_y=9.0, va=10.0, hours=1.0, dt=5.0):
    """East at va m/s through the air for `hours`, then west for `hours`, in a constant north wind: fixes every dt s, ground positions."""
    n = int(hours * 3600 / dt)
    v = np.r_[np.tile([va, wind_y], (n, 1)), np.tile([-va, wind_y], (n, 1))]
    t = np.arange(2 * n + 1) * dt
    pos = np.vstack([[0.0, 0.0], np.cumsum(v * dt, axis=0)])
    return t, pos[:, 0], pos[:, 1]


def test_air_positions_remove_a_constant_wind():
    t = np.arange(0, 3600.0, 5.0)
    x, y = 10.0 * t + 3.0 * t, 4.0 * t  # air velocity (10, 0), wind (3, 4)
    xa, ya = wa.air_positions(t, x, y, {0: (3.0, 4.0)}, (0.0, 0.0), shift=0.0)
    assert np.allclose(xa, 10.0 * t) and np.allclose(ya, 0.0)


def test_air_positions_use_the_clock_of_the_file():
    """shift moves the window boundary: with shift = 1800 s the wind of window 1 starts 1800 s into the flight; a window without estimate takes the fallback."""
    t = np.arange(0, 3601.0, 1.0)
    xa, _ = wa.air_positions(t, np.zeros_like(t), np.zeros_like(t), {0: (1.0, 0.0), 1: (3.0, 0.0)}, (100.0, 0.0), shift=1800.0)
    assert xa[1800] == pytest.approx(-1800.0)  # first half: window 0, 1 m/s
    assert xa[3600] == pytest.approx(-1800.0 - 1800.0 * 3.0)  # second half: window 1, 3 m/s
    xf, _ = wa.air_positions(t[:10], np.zeros(10), np.zeros(10), {}, (2.0, 0.0), shift=0.0)
    assert xf[-1] == pytest.approx(-18.0)  # fallback vector


def test_air_frame_detects_the_turn_back_the_wind_hides():
    """Out and back in a strong north wind: the ground route turns by 2 atan(va / wind) = 84 deg, below the 120 deg threshold; the air route turns by 180 deg."""
    t, x, y = two_leg_flight()
    ground = wa.route_numbers(t, x, y, 0.0)
    xa, ya = wa.air_positions(t, x, y, {0: (0.0, 9.0), 1: (0.0, 9.0)}, (0.0, 9.0), shift=0.0)
    air = wa.route_numbers(t, xa, ya, 0.0)
    assert ground["n_after"] == 0 and air["n_after"] == 1
    assert air["n_tot"] == 1 and air["L_after"] == pytest.approx(2 * 36e3, rel=0.02)  # 10 m/s for 3600 s, twice
    assert ground["L_after"] > air["L_after"]  # the wind adds ground distance


def test_departure_cut_counts_only_after_t_dep_and_cuts_the_route():
    t, x, y = two_leg_flight(wind_y=0.0)  # turn-back at t = 3600 s, at 36 km
    assert wa.route_numbers(t, x, y, 3000.0)["n_after"] == 1
    late = wa.route_numbers(t, x, y, 4000.0)
    assert late["n_after"] == 0 and late["n_tot"] == 1  # detected on the whole route, not counted: before the departure
    full = wa.route_numbers(t, x, y, 0.0)
    assert late["L_after"] == pytest.approx(72e3 - 40e3, abs=600)  # 40 km flown at t_dep = 4000 s
    # C(2 km) of the straight first leg after the cut is 1, of the whole cut route (leg + return) lower
    assert full["cn_2"] / full["cc_2"] < 1.0
    cut = wa.route_numbers(t, x, y, 1000.0)
    assert cut["cc_30"] > 0


def test_straight_route_has_c_one_and_no_turn_back():
    t = np.arange(0, 7200.0, 5.0)
    r = wa.route_numbers(t, 10.0 * t, np.zeros_like(t), 0.0)
    assert r["n_after"] == 0 and r["cn_10"] / r["cc_10"] == pytest.approx(1.0)


# ------------------------------------------------------------------------------------------------------ statistics on a synthetic cohort
def synthetic_air(seed=2, n=1200):
    rng = np.random.default_rng(seed)
    ter = rng.choice(["lowland", "low mountains", "high mountains"], n)
    cls = rng.integers(0, 4, n)
    t = pd.DataFrame({"flight_id": np.arange(n) + 1, "pilot": rng.integers(0, 40, n).astype(str), "date": rng.integers(0, 60, n).astype(str), "profile_80": ter,
                      "region": "alps", "cls": "open", "wcls": cls})
    Lg = rng.uniform(45e3, 75e3, n)
    air = pd.DataFrame({"flight_id": t["flight_id"], "L_after_g": Lg, "L_after_a": Lg * 0.9, "n_after_g": rng.poisson(1.0 + (ter == "high mountains"), n), "n_after_a": rng.poisson(1.5, n)})
    for f in ("g", "a"):
        for u in wa.U_KM:
            air[f"cc_{u}_{f}"] = 100.0
            air[f"cn_{u}_{f}"] = rng.uniform(40, 80, n)
    return t, air


def test_cells_partition_and_stats():
    t, air = synthetic_air()
    rows = wa.rows_in(t, air)
    cells = wa.build_cells(t, air, rows)
    for terr in wa.TERRAINS:
        parts = sum(len(cells[(terr, "open", "all", str(k))]) for k in range(4))
        assert parts == len(cells[(terr, "open", "all", "covered")])
    S = wa.stat_arrays(air)
    n, d, _ = S["g_rate_per_100km"]
    assert n.sum() / d.sum() == pytest.approx(1e5 * air["n_after_g"].sum() / air["L_after_g"].sum())
    n, d, _ = S["a_rate_per_100km_groundkm"]  # same turn-backs, the km of the ground route
    assert d.sum() == pytest.approx(air["L_after_g"].sum())
    n, d, _ = S["route_length_air_over_ground"]
    assert n.sum() / d.sum() == pytest.approx(0.9)
    n, d, _ = S["a_C_10km"]
    assert d.sum() == 100.0 * len(air)  # every flight is long enough for the lag 10 km (>= 12.5 km)


def test_analysis_json_standardisation_and_bands():
    t, air = synthetic_air()
    out = wa.analysis_json(t, air, n_boot=40)
    c = out["cells"]["HM"]["open"]["all"]["covered"]
    assert c["flights"] == int(((t["profile_80"] == "high mountains")).sum())
    lo, hi = c["a_rate_per_100km"]["band"]
    assert lo <= c["a_rate_per_100km"]["value"] <= hi
    r = out["ratios_vs_lowland"]["HM"]["open"]["all"]
    # ratio of the two frames' rates is the HM/LL ratio of each; the standardised value at HM wind lies between the extreme per-class ratios (a weighted mean of class rates)
    s = "a_rate_per_100km"
    assert r["at_HM_wind"][s]["value"] == pytest.approx(r["at_HM_wind"][f"{s}_terrain"] / r["at_HM_wind"][f"{s}_lowland"])
    assert r["at_HM_wind"]["classes"] == ["0-2", "2-3", "3-4", ">4"]
    # C difference: a weighted mean of the class values, so inside their range
    vals = [out["cells"]["HM"]["open"]["all"][k]["a_C_10km"]["value"] for k in wt.CLASS_NAMES]
    assert min(vals) <= r["at_HM_wind"]["a_C_10km_terrain"] <= max(vals)


# ------------------------------------------------------------------------------------------------------ the real caches
@pytest.fixture(scope="module")
def real():
    if not wa.AIR_ROUTE.exists() or not list(wa.AIR_ROUTE.glob("chunk_*.parquet")) or not wt.EXTRA.exists():
        pytest.skip("air-frame route cache not available")
    return wa.read_air()


def test_ground_frame_reproduces_the_headline_caches(real):
    """The ground route run through the same code gives, flight by flight, the turn-backs after departure and the cut-route length and C sums of the dep3km caches."""
    t = wt.load_table(wt.flight_wind(wt.read_windows())).set_index("flight_id")
    f = pd.read_parquet(wt.EXTRA / "features_dep3km.parquet").set_index("flight_id")
    x = real.set_index("flight_id").iloc[:3000]
    assert (x["n_after_g"] == t["n_after"].reindex(x.index)).all()
    assert (x["n_tot_g"] == (t["n_after"] + t["n_before"]).reindex(x.index)).all()
    assert np.abs(x["L_after_g"] - f["L_c"].reindex(x.index)).max() < 0.1  # m (float32 of the cache)
    for u in (10, 30):
        assert np.abs(x[f"cc_{u}_g"] - f[f"cc_{u}"].reindex(x.index)).max() == 0
        assert np.abs(x[f"cn_{u}_g"] - f[f"cn_{u}"].reindex(x.index)).max() < 1e-3


def test_cohort_is_open_or_returned_with_wind_and_departure(real):
    t = wt.load_table(wt.flight_wind(wt.read_windows())).set_index("flight_id")
    m = (t["wcls"] >= 0) & t["cls"].isin(["open", "returned"]) & t["t_dep"].notna()
    done = len(list(wa.AIR_ROUTE.glob("chunk_*.parquet")))
    assert set(real["flight_id"]) <= set(t.index[m])
    if done >= 341:
        assert len(real) == int(m.sum())


@pytest.fixture(scope="module")
def J():
    if not wa.OUT.exists():
        pytest.skip("out/relief80_wind_air.json not built")
    return json.loads(wa.OUT.read_text())


def test_json_numbers_match_a_direct_recount(J, real):
    t = wt.load_table(wt.flight_wind(wt.read_windows()))
    rows = wa.rows_in(t, real)
    cells = wa.build_cells(t, real, rows)
    for key in (("LL", "open", "40-80km", "covered"), ("HM", "returned", "all", "2"), ("LM", "open", "40-80km", "1")):
        i = cells[key]
        c = J["cells"][key[0]][key[1]][key[2]][wt.CLASS_NAMES[int(key[3])] if key[3] != "covered" else "covered"]
        assert c["flights"] == len(i)
        n, L = real["n_after_a"].to_numpy()[i].sum(), real["L_after_a"].to_numpy()[i].sum()
        assert c["a_rate_per_100km"]["value"] == pytest.approx(1e5 * n / L)
        assert c["a_rate_per_100km_groundkm"]["value"] == pytest.approx(1e5 * n / real["L_after_g"].to_numpy()[i].sum())
        assert c["g_rate_per_100km"]["value"] == pytest.approx(1e5 * real["n_after_g"].to_numpy()[i].sum() / real["L_after_g"].to_numpy()[i].sum())
        lo, hi = c["a_rate_per_100km"]["band"]
        assert lo <= c["a_rate_per_100km"]["value"] <= hi


def test_json_coverage_is_the_share_of_the_cohort_of_the_cells(J, real):
    """Coverage on the cohort of the text: open flights with a departure (any length after it, and 40-80 km after it); its flights with a wind are the `covered` cell of the wind cells."""
    t = wt.load_table(wt.flight_wind(wt.read_windows()))
    cov = wa.coverage_json(t, real)
    assert cov == J["coverage"]
    for terr in wa.TERRAINS:
        c = J["coverage"][terr]
        assert c["open_40-80km"]["with_wind"] == J["cells"][terr]["open"]["40-80km"]["covered"]["flights"]
        assert c["open_40-80km"]["with_wind"] <= c["open_40-80km"]["flights"] <= c["open"]["flights"]
        assert c["open"]["share"] == pytest.approx(c["open"]["with_wind"] / c["open"]["flights"])


def test_json_cells_respect_min_flights_in_ratios(J):
    for terr, d in J["ratios_vs_lowland"].items():
        for course, d2 in d.items():
            for cohort, res in d2.items():
                for cls, st in res["per_class"].items():
                    a, b = J["cells"][terr][course][cohort][cls]["flights"], J["cells"]["LL"][course][cohort][cls]["flights"]
                    assert min(a, b) >= wt.MIN_FLIGHTS


def test_json_returned_ground_rates(J, real):
    t = wt.load_table(wt.flight_wind(wt.read_windows()))
    rows = wa.rows_in(t, real)
    cells = wa.build_cells(t, real, rows)
    for terr, cohort, k in (("HM", "all", "0"), ("LL", "40-80km", "1"), ("LM", "all", "covered")):
        i = cells[(terr, "returned", cohort, k)]
        r = J["returned_ground_rates"][terr][cohort][wt.CLASS_NAMES[int(k)] if k != "covered" else "covered"]
        assert r["flights"] == len(i)
        assert r["value"] == pytest.approx(1e5 * real["n_after_g"].to_numpy()[i].sum() / real["L_after_g"].to_numpy()[i].sum())
        assert r["band"][0] <= r["value"] <= r["band"][1]


# ------------------------------------------------------------------------------------------------------ controls
def test_null_wind_keeps_the_speeds_and_turns_all_vectors_together():
    wins = {0: (3.0, 4.0), 1: (-2.0, 0.0)}
    w2, fb2 = wa.control_winds("null", wins, (1.0, 1.0), 0.0, 7200.0, seed=5)
    for k in wins:
        assert np.hypot(*w2[k]) == pytest.approx(np.hypot(*wins[k]))
    assert np.hypot(*fb2) == pytest.approx(np.hypot(1.0, 1.0))
    # one angle for all: the angle between the two windows is kept
    a = np.arctan2(w2[0][1], w2[0][0]) - np.arctan2(w2[1][1], w2[1][0])
    b = np.arctan2(4.0, 3.0) - np.arctan2(0.0, -2.0)
    assert np.cos(a) == pytest.approx(np.cos(b)) and np.sin(a) == pytest.approx(np.sin(b))
    assert wa.control_winds("null", wins, (1.0, 1.0), 0.0, 7200.0, seed=5)[0] == w2  # seeded
    assert wa.control_winds("null", wins, (1.0, 1.0), 0.0, 7200.0, seed=6)[0] != w2


def test_noisy_wind_covers_every_window_with_unit_noise():
    w2, fb = wa.control_winds("noisy", {1: (5.0, 0.0)}, (2.0, 0.0), 1800.0, 20000.0, seed=3)
    assert sorted(w2) == list(range(0, 7))  # windows 0 .. floor((20000 + 1800) / 3600) = 6
    d = np.array([w2[k] for k in w2]) - np.array([(5.0, 0.0) if k == 1 else (2.0, 0.0) for k in w2])
    assert d.std() < 2.5 and np.abs(d).max() > 0  # noise present
    big = wa.control_winds("noisy", {}, (0.0, 0.0), 0.0, 3600.0 * 3000, seed=1)[0]
    v = np.array(list(big.values()))
    assert v.std() == pytest.approx(wa.NOISE_MS, rel=0.05) and abs(v.mean()) < 0.1


def test_null_frame_does_not_straighten_the_route_but_the_real_wind_does():
    t, x, y = two_leg_flight()
    real = {0: (0.0, 9.0), 1: (0.0, 9.0)}
    ctl = wa.control_row(t, x, y, real, (0.0, 9.0), 0.0, 0.0, seed=7)
    row = wa.flight_row(t, x, y, real, (0.0, 9.0), 0.0, 0.0)
    assert row["n_after_a"] == 1 and row["n_after_g"] == 0
    assert ctl["L_after_n"] > row["L_after_a"]  # a wind of 9 m/s in a wrong direction adds drift to the air route
    assert ctl["n_after_p"] == 1  # 1 m/s of noise on a 9 m/s wind does not hide the reversal


def test_stat_arrays_four_frames_share_the_c_flights():
    t, air = synthetic_air()
    for f in ("n", "p"):
        for k in ("n_after", "L_after"):
            air[f"{k}_{f}"] = air[f"{k}_a"]
        for u in wa.U_KM:
            air[f"cc_{u}_{f}"] = 100.0
            air[f"cn_{u}_{f}"] = 50.0
    air.loc[:9, "cc_10_p"] = 0.0  # ten flights without pairs in one frame leave C(10) of every frame
    S = wa.stat_arrays(air, ("g", "a", "n", "p"))
    for f in ("g", "a", "n", "p"):
        assert S[f"{f}_C_10km"][1].sum() == 100.0 * (len(air) - 10)
    assert "route_length_air_over_ground" in S and "n_rate_per_100km_groundkm" in S


def test_json_high_vs_calm_wind_and_controls(J):
    # the high-vs-calm contrast is the class >4 value over the class 0-2 value of the cells
    c = J["cells"]["HM"]["open"]["40-80km"]
    h = J["high_vs_calm_wind"]["HM"]["open"]["40-80km"]["g_rate_per_100km"]
    assert h["value"] == pytest.approx(c[">4"]["g_rate_per_100km"]["value"] / c["0-2"]["g_rate_per_100km"]["value"])
    assert h["flights"] == [c[">4"]["flights"], c["0-2"]["flights"]]
    if "controls" not in J:
        pytest.skip("controls not built")
    C = J["controls"]
    assert set(C["cells"]["LL"]) == {"open"} and set(C["cells"]["LL"]["open"]) == {"40-80km"}
    cell = C["cells"]["LL"]["open"]["40-80km"]["covered"]
    for f in ("g", "a", "n", "p"):
        lo, hi = cell[f"{f}_rate_per_100km"]["band"]
        assert lo <= cell[f"{f}_rate_per_100km"]["value"] <= hi
    assert cell["g_rate_per_100km"]["value"] == pytest.approx(J["cells"]["LL"]["open"]["40-80km"]["covered"]["g_rate_per_100km"]["value"], rel=0.02)  # same flights bar a few


def test_controls_match_a_direct_recount(J, real):
    if "controls" not in J:
        pytest.skip("controls not built")
    ctrl = wa.read_controls()
    m = real.merge(ctrl, on="flight_id")
    t = wt.load_table(wt.flight_wind(wt.read_windows()))
    rows = wa.rows_in(t, m)
    cells = wa.build_cells(t, m, rows, ("open",), {"40-80km": wa.COHORT_KM["40-80km"]})
    assert len(m) == len(ctrl) and (m["L_after_g"].between(40e3, 80e3 - 1e-9)).all()
    for terr, k in (("HM", "0"), ("LL", "3"), ("LM", "covered")):
        i = cells[(terr, "open", "40-80km", k)]
        c = J["controls"]["cells"][terr]["open"]["40-80km"][wt.CLASS_NAMES[int(k)] if k != "covered" else "covered"]
        assert c["flights"] == len(i)
        for f in ("n", "p"):
            assert c[f"{f}_rate_per_100km"]["value"] == pytest.approx(1e5 * m[f"n_after_{f}"].to_numpy()[i].sum() / m[f"L_after_{f}"].to_numpy()[i].sum())


# ------------------------------------------------------------------------------------------------------ the calibrated air frame (k* of the terrain)
def test_calibrated_row_scale_one_is_the_air_frame_and_scale_zero_the_ground_frame():
    t, x, y = two_leg_flight()
    wins, fb = {0: (0.0, 9.0), 1: (0.0, 9.0)}, (0.0, 9.0)
    xa, ya = wa.air_positions(t, x, y, wins, fb, shift=0.0)
    air = wa.route_numbers(t, xa, ya, 0.0)
    one = wa.calibrated_row(t, x, y, wins, fb, 0.0, 0.0, 1.0)
    assert one == {"n_after_c": air["n_after"], "L_after_c": air["L_after"]} and one["n_after_c"] == 1
    zero = wa.calibrated_row(t, x, y, wins, fb, 0.0, 0.0, 0.0)
    ground = wa.route_numbers(t, x, y, 0.0)
    assert zero == {"n_after_c": ground["n_after"], "L_after_c": ground["L_after"]} and zero["n_after_c"] == 0
    # route_numbers without the C(u) sums has the same turn-backs and length as with them
    full, light = wa.route_numbers(t, xa, ya, 0.0), wa.route_numbers(t, xa, ya, 0.0, with_c=False)
    assert light["n_after"] == full["n_after"] and light["L_after"] == full["L_after"] and "cn_2" not in light


def test_calibrated_k_reads_the_point_values_and_names_the_cache(tmp_path):
    cells = {"cells": {"A_open_40-80km": {tt: {"all": {"k_star": {"value": v, "band": [v - 0.1, v + 0.1]}}} for tt, v in (("LL", 1.099), ("LM", 1.057), ("HM", 0.899))}}}
    p = tmp_path / "cal.json"
    p.write_text(json.dumps(cells))
    k = wa.calibrated_k(p)
    assert k == {"LL": 1.099, "LM": 1.057, "HM": 0.899}
    assert wa.cal_dir(k).name == "LL1.0990_LM1.0570_HM0.8990"


def test_calibrated_json_equals_nominal_when_the_scales_are_one():
    """A cache with n_after_c = n_after_a and L_after_c = L_after_a reproduces the nominal rates and ratios of the same flights, and the nominal rates the cells of analysis_json."""
    t, air = synthetic_air()
    cal = air[["flight_id"]].assign(n_after_c=air["n_after_a"], L_after_c=air["L_after_a"])
    k = {"LL": 1.1, "LM": 1.05, "HM": 0.9}
    out = wa.calibrated_json(t, air, cal, k, n_boot=30)
    assert out["k_star"] == k and sum(out["flights"].values()) == len(air)
    for tt in wa.TERRAINS:
        assert out["rate"]["calibrated"][tt]["covered"] == out["rate"]["nominal"][tt]["covered"]
        main = wa.analysis_json(t, air, n_boot=30, cohorts={"40-80km": wa.COHORT_KM["40-80km"]})["cells"][tt]["open"]["40-80km"]["covered"]["a_rate_per_100km"]
        assert out["rate"]["nominal"][tt]["covered"]["value"] == pytest.approx(main["value"]) and out["rate"]["nominal"][tt]["covered"]["band"] == pytest.approx(main["band"])
    r = out["ratios"]["calibrated"]["HM/LL"]
    assert r["covered"]["value"] == pytest.approx(out["rate"]["calibrated"]["HM"]["covered"]["value"] / out["rate"]["calibrated"]["LL"]["covered"]["value"])
    assert r["at_HM_wind"]["classes"] == ["0-2", "2-3", "3-4", ">4"] and r["at_HM_wind"]["band"][0] < r["at_HM_wind"]["value"] < r["at_HM_wind"]["band"][1]
    assert out["ratios"]["calibrated"] == out["ratios"]["nominal"]


def test_calibrated_json_moves_with_the_calibrated_counts():
    """Doubling the calibrated turn-backs of the high-mountain flights doubles the calibrated HM rate and the HM/LL ratio, and leaves the nominal ones."""
    t, air = synthetic_air()
    hm = (t["profile_80"] == "high mountains").to_numpy()
    cal = air[["flight_id"]].assign(n_after_c=air["n_after_a"] * np.where(hm, 2.0, 1.0), L_after_c=air["L_after_a"])
    out = wa.calibrated_json(t, air, cal, {"LL": 1.0, "LM": 1.0, "HM": 1.0}, n_boot=30)
    assert out["rate"]["calibrated"]["HM"]["covered"]["value"] == pytest.approx(2 * out["rate"]["nominal"]["HM"]["covered"]["value"])
    assert out["ratios"]["calibrated"]["HM/LL"]["covered"]["value"] == pytest.approx(2 * out["ratios"]["nominal"]["HM/LL"]["covered"]["value"])
    assert out["ratios"]["calibrated"]["LM/LL"]["covered"] == out["ratios"]["nominal"]["LM/LL"]["covered"]


def test_json_calibrated_key_equals_a_direct_recount(J, real):
    if "calibrated" not in J:
        pytest.skip("relief80_wind_air.json has no calibrated key")
    k = wa.calibrated_k()
    cal = wa.read_calibrated(k)
    t = wt.load_table(wt.flight_wind(wt.read_windows()))
    m = real.merge(cal, on="flight_id", how="inner")
    rows = wa.rows_in(t, m)
    cells = wa.build_cells(t, m, rows, courses=("open",), cohorts={"40-80km": wa.COHORT_KM["40-80km"]})
    C = J["calibrated"]
    assert C["k_star"] == k
    for tt in wa.TERRAINS:
        i = cells[(tt, "open", "40-80km", "covered")]
        assert C["flights"][tt] == len(i)
        assert C["rate"]["calibrated"][tt]["covered"]["value"] == pytest.approx(1e5 * m["n_after_c"].to_numpy()[i].sum() / m["L_after_c"].to_numpy()[i].sum())
        # nominal rates of the same flights are the cells of the main json
        assert C["rate"]["nominal"][tt]["covered"]["value"] == pytest.approx(J["cells"][tt]["open"]["40-80km"]["covered"]["a_rate_per_100km"]["value"])
        assert C["rate"]["nominal"][tt]["covered"]["band"] == pytest.approx(J["cells"][tt]["open"]["40-80km"]["covered"]["a_rate_per_100km"]["band"])
        lo, hi = C["rate"]["calibrated"][tt]["covered"]["band"]
        assert lo <= C["rate"]["calibrated"][tt]["covered"]["value"] <= hi
    assert C["ratios"]["nominal"]["HM/LL"]["at_HM_wind"]["value"] == pytest.approx(J["ratios_vs_lowland"]["HM"]["open"]["40-80km"]["at_HM_wind"]["a_rate_per_100km"]["value"])


# ------------------------------------------------------------------------------------------------------ speed-to-fly scenarios k* (1 + f)
def test_calibrated_k_with_f_scales_every_terrain_and_names_its_own_cache(tmp_path):
    cells = {"cells": {"A_open_40-80km": {tt: {"all": {"k_star": {"value": v, "band": [v - 0.1, v + 0.1]}}} for tt, v in (("LL", 1.0), ("LM", 1.05), ("HM", 0.9))}}}
    p = tmp_path / "cal.json"
    p.write_text(json.dumps(cells))
    assert wa.calibrated_k(p, f=0.0) == wa.calibrated_k(p)
    k = wa.calibrated_k(p, f=0.2)
    assert k == pytest.approx({"LL": 1.2, "LM": 1.26, "HM": 1.08})
    assert wa.cal_dir(k) != wa.cal_dir(wa.calibrated_k(p)) and wa.cal_dir(k).name == "LL1.2000_LM1.2600_HM1.0800"
    assert wa.f_tag(0.1) == "calibrated_f0.1" and wa.f_tag(0.3) == "calibrated_f0.3"


def test_calibrated_json_extra_scenarios_are_new_keys_and_leave_the_old_ones_unchanged():
    """A scenario whose counts are the nominal ones reproduces the nominal rates and ratios; one that doubles the HM turn-backs doubles the HM/LL ratio; calibrated / nominal are untouched by `extra`."""
    t, air = synthetic_air()
    hm = (t["profile_80"] == "high mountains").to_numpy()
    cal = air[["flight_id"]].assign(n_after_c=air["n_after_a"] * np.where(hm, 1.5, 1.0), L_after_c=air["L_after_a"])
    same = air[["flight_id"]].assign(n_after_c=air["n_after_a"], L_after_c=air["L_after_a"])
    double = air[["flight_id"]].assign(n_after_c=air["n_after_a"] * np.where(hm, 2.0, 1.0), L_after_c=air["L_after_a"])
    k = {"LL": 1.0, "LM": 1.0, "HM": 1.0}
    base = wa.calibrated_json(t, air, cal, k, n_boot=30)
    out = wa.calibrated_json(t, air, cal, k, n_boot=30, extra={0.1: (same, {"LL": 1.1, "LM": 1.1, "HM": 1.1}), 0.2: (double, {"LL": 1.2, "LM": 1.2, "HM": 1.2})})
    assert out["rate"]["calibrated"] == base["rate"]["calibrated"] and out["ratios"]["calibrated"] == base["ratios"]["calibrated"] and out["ratios"]["nominal"] == base["ratios"]["nominal"]
    assert "speed_to_fly_scales" not in base and out["speed_to_fly_scales"]["calibrated_f0.2"]["f"] == 0.2
    assert out["ratios"]["calibrated_f0.1"] == out["ratios"]["nominal"]
    r1, r2 = out["ratios"]["calibrated_f0.1"]["HM/LL"], out["ratios"]["calibrated_f0.2"]["HM/LL"]
    assert r2["covered"]["value"] == pytest.approx(2 * r1["covered"]["value"]) and r2["covered"]["band"][0] < r2["covered"]["value"] < r2["covered"]["band"][1]
    assert out["ratios"]["calibrated_f0.2"]["LM/LL"]["covered"] == out["ratios"]["nominal"]["LM/LL"]["covered"]
    assert out["rate"]["calibrated_f0.1"]["LL"]["covered"] == out["rate"]["nominal"]["LL"]["covered"]


def test_scaled_wind_changes_the_air_route_monotonically():
    """calibrated_row with a larger scale removes more wind: in a north wind of 9 m/s the 84 deg ground turn becomes the 180 deg air turn at scale 1, and stays a turn-back at 1.2."""
    t, x, y = two_leg_flight()
    wins, fb = {0: (0.0, 9.0), 1: (0.0, 9.0)}, (0.0, 9.0)
    assert [wa.calibrated_row(t, x, y, wins, fb, 0.0, 0.0, s)["n_after_c"] for s in (0.0, 0.6, 1.0)] == [0, 1, 1]
    r = wa.calibrated_row(t, x, y, wins, fb, 0.0, 0.0, 1.2)
    assert r["L_after_c"] != wa.calibrated_row(t, x, y, wins, fb, 0.0, 0.0, 1.0)["L_after_c"]


def test_json_speed_to_fly_keys_equal_a_direct_recount(J, real):
    C = J["calibrated"]
    if "calibrated_f0.1" not in C["rate"]:
        pytest.skip("relief80_wind_air.json has no speed-to-fly keys")
    t = wt.load_table(wt.flight_wind(wt.read_windows()))
    for f in wa.F_SPEED:
        kf = wa.calibrated_k(f=f)
        tag = wa.f_tag(f)
        assert C["speed_to_fly_scales"][tag]["scales"] == pytest.approx(kf)
        m = real.merge(wa.read_calibrated(kf), on="flight_id", how="inner")
        cells = wa.build_cells(t, m, wa.rows_in(t, m), courses=("open",), cohorts={"40-80km": wa.COHORT_KM["40-80km"]})
        for tt in wa.TERRAINS:
            i = cells[(tt, "open", "40-80km", "covered")]
            v = C["rate"][tag][tt]["covered"]
            assert v["value"] == pytest.approx(1e5 * m["n_after_c"].to_numpy()[i].sum() / m["L_after_c"].to_numpy()[i].sum())
            assert v["band"][0] <= v["value"] <= v["band"][1]
        r = C["ratios"][tag]["HM/LL"]["covered"]
        assert r["value"] == pytest.approx(C["rate"][tag]["HM"]["covered"]["value"] / C["rate"][tag]["LL"]["covered"]["value"])
