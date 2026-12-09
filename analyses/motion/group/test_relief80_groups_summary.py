"""Tests of the groups summary (summary_sag.py), the clock (clock_sag.py), the team proxy (team_proxy.py) and the departure bookkeeping of run_group.py: tiny
synthetic inputs, then one sanity test on out/relief80_groups_summary.json (skipped when it is not built)."""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion.group import clock_sag, summary_sag, team_proxy
from analyses.motion.group import populations as pop

LAGS = [100, 200, 500, 1000, 2000, 3000, 5000]


def q(v, w=0.1):
    v = np.array(v, float)
    return {"value": v.tolist(), "band": [(v - w).tolist(), (v + w).tolist()]}


def test_at_lag_takes_the_nearest_grid_lag_and_none_beyond_the_grid():
    r = summary_sag.at_lag(LAGS, q(range(7)), 1100)
    assert r["lag"] == 1000 and r["value"] == 3 and r["band"] == [2.9, 3.1]
    assert summary_sag.at_lag(LAGS, q(range(7)), 20000) is None


def test_gap_summary_peak_is_in_500_3000_and_zero_band_share_counts_the_lags():
    v = [0.0, 0.05, 0.3, 0.2, 0.1, 0.0, -0.5]
    g = summary_sag.gap_summary(LAGS, q(v, 0.04))
    assert g["peak"]["lag"] == 500 and g["peak"]["value"] == 0.3
    assert g["last"]["lag"] == 5000 and g["last"]["value"] == -0.5
    assert g["share_lags_band_excludes_zero"] == pytest.approx(5 / 7)  # the 1st and 6th values are inside +-0.04, the 2nd is outside (0.05 > 0.04): 5 of 7 exclude zero
    assert g["max_abs"] == 0.5 and g["max_abs_lag"] == 5000
    assert g["at"]["1000"]["value"] == 0.2 and g["at"]["300"] is None and g["at"]["9350"] is None  # the toy grid has no lag within 0.2 in ln of 300


def test_gap_summary_ignores_nan_lags():
    v = [0.1, 0.2, np.nan, np.nan]
    g = summary_sag.gap_summary([100, 200, 500, 1000], q(v))
    assert g["last"]["lag"] == 200 and g["peak"] is None and g["max"] == pytest.approx(0.2)


def test_clock_quantities_rate_share_and_mean_of_one_cell():
    # 10 glides of 100 s, 4 searches of 50 s, 5 climbs of 80 s: 1600 s in all
    W = np.array([[10, 4, 5, 1000, 200, 400]], float)
    out = clock_sag.quantities(W)
    assert out["hours"][0] == pytest.approx(1600 / 3600)
    assert out["rate_glide"][0] == pytest.approx(10 / (1600 / 3600))
    assert out["share_climb"][0] == pytest.approx(0.25) and out["share_glide"][0] == pytest.approx(0.625)
    assert out["mean_search"][0] == pytest.approx(50)
    assert sum(out[f"share_{k}"][0] for k in clock_sag.KINDS) == pytest.approx(1)


def test_cell_sums_count_and_add_the_durations_per_cell():
    t = pd.DataFrame({"kind": ["glide", "glide", "climb", "break"], "duration": [10, 20, 5, 99], "cell": [0, 1, 1, 1]})
    m = clock_sag.cell_sums(t, 2)
    assert m[:, 0].tolist() == [1, 1] and m[:, 3].tolist() == [10, 20] and m[:, 2].tolist() == [0, 1] and m[:, 5].tolist() == [0, 5]
    assert m[:, 1].tolist() == [0, 0]  # a break is not one of the three phases


def test_team_proxy_needs_two_pilots_with_one_date_take_off_and_club():
    cat = pd.DataFrame(dict(flight_id=["1", "2", "3", "4", "5", "6"], date=["2020-01-01"] * 3 + ["2020-01-02", "2020-00-00", "2020-01-01"],
                            takeoff=["A", "a ", "A", "A", "A", ""], club=["C", "C", "C", "C", "C", "C"], pilot=["p1", "p2", "p1", "p1", "p9", "p7"]))
    t = team_proxy.team_table(cat).set_index("flight_id")
    assert t["team"].to_dict() == {1: True, 2: True, 3: True, 4: False, 5: False, 6: False}
    assert t["n_pilots"].to_dict()[1] == 2 and t["n_pilots"].to_dict()[5] == 0
    one = pd.DataFrame(dict(flight_id=["1", "2"], date=["2020-01-01"] * 2, takeoff=["A", "A"], club=["C", "C"], pilot=["p1", "p1"]))
    assert not team_proxy.team_table(one)["team"].any()  # two flights of one pilot are not a team


def test_group_time_cannot_lie_before_the_departure_of_the_run():
    from analyses.motion.group import run_group
    a, b, code = np.array([100.0]), np.array([400.0]), np.array([pop.GROUP], np.int8)  # the run: group from second 100 to 400 (the state L before 100 is no row)
    # a piece of 500 s starting at the file second 0, departure at 100: no second before it is in a state, the G seconds all lie after it
    s = run_group.seconds_by_population(0.0, 500, 0.0, 100.0, a, b, code, True)
    assert s[2].tolist() == [0.0, 300.0] and s[0].sum() == 0 and s[1].sum() == 0
    s2 = run_group.seconds_by_population(0.0, 500, 0.0, 250.0, a, b, code, True)  # a departure later than the run's: 150 G seconds count as before it
    assert s2[2].tolist() == [150.0, 150.0]
    s3 = run_group.seconds_by_population(0.0, 500, 0.0, np.nan, a, b, code, True)  # no departure: everything is before
    assert s3[2].tolist() == [300.0, 0.0]


def test_the_departure_cut_drops_the_start_of_a_piece():
    from analyses.motion.paper import departure as dp
    t0, xy, glide = dp.cut_piece(1000.0, np.zeros((200, 2)), np.ones(200, bool), 1050.5)
    assert t0 == 1051.0 and len(xy) == 149 and len(glide) == 149
    assert dp.cut_piece(1000.0, np.zeros((200, 2)), np.ones(200, bool), 1190.0) is None  # fewer than 30 s left


def test_the_summary_json_is_consistent_with_its_inputs():
    f = summary_sag.SUMMARY
    if not f.exists():
        pytest.skip("out/relief80_groups_summary.json not built")
    s = json.loads(f.read_text())
    for t in summary_sag.TERRAINS:
        c = s["composition"][t]
        for p in "SAG":  # the class shares of a population add to 1
            assert sum(c[k][p]["value"][0] if isinstance(c[k][p]["value"], list) else c[k][p]["value"] for k in ("returned", "between", "open", "unknown")) == pytest.approx(1)
        d = s["departure"][t]
        assert all(0 <= v <= 1 for v in d["share_before_departure"].values())
        sub = s["subsets"].get(t)
        if sub and "alpha" in sub:
            for obj, pairs in sub["alpha"].items():
                ga, ag = pairs["G-A"]["series"], pairs["A-S"]["series"]
                assert len(ga["lags"]) <= len(ag["lags"]) + 40
            sa = sub["alpha"]["flight"]
            lo, hi = np.array(sa["G-A"]["series"]["lo"]), np.array(sa["G-A"]["series"]["hi"])
            v = np.array(sa["G-A"]["series"]["value"])
            ok = ~np.isnan(v)
            assert ((lo[ok] <= v[ok]) & (v[ok] <= hi[ok])).all()
