"""Tests of matched.py: the draws on tiny synthetic stretches, the window sums on a straight track, then (skipped when the cache, the plan or the JSON are not built)
the plan against the stretches of the cache, the window sums against the cache of whole stretches, and the numbers of out/relief80_groups_matched.json."""

import json

import numpy as np
import pytest

from analyses.motion.group import matched  # first: sets MOTION_POPULATION=relief80 before the selection module is read
from analyses.motion.decomposition import sums
from analyses.motion.group import summary_sag

SUMMARY = summary_sag.SUMMARY


def synthetic():
    """Stretches of one terrain x class: flight 1 (span 0-10000) with A at 0-2000 and G at 8000-9000 (and a long A at 3000-7000), flight 2 an S flight 0-6000 (one
    stretch), flight 3 an S flight 0-12000 in two stretches (0-5000, 6000-12000), flight 4 an A flight with one short stretch."""
    rows = [  # flight, population, t0, T
        (1, 1, 0, 2000), (1, 1, 3000, 4000), (1, 2, 8000, 1000), (1, 2, 9200, 800),
        (2, 0, 0, 6000), (3, 0, 0, 5000), (3, 0, 6000, 6000), (4, 1, 0, 500)]
    f, p, t0, T = (np.array(c, float) for c in zip(*rows))
    m = {"flight_id": f.astype(np.int64), "population": p.astype(int), "t0": t0, "T": T, "terrain": np.full(len(f), "high"), "cls": np.full(len(f), "returned")}
    m["a"], m["b"] = matched.spans(m["flight_id"], m["t0"], m["T"])
    return m


def test_spans_are_first_start_and_last_end_of_the_flight():
    m = synthetic()
    assert (m["a"][:4] == 0).all() and (m["b"][:4] == 10000).all()
    assert m["b"][5] == 12000 and m["b"][7] == 500


def test_clip_window_stays_inside_the_stretch_on_whole_seconds():
    assert matched.clip_window(500.4, 0, 2000, 300) == 500
    assert matched.clip_window(-50, 100, 2000, 300) == 100  # before the stretch: its start
    assert matched.clip_window(5000, 100, 2000, 300) == 1800  # after: the last start that fits
    assert matched.clip_window(1800.0, 0, 2000, 300) == 1700


def test_group_rows_lists_the_rows_of_each_key():
    keys, rows = matched.group_rows(np.array([5, 3, 5, 3, 7]), np.arange(5))
    assert keys.tolist() == [3, 5, 7] and [r.tolist() for r in rows] == [[1, 3], [0, 2], [4]]


def test_pick_takes_a_long_enough_stretch_at_the_same_position_and_none_when_too_short():
    m = synthetic()
    f = (m["t0"] - m["a"]) / (m["b"] - m["a"])
    rng = np.random.default_rng(0)
    targets = np.array([0, 1])  # A stretches of flight 1: T 2000 at position 0, T 4000 at position 0.3
    src, w0, dev = matched.pick(rng, np.array([4, 5, 6]), targets, m, f)
    assert (m["T"][src] >= m["T"][targets]).all()
    assert (w0 >= m["t0"][src]).all() and (w0 + m["T"][targets] <= m["t0"][src] + m["T"][src]).all()
    assert (dev <= 0.2).all()
    m2 = dict(m, T=m["T"].copy())
    m2["T"][1] = 9000
    src, _, dev = matched.pick(rng, np.array([4, 5, 6]), np.array([1]), m2, f)
    assert src[0] == -1 and np.isinf(dev[0])


def test_same_flight_takes_the_nearest_long_enough_a_stretch_and_clips_the_window():
    m = synthetic()
    a_by = {1: np.array([0, 1]), 4: np.array([7])}
    src, w0, dev = matched.same_flight(np.array([2, 3, 6]), a_by, m)  # G stretches 8000 (T 1000) and 9200 (T 800) of flight 1; row 6 is no G stretch of a flight with A... flight 3 has none
    assert src[:2].tolist() == [1, 1]  # the A stretch 3000-7000 is longer than 1000 and 800 and nearer than 0-2000 (also long enough)
    assert w0[0] == 6000 and w0[1] == 6200  # clipped to the end of the A stretch: the last start that fits
    assert dev[0] == pytest.approx(2000 / 10000)
    assert src[2] == -1  # flight 3 has no A stretch


def test_make_plan_matches_each_a_to_an_s_window_and_each_g_to_an_a_window():
    m = synthetic()
    plan, unmatched = matched.make_plan(m)
    P = m["population"]
    k0, k1 = plan["kind"] == 0, plan["kind"] == 1
    assert (P[plan["target"][k0]] == 1).all() and (P[plan["source"][k0]] == 0).all()
    assert (P[plan["target"][k1]] == 2).all() and (P[plan["source"][k1]] == 1).all()
    assert (plan["T"] == m["T"][plan["target"]]).all()
    inside = (plan["start"] >= m["t0"][plan["source"]]) & (plan["start"] + plan["T"] <= m["t0"][plan["source"]] + m["T"][plan["source"]])
    assert inside.all()
    assert plan["same_flight"][k1].all() and not plan["same_flight"][k0].any()
    assert (m["flight_id"][plan["source"][k1]] == m["flight_id"][plan["target"][k1]]).all()
    assert plan["win_id"].tolist() == list(range(len(plan["kind"])))
    assert sum(unmatched.values()) == 0  # every S stretch is at least 5000 s, every A stretch at most 4000 s


def test_window_sums_of_a_straight_glide_are_n_times_the_squared_step():
    xy = np.column_stack([10.0 * np.arange(301), np.zeros(301)])  # 10 m/s for 300 s
    n, s2, s2f, s2r, ng = matched.window_sums(xy, np.ones(301, bool))
    for j, tau in enumerate(sums.LAGS):
        if tau <= 300:
            assert n[j] == 301 - tau
            assert s2[j] == pytest.approx((301 - tau) * (10.0 * tau) ** 2) and s2f[j] == pytest.approx(s2[j]) and s2r[j] == pytest.approx(s2[j])
        else:
            assert n[j] == 0 and s2[j] == 0
    assert ng == 1
    assert matched.window_sums(xy, np.zeros(301, bool)) is None  # no glide: no window


def test_match_quality_counts_the_windows_and_the_position_of_the_targets():
    m = synthetic()
    plan, _ = matched.make_plan(m)
    q = matched.match_quality(m, plan)
    assert q["A*"]["share_same_flight"] == 1.0 and q["S*"]["share_same_flight"] == 0.0
    assert q["S*"]["windows"] + q["A*"]["windows"] == len(plan["kind"])


# --- against the cache -----------------------------------------------------------------------------------------------------------------

needs_plan = pytest.mark.skipif(not matched.PLAN.exists(), reason="matched windows not built")
needs_json = pytest.mark.skipif(not (matched.OUT.exists() and SUMMARY.exists()), reason="out/relief80_groups_matched.json not built")


@pytest.fixture(scope="module")
def cache():
    m = matched.read_stretches()
    return m, dict(np.load(matched.PLAN))


@needs_plan
def test_plan_sources_are_in_the_same_terrain_and_class_as_their_targets_and_long_enough(cache):
    m, plan = cache
    t, s = plan["target"], plan["source"]
    assert (m["terrain"][t] == m["terrain"][s]).all() and (m["cls"][t] == m["cls"][s]).all()
    assert (m["T"][s] >= plan["T"]).all()
    assert (plan["start"] >= m["t0"][s]).all() and (plan["start"] + plan["T"] <= m["t0"][s] + m["T"][s]).all()
    assert (np.isin(m["population"][s], (0, 1))).all() and ((plan["kind"] == 0) == (m["population"][s] == 0)).all()
    same = plan["same_flight"]
    assert (m["flight_id"][t][same] == m["flight_id"][s][same]).all() and (m["flight_id"][t][~same] != m["flight_id"][s][~same]).all()
    assert (plan["kind"][same] == 1).all()


@needs_plan
def test_plan_covers_every_a_and_g_stretch_but_the_unmatched(cache):
    m, plan = cache
    unmatched = json.loads((matched.MATCHED / "unmatched.json").read_text())
    for kind, pop_ in ((0, 1), (1, 2)):
        n = int((m["population"] == pop_).sum())
        assert (plan["kind"] == kind).sum() + sum(v for k, v in unmatched.items() if k.startswith(matched.KINDS[kind])) == n


@needs_plan
def test_s_star_windows_sit_at_the_position_of_their_a_stretches(cache):
    m, plan = cache
    f = (m["t0"] - m["a"]) / (m["b"] - m["a"])
    s = plan["kind"] == 0
    src = plan["source"][s]
    pos = (plan["start"][s] - m["a"][src]) / (m["b"][src] - m["a"][src])
    assert abs(pos.mean() - f[plan["target"][s]].mean()) < 0.01
    assert np.median(np.abs(pos - f[plan["target"][s]])) < 0.01


@needs_plan
def test_window_sums_recomputed_from_the_tracks_equal_the_cache_of_whole_stretches(cache):
    """Cut a window equal to a whole cached stretch from the track and get the sums of the cache (the clock and the glide flags of the windows are those of the run)."""
    from analyses.motion.decomposition import selection
    from analyses.motion.decomposition.run_objects import read_runs
    if not selection.TRACKS.exists():
        pytest.skip("tracks not mounted")
    m, plan = cache
    files = matched.load.files()
    z = [np.load(f) for f in files]
    sum2 = np.concatenate([x["sum2"] for x in z])
    table, _ = selection.selected()
    table = table.set_index("flight_id", drop=False)
    ids = plan["read_flights"][:15]
    rows = table.loc[ids].reset_index(drop=True)
    runs = read_runs(rows)
    checked = 0
    for row in rows.itertuples():
        found, t_dmax = matched.read_flight(row, runs[row.flight_id])
        assert t_dmax >= 0
        for r in np.flatnonzero(m["flight_id"] == row.flight_id):
            w = matched.cut_window(found, m["t0"][r], int(m["T"][r]))
            res = matched.window_sums(*w)
            k = sum2[r] > 0
            np.testing.assert_allclose(res[1][k], sum2[r][k], rtol=1e-9)
            checked += 1
    assert checked > 10


@pytest.fixture(scope="module")
def result():
    return json.loads(matched.OUT.read_text())


@pytest.fixture(scope="module")
def summary():
    return json.loads(SUMMARY.read_text())


@needs_json
def test_json_a_minus_s_reproduces_the_numbers_of_the_summary(result, summary):
    for name, sub in result["subsets"].items():
        if name not in summary["subsets"]:
            continue
        for obj in ("flight", "route"):
            mine = sub["gap"][obj]["A-S"]
            theirs = summary["subsets"][name]["alpha"][obj]["A-S"]
            np.testing.assert_allclose(mine["series"]["value"], theirs["series"]["value"], atol=1e-9)
            np.testing.assert_allclose(mine["series"]["lo"], theirs["series"]["lo"], atol=1e-9)
            if obj == "flight":
                for lag, q in theirs["at"].items():
                    if q:
                        assert mine["at"][lag]["value"] == pytest.approx(q["value"], abs=1e-9)
        if "G-A" in summary["subsets"][name]["alpha"]["flight"]:
            mine, theirs = sub["gap"]["flight"]["G-A"]["peak"], summary["subsets"][name]["alpha"]["flight"]["G-A"]["peak"]
            assert (mine is None) == (theirs is None)
            if mine:
                assert mine["lag"] == theirs["lag"] and mine["value"] == pytest.approx(theirs["value"], abs=1e-9)


@needs_json
def test_json_gaps_are_the_differences_of_the_alphas_and_the_quotes_are_the_series(result):
    for name, sub in result["subsets"].items():
        for obj in ("flight", "route"):
            for pair, g in sub["gap"][obj].items():
                a, b = pair.split("-")
                pa, pb = sub["population"][a]["alpha"][obj]["value"], sub["population"][b]["alpha"][obj]["value"]
                K = len(g["series"]["value"])
                np.testing.assert_allclose(g["series"]["value"], np.array(pa[:K]) - np.array(pb[:K]), atol=1e-12)
                if g["peak"]:
                    lags, v = np.array(g["series"]["lags"]), np.array(g["series"]["value"])
                    win = (lags >= 500) & (lags <= 3000)
                    assert g["peak"]["value"] == pytest.approx(v[win].max())
                for lag, q in g["at"].items():
                    if q:
                        assert q["value"] == pytest.approx(g["series"]["value"][g["series"]["lags"].index(q["lag"])])
                        assert q["band"][0] <= q["value"] <= q["band"][1]
                assert g["last"] is None or g["last"]["value"] == pytest.approx(g["series"]["value"][-1], nan_ok=True)


@needs_json
def test_json_controls_have_the_stretches_and_durations_of_their_targets(result):
    for name, sub in result["subsets"].items():
        n = sub["stretches"]
        assert 0.9 * n["A"] <= n["S*"] <= n["A"] and 0.9 * n["G"] <= n["A*"] <= n["G"]
        T = {k: v["median_T_s"] for k, v in sub["population"].items()}
        assert T["S*"] == pytest.approx(T["A"], rel=0.15) and T["A*"] == pytest.approx(T["G"], rel=0.15)  # windows with no glide (4%, the short ones) are dropped, as such stretches are
        for k in ("before", "after"):
            if f"A_{k}" in n:
                assert n[f"A_{k}"] <= n["A"] and n[f"G_{k}"] <= n["G"]
        if "A_before" in n:
            assert n["A_before"] + n["A_after"] <= n["A"] and n["G_before"] + n["G_after"] <= n["G"]
            assert n["A_before"] + n["A_after"] + n["G_before"] + n["G_after"] + sub["stretches_without_dmax"] == n["A"] + n["G"]


@needs_json
def test_json_matching_quality_equals_the_plan(result, cache):
    m, plan = cache
    q = matched.match_quality(m, plan)
    for k in matched.KINDS:
        for key, v in q[k].items():
            assert result["matching"]["quality"][k][key] == pytest.approx(v)


@needs_json
@needs_plan
def test_one_subset_recomputed_from_the_cache_equals_the_json(result, cache):
    """The smallest subset end to end: the chain and the bootstrap on the real cache, deterministic."""
    m, plan = cache
    files = matched.load.files()
    meta = {k: m[k] for k in ("flight_id", "pilot", "block", "T", "population", "piece")}
    win, t_dmax = matched.read_windows(plan)
    main = matched.read_main(files)
    name = "lowland_returned"
    sub = matched.run_subset(name, matched.subset_masks(m)[name], m, main, win, plan, t_dmax, meta)
    for pair in ("A-S", "A-S*", "G-A", "G-A*"):
        a, b = result["subsets"][name]["gap"]["flight"][pair], sub["gap"]["flight"][pair]
        np.testing.assert_allclose(a["series"]["value"], b["series"]["value"], atol=1e-12)
        np.testing.assert_allclose(a["series"]["lo"], b["series"]["lo"], atol=1e-12)
