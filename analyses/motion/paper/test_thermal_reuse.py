"""Tests of thermal_reuse.py: synthetic routes and climbs with a known answer, and a sanity check of the JSON."""

import json
from pathlib import Path

import numpy as np
import pytest

from analyses.motion.paper import thermal_reuse as tr

JSON = Path(__file__).parent / "out" / "relief80_thermals.json"
COMEBACK = Path(__file__).parent / "out" / "relief80_comeback.json"
L = 50e3


def route():
    """Straight route east for L (the turn at arc L), then straight back west, points every 500 m."""
    n = int(L / 500)
    x = np.r_[np.arange(n + 1) * 500.0, L - np.arange(1, n + 1) * 500.0]
    y = np.zeros(len(x))
    cs = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    return cs, x, y


def own_climbs(out_x, back_x, back_y=0.0, out_y=0.0):
    """Climbs of the flight: arcs and positions on the way out (x = out_x) and on the way back (x = back_x, at height back_y)."""
    arc = np.r_[out_x, L + (L - np.asarray(back_x))]
    return arc, np.r_[out_x, back_x].astype(float), np.r_[np.full(len(out_x), out_y), np.full(len(back_x), back_y)]


def pool_of(x, y, flight, pilot, day):
    return tr.Pool(np.asarray(x, float), np.asarray(y, float), np.asarray(flight), np.asarray(pilot), np.asarray(day))


def run(own, pool, rng_seed=0):
    cs, rx, ry = route()
    return dict(zip(tr.COLS, tr.reuse_one(cs, rx, ry, L, own, pool, 0, 0, 0, np.random.default_rng(rng_seed))))


OUT_X = np.array([32e3, 38e3, 44e3, 48e3])  # inside the 20 km window of the turn (x 30..50 km)
EMPTY = pool_of([0.0], [1e6], [99], [99], [99])  # one far-away climb


def test_return_on_the_same_places_is_full_own_reuse():
    v = run(own_climbs(OUT_X, OUT_X), EMPTY)
    assert v["n_before"] == 4 and v["n_after"] == 4
    assert v["own500"] == 4 and v["own1000"] == 4
    assert v["n_in"] == 4 and v["own_in500"] == 4
    assert v["sd_pool"] == 0 and v["od_pool"] == 0 and v["sd500"] == 0 and v["od500"] == 0


def test_return_300_m_away_counts_at_500_m_700_m_only_at_1_km():
    v = run(own_climbs(OUT_X, OUT_X + 300.0), EMPTY)
    assert v["own500"] == 4
    v = run(own_climbs(OUT_X, OUT_X + 700.0), EMPTY)
    assert v["own500"] == 0 and v["own1000"] == 4


def test_corridor_climbs_of_other_pilots_split_by_day_and_exclude_own_pilot():
    # three flights in the corridor: other pilot same day (flight 1), other pilot other day (2), the own pilot (3; never in the corridor)
    x = np.r_[OUT_X, OUT_X, OUT_X]
    y = np.full(len(x), 200.0)
    flight = np.repeat([1, 2, 3], 4)
    pilot = np.repeat([5, 6, 0], 4)
    day = np.repeat([0, 1, 0], 4)
    v = run(own_climbs(OUT_X, OUT_X), pool_of(x, y, flight, pilot, day))
    assert v["sd_pool"] == 4 and v["od_pool"] == 4
    assert v["sd500"] == pytest.approx(4) and v["od500"] == pytest.approx(4)  # density matched: 4 climbs drawn out of 4
    assert v["sd_in500"] == pytest.approx(4) and v["od_in500"] == pytest.approx(4)


def test_climbs_outside_the_corridor_or_the_window_are_not_corridor_climbs():
    x = np.r_[OUT_X, OUT_X - 40e3]  # the second set lies before the window of the outward route (x < 30 km)
    y = np.r_[np.full(4, 3000.0), np.zeros(4)]  # the first set is 3 km north of the route
    v = run(own_climbs(OUT_X, OUT_X), pool_of(x, y, np.full(8, 1), np.full(8, 5), np.zeros(8, int)))
    assert v["sd_pool"] == 0


def test_subsample_has_the_density_of_the_own_route():
    # own route: 2 climbs out and back; pool: 40 climbs spread along the corridor: a draw of 2 climbs cannot cover both return climbs, the own route does
    xs = np.linspace(30e3, 50e3, 40)
    pool = pool_of(xs, np.full(40, 100.0), np.full(40, 1), np.full(40, 5), np.zeros(40, int))
    v = run(own_climbs(np.array([31e3, 45e3]), np.array([31e3, 45e3])), pool)
    assert v["sd_pool"] == 40
    assert v["own500"] == 2 and 0 <= v["sd500"] < 2


def test_rotation_null_is_between_zero_and_exact_reuse():
    v = run(own_climbs(OUT_X, OUT_X), EMPTY)
    assert 0 <= v["rot500"] <= v["own500"] and v["rot1000"] >= v["rot500"]


def test_short_route_is_skipped():
    cs, rx, ry = route()
    assert tr.reuse_one(cs, rx, ry, 10e3, own_climbs(OUT_X, OUT_X), EMPTY, 0, 0, 0, np.random.default_rng(0)) is None


def test_no_climbs_gives_counts_only():
    v = run((np.zeros(0), np.zeros(0), np.zeros(0)), EMPTY)
    assert v["n_before"] == 0 and v["n_after"] == 0 and v["own500"] == 0


def test_masks_nested():
    X = np.zeros((3, len(tr.COLS)))
    ix = {k: i for i, k in enumerate(tr.COLS)}
    X[:, ix["n_before"]], X[:, ix["n_after"]] = [3, 3, 0], [2, 2, 2]
    X[:, ix["od_pool"]], X[:, ix["sd_pool"]] = [5, 5, 5], [5, 1, 5]
    m = tr.masks(X)
    assert m["all"].tolist() == [True, True, False]
    assert m["other_day_matched"].tolist() == [True, True, False]
    assert m["matched"].tolist() == [True, False, False]


# --- the JSON -------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.skipif(not JSON.exists(), reason="relief80_thermals.json not built")
def test_json_sanity():
    d = json.loads(JSON.read_text())
    assert set(d["cells"]) == set(tr.CELLS)
    for c in tr.CELLS:
        e = d["cells"][c]
        assert e["all"]["n_turnbacks"] >= e["other_day_matched"]["n_turnbacks"] >= e["matched"]["n_turnbacks"]
        for sname in tr.SETS:
            s = e[sname]
            if s["n_turnbacks"] < 30:
                continue
            for name in tr.SHARES:
                v, (lo, hi) = s[name]
                assert 0 <= v <= 1 and lo <= hi
            assert s["own500"][0] <= s["own1000"][0] + 1e-12 and s["other_day500"][0] <= s["other_day1000"][0] + 1e-12
            assert s["null500"][0] <= s["null1000"][0] + 1e-12
            assert s["diff_own500_minus_other_day500"][0] == pytest.approx(s["own500"][0] - s["other_day500"][0], abs=1e-9)


@pytest.mark.skipif(not (JSON.exists() and COMEBACK.exists()), reason="JSONs not built")
def test_own_share_reproduces_comeback_reuse500():
    """comeback.py's reuse500 (all returning turn-backs) and this module's own500 on the set `all` agree (the sets differ only by turn-backs without climbs on a side)."""
    d, o = json.loads(JSON.read_text()), json.loads(COMEBACK.read_text())
    for c in ("high mountains/alps", "low mountains"):
        mine = d["cells"][c]["all"]["own500"][0]
        old = o["cells"][f"{c}|all|return"]["reuse500"]["data"][0]
        assert mine == pytest.approx(old, abs=0.02)


# --- corridor-keeping null: climbs moved along the outward track ----------------------------------------------------------------------------

def shifted(own, pool=EMPTY, seed=0):
    cs, rx, ry = route()
    return dict(zip(tr.SH_COLS, tr.shifted_one(cs, rx, ry, L, own, pool, 0, 0, 0, np.random.default_rng(seed))))


def test_fold_reflects_at_the_ends_and_stays_inside():
    a = np.array([29e3, 31e3, 49e3, 55e3, 12e3, 71e3])
    f = tr.fold(a, 30e3, 50e3)
    assert np.allclose(f, [31e3, 31e3, 49e3, 45e3, 48e3, 31e3])
    x = np.random.default_rng(1).uniform(-1e5, 1e5, 500)
    y = tr.fold(x, 30e3, 50e3)
    assert y.min() >= 30e3 and y.max() <= 50e3


def test_exactly_reused_climbs_give_share_one_for_the_data_and_a_small_one_for_the_shifted_null():
    n = 4
    v = run(own_climbs(OUT_X, OUT_X), EMPTY)
    assert v["own500"] / v["n_after"] == 1.0
    sh = shifted(own_climbs(OUT_X, OUT_X))
    assert sh["sh_own500"] / v["n_after"] < 0.25  # climbs 4-6 km apart: a shift of 2-10 km only rarely lands on another one
    assert sh["sh_own1000"] >= sh["sh_own500"]
    assert sh["sh_sd500"] == 0 and n == 4  # no same-day pool


def test_shifted_same_day_pool_loses_the_reuse_too():
    # same-day corridor climbs exactly at the return climbs (200 m off the track): share 1 unshifted, small once the pool is moved along the track
    x = OUT_X
    pool = pool_of(x, np.full(len(x), 200.0), np.full(len(x), 1), np.full(len(x), 5), np.zeros(len(x), int))
    v = run(own_climbs(OUT_X, OUT_X), pool)
    assert v["sd500"] / v["n_after"] == pytest.approx(1.0)
    sh = shifted(own_climbs(OUT_X, OUT_X), pool)
    assert sh["sh_sd500"] / v["n_after"] < 0.25


def test_climbs_uniform_along_the_corridor_give_the_same_share_for_data_and_shifted_null():
    # climbs scattered at random along the corridor, on both ways: where they lie carries no information, so the shift changes nothing (up to noise)
    d, s = [], []
    for seed in range(60):
        r = np.random.default_rng(seed)
        o, b = r.uniform(30e3, 50e3, 8), r.uniform(30e3, 50e3, 8)
        v = run(own_climbs(o, b), EMPTY, seed)
        d.append(v["own500"] / v["n_after"])
        s.append(shifted(own_climbs(o, b), EMPTY, seed)["sh_own500"] / v["n_after"])
    assert abs(np.mean(d) - np.mean(s)) < 0.06 and 0.2 < np.mean(d) < 0.8


def test_shifted_climbs_stay_on_the_outward_track_and_keep_the_lateral_offset():
    cs, rx, ry = route()
    lo, hi = L - tr.SPAN_M, L
    ab = np.linspace(lo, hi, 200)
    out = tr.fold(ab + np.random.default_rng(0).uniform(*tr.SHIFT_M, 200) * np.random.default_rng(1).choice([-1, 1], 200), lo, hi)
    assert out.min() >= lo and out.max() <= hi
    pos = np.column_stack([np.interp(out, cs, rx), np.interp(out, cs, ry)])
    assert np.allclose(pos[:, 1], 0.0)  # on the (straight) track; a pool climb 200 m north of it stays 200 m north (checked in the pool test above)


def test_shifted_one_short_route_none_and_deterministic():
    cs, rx, ry = route()
    assert tr.shifted_one(cs, rx, ry, 10e3, own_climbs(OUT_X, OUT_X), EMPTY, 0, 0, 0, np.random.default_rng(0)) is None
    assert shifted(own_climbs(OUT_X, OUT_X), seed=5) == shifted(own_climbs(OUT_X, OUT_X), seed=5)


# --- frozen JSON: the corridor-keeping null ------------------------------------------------------------------------------------------------------

FROZEN = Path(__file__).parent / "out" / "freeze" / "relief80dep_thermals.json"


@pytest.mark.skipif(not FROZEN.exists(), reason="frozen thermals JSON not built")
def test_frozen_corridor_null_terrain_blocks_are_sums_of_cells_and_bands_are_ordered():
    d = json.loads(FROZEN.read_text())
    if not d["params"].get("corridor_null", {}).get("shifted"):
        pytest.skip("shift rows not built")
    t, c = d["terrain"], d["cells"]
    for s in ("matched", "all"):
        assert t["HM"][s]["n_turnbacks"] == c["high mountains/alps"][s]["n_turnbacks"] + c["high mountains/pyrenees"][s]["n_turnbacks"]
        assert t["all"][s]["n_turnbacks"] == t["LL"][s]["n_turnbacks"] + t["LM"][s]["n_turnbacks"] + t["HM"][s]["n_turnbacks"]
        for blk in (t["LL"], t["LM"], t["HM"], t["all"], c["high mountains/alps"]):
            for k in ("own500", "shift_own500", "shift_same_day500", "same_day500", "diff_own500_minus_shift_own500"):
                v, (lo, hi) = blk[s][k]
                assert lo <= hi and (lo - 1e-9 <= v <= hi + 1e-9 or k.startswith("diff"))
    p = d["params"]
    assert p["factors"] == ["pilot", "day", "site"] and p["n_boot"] == 1000 and p["git_dirty"] is False and p["corridor_null"]["n_shift"] == tr.N_SHIFT


@pytest.mark.skipif(not FROZEN.exists(), reason="frozen thermals JSON not built")
def test_frozen_shifted_null_is_between_the_rotated_null_and_the_data_in_the_mountains():
    d = json.loads(FROZEN.read_text())
    if not d["params"].get("corridor_null", {}).get("shifted"):
        pytest.skip("shift rows not built")
    e = d["terrain"]["HM"]["matched"]
    assert e["null500"][0] < e["shift_own500"][0] < e["own500"][0]  # the corridor alone explains part of the reuse, not all of it
    assert e["diff_own500_minus_shift_own500"][1][0] > 0


# --- exclusion zone around the turn-back point -------------------------------------------------------------------------------------------------

def run_ex(own, pool=EMPTY, d_ex=0.0, seed=0):
    cs, rx, ry = route()
    return dict(zip(tr.COLS, tr.reuse_one(cs, rx, ry, L, own, pool, 0, 0, 0, np.random.default_rng(seed), d_ex)))


def test_zero_exclusion_is_the_default_call():
    own = own_climbs(OUT_X, OUT_X + 300.0)
    assert run_ex(own, d_ex=0.0) == run(own, EMPTY)


def test_climbs_next_to_the_turn_back_are_ignored_inside_the_zone_and_only_those():
    # the outward climb at 48 km (2 km before the turn) and its return climb at 52 km (2 km after) are adjacent by construction
    v0 = run_ex(own_climbs(OUT_X, OUT_X))
    assert v0["n_before"] == 4 and v0["n_after"] == 4 and v0["own500"] == 4
    v = run_ex(own_climbs(OUT_X, OUT_X), d_ex=3000.0)
    assert v["n_before"] == 3 and v["n_after"] == 3 and v["own500"] == 3  # 32, 38, 44 km and their returns stay; the 48 km pair goes
    v = run_ex(own_climbs(OUT_X, OUT_X), d_ex=7000.0)  # also the 44 km climb (6 km before the turn) goes
    assert v["n_before"] == 2 and v["n_after"] == 2
    v = run_ex(own_climbs(np.array([49e3, 49.5e3]), np.array([49e3, 49.5e3])), d_ex=2000.0)  # nothing left outside the zone: counts only
    assert v["n_before"] == 0 and v["n_after"] == 0 and v["own500"] == 0 and v["rot500"] == 0


def test_a_climb_on_the_edge_of_the_zone_is_kept_on_the_outward_side_and_dropped_on_the_return_side():
    # outward at arc s - d_ex exactly (kept: arc <= s - d_ex), return at arc s + d_ex exactly (dropped: arc > s + d_ex)
    v = run_ex(own_climbs(np.array([40e3, 48e3]), np.array([40e3, 48e3])), d_ex=2000.0)
    assert v["n_before"] == 2 and v["n_after"] == 1


def test_the_adjacent_pair_is_the_only_reuse_when_the_rest_is_far_apart():
    # outward 32, 38 km; return 40.3 km (not near an outward climb) and one return climb 300 m beside the outward climb at 49 km
    own = own_climbs(np.array([32e3, 38e3, 49e3]), np.array([40.3e3, 49.3e3]))
    v0 = run_ex(own)
    assert v0["own500"] == 1 and v0["n_after"] == 2  # the 49 km pair
    v = run_ex(own, d_ex=2000.0)
    assert v["n_before"] == 2 and v["n_after"] == 1 and v["own500"] == 0  # the pair is gone: no reuse left


def test_pool_climbs_in_the_zone_are_not_corridor_climbs():
    # corridor climbs of another pilot at 49 km (in the zone of 2 km) do not count once it is excluded; climbs at 40 km do
    pool = pool_of([49e3, 40e3], [100.0, 100.0], [1, 1], [5, 5], [0, 0])
    assert run_ex(own_climbs(np.array([32e3]), np.array([40e3])), pool)["sd_pool"] == 2
    assert run_ex(own_climbs(np.array([32e3]), np.array([40e3])), pool, d_ex=2000.0)["sd_pool"] == 1


def test_rotation_null_turns_about_the_turn_back_point_also_with_a_zone():
    own = own_climbs(np.array([40e3]), np.array([45e3]))  # return climb 5 km from the turn-back point (x = 45 km at arc 55 km); outward climb 10 km from it
    # with the zone the rotation centre must stay the turn-back point (50 km, 0), not the end of the shortened window (48 km): the distance to it is conserved by the rotation
    v = run_ex(own, d_ex=2000.0)
    assert v["n_before"] == 1 and v["n_after"] == 1
    # rotating a point 5 km from (50 km, 0) can only reach points on the circle of radius 5 km: an outward climb 10 km away is never within 500 m
    assert v["rot500"] == 0 and v["rot1000"] == 0


def shifted_ex(own, pool=EMPTY, seed=0, d_ex=0.0):
    cs, rx, ry = route()
    return dict(zip(tr.SH_COLS, tr.shifted_one(cs, rx, ry, L, own, pool, 0, 0, 0, np.random.default_rng(seed), d_ex)))


def test_shifted_one_zero_exclusion_is_the_default_call():
    own = own_climbs(OUT_X, OUT_X)
    assert shifted_ex(own, seed=3, d_ex=0.0) == shifted(own, seed=3)


@pytest.mark.parametrize("d_ex", [2000.0, 5000.0])
def test_shifted_climbs_never_enter_the_zone(d_ex, monkeypatch):
    cap = []
    orig = tr.hits

    def spy(tree_pts, q, radii=tr.R_M):
        cap.append(np.asarray(tree_pts).copy())
        return orig(tree_pts, q, radii)
    monkeypatch.setattr(tr, "hits", spy)
    own = own_climbs(np.array([32e3, 35e3, 40e3, 44e3]), np.array([32e3, 35e3, 40e3, 44e3]))
    pool = pool_of(np.linspace(30e3, 50e3, 30), np.full(30, 150.0), np.full(30, 1), np.full(30, 5), np.zeros(30, int))
    shifted_ex(own, pool, d_ex=d_ex)
    pts = [p for p in cap if len(p)]
    assert pts, "no shifted positions were queried"
    for p in pts:
        assert p[:, 0].min() >= 30e3 - 1.0 and p[:, 0].max() <= L - d_ex + 1.0  # on the outward track, outside the zone


def test_corridor_null_still_loses_a_reuse_that_is_not_adjacent_with_a_zone():
    own = own_climbs(np.array([32e3, 36e3, 40e3]), np.array([32e3, 36e3, 40e3]))
    v = run_ex(own, d_ex=2000.0)
    sh = shifted_ex(own, d_ex=2000.0)
    assert v["own500"] == 3 and sh["sh_own500"] < 3


def test_rows_dir_names_the_zone_and_zero_is_the_main_folder():
    assert tr.rows_dir(0.0) == tr.CACHE and tr.rows_dir(2000.0) == tr.CACHE / "ex2000m" and tr.rows_dir(5000.0).name == "ex5000m"
    assert tr.rows_dir() == tr.CACHE  # D_EX_M = 0 outside build_exclusion


def test_build_exclusion_sets_the_zone_for_every_step_and_resets_it(monkeypatch):
    seen = []
    monkeypatch.setattr(tr, "build_rows", lambda w, lim: seen.append(("rows", tr.D_EX_M, tr.rows_dir().name)))
    monkeypatch.setattr(tr, "build_shift", lambda w, lim=None: seen.append(("shift", tr.D_EX_M, tr.rows_dir().name)))
    tr.build_exclusion(2)
    assert seen == [("rows", 2000.0, "ex2000m"), ("shift", 2000.0, "ex2000m"), ("rows", 5000.0, "ex5000m"), ("shift", 5000.0, "ex5000m")]
    assert tr.D_EX_M == 0.0

    def boom(w, lim):
        raise RuntimeError("x")
    monkeypatch.setattr(tr, "build_rows", boom)
    with pytest.raises(RuntimeError):
        tr.build_exclusion(2)
    assert tr.D_EX_M == 0.0


def test_blocks_and_load_rows_on_synthetic_rows(tmp_path):
    n = 4
    X = np.zeros((n, len(tr.COLS) + len(tr.SH_COLS)))
    cols = list(tr.COLS) + list(tr.SH_COLS)
    ix = {k: i for i, k in enumerate(cols)}
    X[:, ix["n_before"]] = [2, 2, 3, 0]
    X[:, ix["n_after"]] = [2, 2, 2, 2]
    X[:, ix["own500"]] = [1, 2, 0, 0]
    X[:, ix["sh_own500"]] = [0, 1, 0, 0]
    X[:, ix["od_pool"]] = X[:, ix["sd_pool"]] = 5
    fr = np.array([0, 0, 1, 1])
    cell = np.array(["lowland", "lowland"], object)
    W = np.vstack([np.ones(2), [2.0, 1.0], [1.0, 2.0]])  # point + two draws, per flight with rows
    inv = np.array([0, 0, 1, 1])
    r = tr.blocks(X, cols, True, fr, cell, W, inv)
    e = r["cells"]["lowland"]["all"]
    assert e["n_turnbacks"] == 3 and e["n_return_climbs"] == 6 and e["n_own_outward_climbs"] == 7
    assert e["own500"][0] == pytest.approx(3 / 6) and e["shift_own500"][0] == pytest.approx(1 / 6)
    assert e["diff_own500_minus_shift_own500"][0] == pytest.approx(2 / 6)
    assert r["cells"]["high mountains/alps"]["all"]["n_turnbacks"] == 0 and set(r["terrain"]) == set(tr.TERRAIN)
    assert r["terrain"]["LL"]["all"]["n_turnbacks"] == 3
    # load_rows reads reuse + shift chunks of one folder, in the order of the file names, and checks that the rows match
    meta = dict(flight=np.array([0, 0, 1, 1]), k=np.array([0, 1, 0, 1]), s=np.array([1.0, 2.0, 3.0, 4.0]))
    np.savez(tmp_path / "reuse_chunk_00000.npz", X=X[:, :len(tr.COLS)], **meta)
    np.savez(tmp_path / "shift_chunk_00000.npz", X=X[:, len(tr.COLS):], **meta)
    X2, cols2, fr2, Z, shifted_, nf = tr.load_rows(tmp_path)
    assert shifted_ and nf == 1 and cols2 == cols and np.array_equal(X2, X) and np.array_equal(fr2, fr)
    np.savez(tmp_path / "shift_chunk_00000.npz", X=X[:, len(tr.COLS):], **{**meta, "s": meta["s"] + 1})
    with pytest.raises(AssertionError):
        tr.load_rows(tmp_path)
