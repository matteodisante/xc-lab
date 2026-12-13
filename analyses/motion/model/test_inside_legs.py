"""Tests of inside_legs.py on synthetic flights (no disk), and one check of the cache against air_c0's frozen curves (skipped when the disk or the cache is missing)."""

import json

import pandas as pd

import numpy as np
import pytest

from analyses.motion.model import inside_legs as il

STEP, SPEED = 100.0, 10.0


def route(xs, ys):
    t = np.arange(len(xs)) * STEP / SPEED
    return t, np.asarray(xs, float), np.asarray(ys, float)


def zigzag(legs_km):
    """Route along x: legs of the given signed lengths (km), a fix every 100 m."""
    x = [0.0]
    for L in legs_km:
        n = int(round(abs(L) * 1e3 / STEP))
        x.extend(x[-1] + np.sign(L) * STEP * np.arange(1, n + 1))
    return route(x, np.zeros(len(x)))


def legs_of_route(legs_km):
    t, x, y = zigzag(legs_km)
    out = il.route_pieces(t, x, y, 0.0)
    assert out is not None
    return out


def stats_of(legs):
    dx, dy, arc = legs
    fl = np.zeros(len(dx), int)
    return il.pair_sums(fl, dx, dy, 1), il.forward_sums(fl, dx, dy, 1)


def test_straight_route_has_one_leg_and_C0_one():
    vec, (dx, dy, arc) = legs_of_route([60.0])
    assert len(dx) == 1 and abs(arc[0] - 60e3) < 1.0
    r = il.split_rows(np.asarray(vec, float)[None, :])
    ok = r["FN0"][0] > 0
    assert ok.sum() > 10
    assert np.allclose((r["SC0"][0] / np.where(ok, r["FN0"][0], 1))[ok], 1.0, atol=1e-9)
    assert np.allclose((r["P0"][0] / np.where(ok, r["F"][0], 1))[ok], 1.0)  # every pair has no turn-back between


def test_exact_reversals_D_alternates_and_net_share_zero():
    vec, legs = legs_of_route([60.0, -60.0, 60.0, -60.0, 60.0, -60.0])  # 6 legs, 5 reversals (the detector places a reversal within ~1 km of the vertex: lengths are not exact)
    assert len(legs[0]) == 6
    pairs, fwd = stats_of(legs)
    nj = len(il.JS)
    D = pairs[0, :nj] / pairs[0, nj:]
    assert np.allclose(D, [(-1) ** j for j in il.JS])
    assert list(pairs[0, nj:]) == [5, 4, 3, 2]  # pairs at j = 1..4 among 6 legs (the last leg included)
    st = il.fwd_stats(fwd)
    assert abs(st["net_share"][0]) < 0.05  # legs 2..5: two forward, two backward
    assert abs(st["ratio"][0] - 1.0) < 0.05


def test_forward_legs_twice_as_long_give_ratio_two():
    vec, legs = legs_of_route([80.0, -40.0, 80.0, -40.0, 80.0, -40.0, 80.0])
    assert len(legs[0]) == 7
    pairs, fwd = stats_of(legs)
    st = il.fwd_stats(fwd)
    assert abs(st["ratio"][0] - 2.0) < 0.1
    assert abs(st["mean_fwd_m"][0] - 80e3) < 3e3 and abs(st["mean_bwd_m"][0] - 40e3) < 3e3
    assert abs(st["net_share"][0] - (160 - 120) / 280) < 0.03  # legs 2..6: -40, +80, -40, +80, -40


def test_forward_ratio_exact_on_given_chords():
    fl = np.zeros(7, int)
    dx, dy = np.array([20e3, -10e3, 20e3, -10e3, 20e3, -10e3, 20e3]), np.zeros(7)
    st = il.fwd_stats(il.forward_sums(fl, dx, dy, 1))
    assert abs(st["ratio"][0] - 2.0) < 1e-12 and abs(st["net_share"][0] - 10 / 70) < 1e-12


def test_last_leg_excluded_from_forward_but_kept_in_pairs():
    fl = np.zeros(3, int)
    dx, dy = np.array([10e3, -10e3, 50e3]), np.zeros(3)
    pairs, fwd = il.pair_sums(fl, dx, dy, 1), il.forward_sums(fl, dx, dy, 1)
    nj = len(il.JS)
    assert pairs[0, nj] == 2 and pairs[0, nj + 1] == 1  # pairs j = 1: (1,2), (2,3); j = 2: (1,3)
    assert fwd[0, 1] == 0 and fwd[0, 3] == 1  # only leg 2 counts, backward


def test_short_chords_are_left_out():
    fl = np.zeros(3, int)
    dx, dy = np.array([10e3, -1e3, 10e3]), np.zeros(3)  # the middle leg has a 1 km chord
    pairs = il.pair_sums(fl, dx, dy, 1)
    nj = len(il.JS)
    assert pairs[0, nj] == 0 and pairs[0, nj + 1] == 1  # only the pair (1, 3) at j = 2


def test_flights_are_not_mixed():
    fl = np.array([0, 0, 1, 1])
    dx, dy = np.array([10e3, -10e3, 10e3, 10e3]), np.zeros(4)
    pairs = il.pair_sums(fl, dx, dy, 2)
    nj = len(il.JS)
    assert list(pairs[:, 0]) == [-1.0, 1.0] and list(pairs[:, nj]) == [1, 1]


def test_n_valid_and_curves_from_sums():
    F = np.array([200, 150, 120, 80, 150.0])
    assert il.n_valid(F) == 3 and il.n_valid(np.full(5, 200.0)) == 5


@pytest.mark.skipif(not il.CACHE.exists() or not list(il.CACHE.glob("chunk_*.npz")) or not (il.HERE / "out" / "freeze" / "air_c0.json").exists(), reason="cache or air_c0.json missing")
def test_cache_reproduces_air_c0_point_curves():
    """With unit weights the per-flight vectors give air_c0's frozen point curves (same flights, same sums)."""
    from analyses.motion.paper import wind_air as wa
    from analyses.motion.paper import wind_terrain as wt
    ref = json.loads((il.HERE / "out" / "freeze" / "air_c0.json").read_text())["cells"]
    t = wt.load_table(wt.flight_wind(wt.read_windows()))
    d = il.read_cache()
    rows = wa.rows_in(t, {"flight_id": pd.Series(d["flight_id"])})
    tm = wt.terrain_masks(t)
    cls = t["cls"].to_numpy()[rows]
    for terr, long in (("LL", "lowland"), ("HM", "high mountains")):
        for f in il.FRAMES:
            key = f"{long}|open|{f}"
            idx = np.flatnonzero(tm[terr][rows] & (cls == "open") & d[f"ok_{f}"])
            S = np.asarray(d[f"vec_{f}"][idx], np.float64).sum(0)[None, :]
            cv, F0 = il.curves_from_sums(S)
            nl = len(ref[key]["u_m"])
            assert il.n_valid(F0) == nl
            assert np.allclose(cv["C_0"][0, :nl], ref[key]["C_0"], atol=1e-4)
            assert np.allclose(cv["C_all"][0, :nl], ref[key]["C_all"], atol=1e-4)
            assert np.allclose(cv["p_0"][0, :nl], ref[key]["p_0"], atol=1e-4)
