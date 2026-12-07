"""Tests of the alignment of routes with the wind (synthetic tracks and tallies)."""

import numpy as np

from analyses.motion.lowland import wind_alignment as wa


def test_alignment_downwind_crosswind_upwind():
    wx, wy = 3.0, 4.0  # the wind blows to the north-east-ish
    assert np.isclose(wa.alignment(6000, 8000, wx, wy), 1.0)
    assert np.isclose(wa.alignment(-8000, 6000, wx, wy), 0.0)
    assert np.isclose(wa.alignment(8000, -6000, wx, wy), 0.0)
    assert np.isclose(wa.alignment(-3000, -4000, wx, wy), -1.0)
    assert np.isclose(wa.alignment(1.0, 0.0, 1.0, 1.0), np.cos(np.pi / 4))  # the share threshold is 45 deg
    assert np.isnan(wa.alignment(0.0, 0.0, 1.0, 1.0)) and np.isnan(wa.alignment(1.0, 1.0, 0.0, 0.0))


def test_alignment_of_a_straight_synthetic_route():
    t = np.arange(0, 3600.0)
    for heading, expect in ((0.0, 1.0), (np.pi / 2, 0.0), (np.pi, -1.0)):  # route at 0, 90, 180 degrees from the wind direction
        pos = np.outer(t, 10 * np.array([np.cos(heading), np.sin(heading)]))
        d = pos[-1] - pos[0]
        assert np.isclose(wa.alignment(d[0], d[1], 4.0, 0.0), expect, atol=1e-9)


def test_bins():
    s = [0.0, 0.99, 1.0, 2.5, 3.0, 5.9, 6.0, 20.0, np.nan, -1.0]
    assert wa.bin_index(s).tolist() == [0, 0, 1, 2, 3, 4, 5, 5, -1, -1]
    assert len(wa.BIN_LABELS) == len(wa.EDGES) - 1


def test_window_displacements_and_farthest():
    # two pieces, 1 s grid: first goes east 1 m/s for 5000 s (windows 0 and 1), then a gap and a second piece going north
    g1 = np.arange(0, 5000.0)
    p1 = np.column_stack([g1, np.zeros_like(g1)])
    g2 = np.arange(6000, 6600.0)
    p2 = np.column_stack([np.full_like(g2, 4999.0), g2 - 6000])
    pcs = [(g1, p1, np.zeros(len(g1))), (g2, p2, np.zeros(len(g2)))]
    d = wa.window_displacements(pcs)
    assert set(d) == {0, 1}
    assert d[0] == (3599.0, 0.0)  # first to last fix of window 0
    assert d[1] == (4999.0 - 3600.0, 599.0)  # from fix 3600 east to the last fix of the second piece
    dx, dy = wa.farthest(pcs)
    assert np.isclose(np.hypot(dx, dy), np.hypot(4999.0, 599.0)) and dx == 4999.0
    assert all(np.isnan(wa.farthest([]))) and wa.window_displacements([]) == {}


def test_tally_curve_and_share():
    pilot = np.array([0, 0, 1, 1, 2])
    b = np.array([0, 1, 1, 1, -1])
    a = np.array([1.0, 0.0, -1.0, 0.9, 1.0])
    S = wa.tally(pilot, b, a, 3, 2)
    assert S.shape == (3, 2, 3)
    assert S[:, 0, 0].sum() == 1 and S[:, 1, 0].sum() == 3  # the item with b = -1 is dropped
    w = np.ones((5, 3))
    cur = wa.curve(S, w, ["lo", "hi"])
    assert np.isclose(cur[0]["mean"], 1.0) and np.isclose(cur[1]["mean"], (0.0 - 1.0 + 0.9) / 3)
    assert np.isclose(cur[1]["share"], 1 / 3)  # only 0.9 is above cos 45
    assert np.isclose(cur[1]["lo"], cur[1]["mean"]) and np.isclose(cur[1]["hi"], cur[1]["mean"])  # one draw weight = the data


def test_bootstrap_band_contains_mean_and_difference_of_equal_populations():
    rng = np.random.default_rng(3)
    P, n = 60, 2000
    pilot = rng.integers(0, P, n)
    b = rng.integers(0, 3, n)
    a = np.clip(0.4 + 0.5 * rng.normal(size=n), -1, 1)
    S = wa.tally(pilot, b, a, P, 3)
    wts = wa.boot_weights(np.ones(P, bool), rng, 200)
    assert np.allclose(wts.sum(axis=1), P)
    for c in wa.curve(S, wts, list("abc")):
        assert c["lo"] < c["mean"] < c["hi"] and c["hi"] - c["lo"] < 0.2
    d = wa.difference(S, S, wts, list("abc"), min_n=10)
    assert len(d) == 3 and all(abs(x["diff"]) < 1e-12 and abs(x["lo"]) < 1e-9 and abs(x["hi"]) < 1e-9 for x in d)
    # populations of different mean: the band of the difference excludes 0 and has the right sign
    S2 = wa.tally(pilot, b, a - 0.5, P, 3)
    for x in wa.difference(S, S2, wts, list("abc"), min_n=10):
        assert x["lo"] > 0 and abs(x["diff"] - 0.5) < 0.05
    assert wa.difference(S, S2, wts, list("abc"), min_n=10 ** 6) == []  # too few windows in the bin: no difference


def test_null_draw_other_flight_other_day_same_bin():
    rng = np.random.default_rng(0)
    n = 500
    fid = np.arange(n)
    date = rng.integers(0, 20, n).astype(str)
    b = rng.integers(0, 3, n)
    j = wa.null_draw(b, fid, date, b, fid, date, rng)
    ok = j >= 0
    assert ok.mean() > 0.95
    assert (b[j[ok]] == b[ok]).all() and (fid[j[ok]] != fid[ok]).all() and (date[j[ok]] != date[ok]).all()


def test_null_alignment_is_zero_for_random_directions():
    rng = np.random.default_rng(1)
    n = 20000
    th_d, th_w = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n)
    a = wa.alignment(np.cos(th_d), np.sin(th_d), np.cos(th_w), np.sin(th_w))
    assert abs(a.mean()) < 0.02 and abs((a > wa.COS45).mean() - 0.25) < 0.02  # 90 deg of 360 are within 45 deg of downwind


# ---- glide-only route directions (b: ground frame, c: air frame) ----

def _track(legs, wind_v, va=10.0):
    """One 1 s piece from legs [(state, heading_rad or None, seconds)]: state 0 glide at airspeed va along heading, state 2 climb
    circling in place (no air-frame displacement); the wind drifts everything. Returns (grid, pos, st)."""
    pos, st, p = [np.zeros(2)], [], np.zeros(2)
    for state, heading, n in legs:
        for _ in range(n):
            air = va * np.array([np.cos(heading), np.sin(heading)]) if state == 0 else np.zeros(2)
            p = p + air + np.asarray(wind_v)
            pos.append(p.copy())
            st.append(state)
    st.append(st[-1])
    return np.arange(len(pos), dtype=float), np.array(pos), np.array(st)


def test_glide_air_frame_is_crosswind_whatever_the_wind():
    for W in [(0.0, 0.0), (4.0, 0.0), (-6.0, 2.0)]:
        W = np.array(W)
        # still-air heading at 90 degrees to the wind direction (north for a wind along x; perpendicular in general)
        heading = np.arctan2(W[0], -W[1]) if np.hypot(*W) else np.pi / 2
        pcs = [_track([(0, heading, 600)], W)]
        gwin, gall = wa.glide_vectors(pcs)
        gx, gy, T = gwin[0]
        assert np.isclose(T, 600.0) and gall == gwin[0]
        a_air = wa.alignment(gx - W[0] * T, gy - W[1] * T, W[0] or 1.0, W[1])
        assert abs(a_air) < 1e-9
        if np.hypot(*W):  # the ground frame is not crosswind: the wind drifts the glide
            assert wa.alignment(gx, gy, W[0], W[1]) > 0.3


def test_circling_in_place_with_drift_is_aligned_overall_but_not_in_glides():
    W = np.array([5.0, 0.0])
    # a long climb (drift only, east), then a crosswind glide (north in the air)
    pcs = [_track([(2, None, 1500), (0, np.pi / 2, 300)], W)]
    dx, dy = wa.window_displacements(pcs)[0]
    assert wa.alignment(dx, dy, *W) > 0.9  # the whole window follows the wind (the circling drift dominates)
    gwin, gall = wa.glide_vectors(pcs)
    gx, gy, T = gwin[0]
    assert np.isclose(T, 300.0)  # the climb contributes nothing: only the glide counts
    assert wa.alignment(gx - W[0] * T, gy - W[1] * T, *W) < 1e-9  # air frame: crosswind
    assert np.isclose(gx, 5.0 * 300) and np.isclose(gy, 10.0 * 300)  # ground frame: the glide plus its own drift
    assert wa.alignment(gx, gy, *W) < 0.5  # and the glides alone are far less aligned than the window
    # a window that is only a climb has no glide vector
    assert wa.glide_vectors([_track([(2, None, 900)], W)])[0] == {}


def test_glide_vectors_split_at_window_boundaries():
    W = np.array([0.0, 0.0])
    pcs = [_track([(0, 0.0, 4000)], W)]  # one glide east across the boundary at 3600 s
    gwin, gall = wa.glide_vectors(pcs)
    assert set(gwin) == {0, 1} and np.isclose(gwin[0][2], 3599.0) and np.isclose(gwin[1][0], 10.0 * (4000 - 3600))
    assert np.isclose(gall[0], gwin[0][0] + gwin[1][0]) and np.isclose(gall[2], 3599.0 + 400.0)
