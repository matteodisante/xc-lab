import numpy as np

from analyses.motion.decomposition import sums
from analyses.motion.decomposition.objects import OBJECTS, legs, piece_objects


def test_straight_glide_all_objects_equal_and_alpha_two():
    n, speed = 200, 7.0
    xy = np.column_stack([speed * np.arange(n), np.zeros(n)])
    objects, info = piece_objects(xy, np.ones(n, bool))
    assert info["n_glides"] == 1 and info["n_breaks"] == 0 and info["break_share"] == 0
    assert np.isclose(info["L"], speed * (n - 1)) and np.isclose(info["v"], speed)
    for name in ("route_clock", "route", "stasis_jump"):
        assert np.allclose(objects[name], xy)
    assert np.allclose(objects["clock"], xy[:, 0])
    count, sum2, _, _ = sums.piece_sums(objects, info["v"])
    for k, name in enumerate(OBJECTS):
        msd = sum2[k, count > 0] / count[count > 0]
        assert np.allclose(msd, (speed * sums.LAGS[count > 0]) ** 2), name  # MSD = (v tau)^2: alpha = 2


def track_with_one_break():
    """Glide east 0..10 (10 m/s), a wandering break 10..20 that ends 60 m north of where it starts, glide north 20..30."""
    k = np.arange(1, 10)
    x = np.r_[10.0 * np.arange(11), 100 + 30 * np.sin(k), np.full(11, 100.0)]
    y = np.r_[np.zeros(11), 50 * np.sin(k / 3.0) ** 2, 60 + 10.0 * np.arange(11)]
    glide = np.zeros(31, bool)
    glide[:11] = glide[20:] = True
    return np.column_stack([x, y]), glide


def test_one_break_clock_and_route_clock_are_exact():
    xy, glide = track_with_one_break()
    assert legs(glide) == [(0, 10, True), (10, 20, False), (20, 30, True)]
    objects, info = piece_objects(xy, glide)
    chord = np.hypot(*(xy[20] - xy[10]))  # 60 m over 10 s
    assert np.isclose(chord, 60.0)
    assert np.isclose(info["L"], 100 + 60 + 100) and info["T"] == 30 and info["n_glides"] == 2 and info["n_breaks"] == 1
    assert np.isclose(info["break_share"], 10 / 30)
    clock = objects["clock"]
    assert np.allclose(clock[:11], 10 * np.arange(11))
    assert np.allclose(clock[10:21], 100 + 6 * np.arange(11))  # the chord at 6 m/s
    assert np.allclose(clock[20:], 160 + 10 * np.arange(11))
    rc = objects["route_clock"]
    assert np.allclose(rc[10:21, 0], 100) and np.allclose(rc[10:21, 1], 6 * np.arange(11))
    assert np.allclose(rc[:11], xy[:11]) and np.allclose(rc[20:], xy[20:])


def test_stasis_jump_differs_from_the_chord():
    xy, glide = track_with_one_break()
    objects, _ = piece_objects(xy, glide)
    sj, rc = objects["stasis_jump"], objects["route_clock"]
    assert np.allclose(sj[10:20], xy[10]) and np.allclose(sj[20], xy[20])
    assert np.allclose(sj[:11], xy[:11]) and np.allclose(sj[20:], xy[20:])
    assert not np.allclose(sj[11:20], rc[11:20])
    assert np.allclose(sj[[10, 20]], rc[[10, 20]])


def test_route_has_the_ends_the_duration_and_the_mean_speed_of_route_clock():
    xy, glide = track_with_one_break()
    objects, info = piece_objects(xy, glide)
    route, rc = objects["route"], objects["route_clock"]
    assert len(route) == len(rc) == 31
    assert np.allclose(route[[0, -1]], rc[[0, -1]])
    # in arc length the route is the polyline of the route + clock: at arc length 130 (t = 130 / v) it is half way along the chord
    t = 130 / info["v"]
    i = int(np.floor(t))
    point = (1 - (t - i)) * route[i] + (t - i) * route[i + 1]
    assert np.allclose(point, [100, 30], atol=1e-6)
    # route sampled at constant speed: its arc length is v t up to the corners it cuts
    arc = np.cumsum(np.hypot(*np.diff(route, axis=0).T))
    assert arc[-1] <= info["L"] + 1e-9 and arc[-1] > 0.9 * info["L"]


def test_break_at_the_ends_of_the_piece():
    xy = np.column_stack([np.arange(40.0), np.zeros(40)])
    glide = np.zeros(40, bool)
    glide[10:30] = True
    assert legs(glide) == [(0, 10, False), (10, 29, True), (29, 39, False)]
    objects, info = piece_objects(xy, glide)
    assert info["n_glides"] == 1 and info["n_breaks"] == 2 and np.isclose(info["break_share"], 20 / 39)
    assert np.allclose(objects["clock"], np.arange(40.0))
    assert piece_objects(xy, np.zeros(40, bool))[1]["n_glides"] == 0


def test_a_piece_that_does_not_move_is_dropped():
    assert piece_objects(np.zeros((20, 2)), np.ones(20, bool)) is None


def test_sums_equal_a_brute_force_loop():
    rng = np.random.default_rng(1)
    n = 101
    xy = np.cumsum(rng.normal(size=(n, 2)) * 3, axis=0)
    glide = np.zeros(n, bool)
    glide[5:40] = glide[60:90] = True
    objects, info = piece_objects(xy, glide)
    count, sum2, sumq, hist = sums.piece_sums(objects, info["v"])
    for k, name in enumerate(OBJECTS):
        x = objects[name].reshape(n, -1)
        for j, tau in enumerate(sums.LAGS):
            if tau > n - 1:
                assert count[j] == 0 and sum2[k, j] == 0
                continue
            d = np.array([np.linalg.norm(x[t + tau] - x[t]) for t in range(n - tau)])
            assert count[j] == n - tau
            assert np.isclose(sum2[k, j], (d**2).sum())
            for m, q in enumerate(sums.Q):
                assert np.isclose(sumq[k, m, j], ((d / info["v"]) ** q).sum()), (name, tau, q)
        for j, tau in enumerate(sums.HIST_TAUS):
            expect = n - tau if tau <= n - 1 else 0
            assert hist[k, j].sum() == expect


def test_histogram_bins_and_ends():
    h = sums.histogram(np.array([1e-9, 10.0, 10.0, 1e9]))
    assert h[0] == 1 and h[-1] == 1 and h.sum() == 4
    assert h[int(np.floor((1 - sums.HIST_LO) / sums.HIST_W))] == 2


def test_lags_are_the_groups_grid():
    assert sums.LAGS[0] == 10 and 60 in sums.LAGS and 1000 in sums.LAGS and sums.LAGS[-1] > 20000
    assert np.all(sums.LAGS % 10 == 0) and np.all(np.diff(sums.LAGS) > 0)
