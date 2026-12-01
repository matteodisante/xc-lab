"""Tests of course.py and route_types.py on routes whose answer is known."""

from itertools import combinations

import numpy as np

from analyses.motion.model import corr, course, route_types as rt

H = corr.H_M


def zigzag():
    """A path east 10, back west to x = 0 at y = 1, east again: the turn points of the longest course are the two ends of the first two legs."""
    a = np.column_stack([np.arange(11.0), np.zeros(11)])
    b = np.column_stack([np.arange(10.0, -1, -1), np.ones(11)])
    c = np.column_stack([np.arange(11.0), np.full(11, 2.0)])
    return np.vstack([a, b[1:], c[1:]])


def test_the_dynamic_programme_finds_the_longest_course():
    p = zigzag()
    n = len(p)
    for k in (1, 2, 3):
        best = max(course.course_length(p, np.array(c)) for c in combinations(range(1, n - 1), k))
        idx = course.best_course(p, k)
        assert len(idx) == k and (np.diff(idx) > 0).all() and np.isclose(course.course_length(p, idx), best)
    assert len(course.best_course(p, 0)) == 0 and course.best_course(p[:3], 2) is None


def test_turn_angles_are_signed_and_a_reversal_is_pi():
    east = np.column_stack([np.arange(5.0), np.zeros(5)])
    left = np.vstack([east, np.column_stack([np.full(4, 4.0), np.arange(1.0, 5)])])
    right = np.vstack([east, np.column_stack([np.full(4, 4.0), -np.arange(1.0, 5)])])
    assert np.isclose(course.turn_angles(left, [4], step=1.0, window=2.0)[0], np.pi / 2)
    assert np.isclose(course.turn_angles(right, [4], step=1.0, window=2.0)[0], -np.pi / 2)
    back = np.vstack([east, np.column_stack([np.arange(3.0, -1, -1), np.zeros(4)])])
    assert np.isclose(abs(course.turn_angles(back, [4], step=1.0, window=2.0)[0]), np.pi)
    assert np.isnan(course.turn_angles(back, [1], step=1.0, window=2.0)[0])  # the window leaves the points


def test_flight_points_join_the_pieces_and_the_fractions_sum_to_one():
    line = lambda n, x0: (np.column_stack([x0 + np.arange(n + 1) * 100.0, np.zeros(n + 1)]), np.arange(n + 1) * 100.0)
    pts, piece, arc, S, total = course.flight_points([line(30, 0.0), line(10, 1e5)])
    assert total == 4000.0 and S[-1] == total and piece[0] == 0 and piece[-1] == 1 and arc[-1] == 1000.0
    assert np.allclose(np.diff(pts[:, 0])[:6], 500.0)
    f = course.leg_fractions(S, np.array([3, 5]), total)
    assert np.isclose(f.sum(), 1.0) and len(f) == 3


def test_segments_leave_out_the_pairs_across_a_turn_point():
    n = 3000
    xy = np.column_stack([np.arange(n + 1) * H, np.zeros(n + 1)])
    clock = np.arange(n + 1) * H
    whole = course.segment_sums(xy, clock, [], 1000.0)
    cut = course.segment_sums(xy, clock, [15000.0], 1000.0)
    assert len(whole) == 1 and len(cut) == 2 and np.isclose(cut[0]["L"] + cut[1]["L"], whole[0]["L"])
    assert (cut[0]["dir_num"][0] == cut[0]["dir_cnt"][0]).all() and cut[0]["dir_cnt"][0][0] == 1499 and whole[0]["dir_cnt"][0][0] == 2999


def test_a_simulated_route_turns_by_the_drawn_angle():
    law = {"w": np.array([np.log(0.5), 0.0]), "l1": np.array([np.log(1e4), 0.0]), "l2": np.array([np.log(1e5), 0.0])}  # nearly straight stretches
    t, r = rt.sim_route(20000.0, np.array([10000.0, np.nan, np.nan]), law, np.array([np.pi / 2, 0.0, 0.0]), np.random.default_rng(0))
    n = len(t)
    assert abs(t[999] @ t[1000]) < 1e-9 and len(r) == n + 1
    straight, _ = rt.sim_route(20000.0, np.array([10000.0, np.nan, np.nan]), law, None, np.random.default_rng(0))
    assert straight[999] @ straight[1000] > 0.99


def test_the_joint_law_is_recovered():
    law = {"w": np.array([np.log(0.3), 0.0]), "l1": np.array([np.log(0.2), 0.2]), "l2": np.array([np.log(3.0), 0.4])}
    from analyses.motion.model import route_memory as rm
    results = []
    for L in (2.0, 10.0, 50.0, 200.0):
        u = corr.KS[corr.KS <= int(L * 1e3 // H) - 1] * H
        results.append(dict(n_fit=len(u), u_m=u.tolist(), median_L_m=L * 1e3, _C=rm.law_curve(u / 1e3, L * 1e3, law)[None]))
    params, rss, n, names = rt.joint_fit(results, 1)
    got = rt.law_of(params, names)
    assert all(np.allclose(got[k][0], law[k], atol=0.02) for k in law) and rss[0] < 1e-6
    params, _, _, names = rt.joint_fit(results, 1, w_of_L=True)
    assert abs(params[0, 1]) < 0.02  # the exponent of w is 0
