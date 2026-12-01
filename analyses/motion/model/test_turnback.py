"""Tests of turnback.py on routes whose answer is known."""

import numpy as np

from analyses.motion.model import corr, turnback

H = corr.H_M


def line(n, direction=(1.0, 0.0), start=(0.0, 0.0)):
    return np.asarray(start) + np.arange(n + 1)[:, None] * H * np.asarray(direction)


def test_straight_line_keeps_full_memory_in_both_halves():
    t = corr.tangents(line(1000))
    num, cnt = turnback.split_sums(t, np.array([1, 10, 400, 499, 500]))
    ok = cnt > 0
    assert np.allclose(num[ok] / cnt[ok], 1.0)
    assert (cnt[:, :4] > 0).all() and cnt[0, 4] == 0  # an early pair needs k <= (n - 1) // 2
    assert (cnt.sum(0) == 1000 - np.array([1, 10, 400, 499, 500])).all()


def test_split_labels_the_later_step():
    # east for the first half, west for the second: at lag 1 only the pair across the turn is -1, and it is a late pair
    r = np.vstack([line(500), line(500)[::-1][1:]])
    num, cnt = turnback.split_sums(corr.tangents(r), np.array([1]))
    assert num[0, 0] == cnt[0, 0] and num[1, 0] == cnt[1, 0] - 2


def test_homing_profile_of_out_and_back():
    r = np.vstack([line(1000), line(1000)[::-1][1:]])  # 2000 steps, 10 km out and back
    num, cnt = turnback.home_sums(r, far=1000.0)
    h = num / cnt
    assert np.allclose(h[0, :4], -1) and np.allclose(h[0, 6:], 1)  # away from the start, then towards it
    assert cnt[0].sum() == 2000 and cnt[1].sum() < 2000  # the far variant leaves out the steps close to the start
    assert np.allclose(h[1][cnt[1] > 0][-3:], 1)


def test_edge_profile_of_a_straight_inward_route():
    mask = np.zeros((100, 400), bool)
    mask[:, 50:] = True  # the east half, the edge at x = 50 km
    field = turnback.distance_field(mask, 0.0, 100e3, 1e3)
    r = line(3000, start=(51e3, 50e3))  # 30 km eastward, from 1 km inside the edge
    assert np.allclose(field(r[[0, 100, 1000]])[:, None].ravel(), [1e3, 2e3, 11e3], atol=1)
    num, cnt = turnback.edge_sums(r, field)
    ok = cnt > 0
    assert np.allclose(num[ok] / cnt[ok], 1.0)
    assert cnt.sum() == 3000
    assert cnt[0, 2] > 0 and cnt[1, 2] == 0  # 1-2 km from the edge only in the first half
    num, cnt = turnback.edge_sums(line(1000, (-1.0, 0.0), start=(49e3, 50e3)), field)  # outside, going away from the edge
    assert cnt[:, 0].sum() == 1000 and np.allclose(num[:, 0].sum() / 1000, -1.0)
