"""Tests of the surrogate of the way home (`surrogate.py`) on synthetic pieces with known answers."""

import numpy as np
import pytest

from analyses.motion.model import surrogate as su


def straight(n, v=10.0):
    return np.c_[v * np.arange(n, dtype=float), np.zeros(n)]


def test_heading_is_the_direction_of_the_first_kilometres():
    path = np.c_[np.arange(0, 10e3, 500.0), np.arange(0, 10e3, 500.0)]
    assert su.heading(path) == pytest.approx(np.pi / 4)


def test_donor_route_has_the_requested_length_and_leaves_in_the_requested_direction():
    donors = [straight(2000, 10.0) , straight(1500, 8.0)]
    rng = np.random.default_rng(1)
    for theta in (0.0, 1.0, -2.0):
        p = su.donor_route(rng, donors, 50e3, theta)
        arc = np.hypot(*np.diff(p, axis=0).T).sum()
        assert arc >= 50e3 and su.heading(p) == pytest.approx(theta, abs=1e-6)


def test_replace_after_keeps_the_part_before_and_the_arc_clock_after():
    n, i_far = 3000, 1000
    xy = straight(n, 10.0)  # real flight: 10 m/s along x, glide all the time
    glide = np.ones(n, bool)
    rng = np.random.default_rng(2)
    donors = [np.c_[np.zeros(3000), 10.0 * np.arange(3000)]]  # a donor going straight along y
    new = su.replace_after(xy, glide, i_far, donors, rng)
    assert new.shape == xy.shape
    assert new[:i_far] == pytest.approx(xy[:i_far])
    s_real = np.hypot(*np.diff(xy[i_far:], axis=0).T).sum()
    s_new = np.hypot(*np.diff(new[i_far:], axis=0).T).sum()
    assert s_new == pytest.approx(s_real, rel=0.01)  # same distance travelled in the same time
    # a straight real walk continued by a straight donor turned to the arrival direction stays on the x axis
    assert np.abs(new[i_far:, 1]).max() < 50.0


def test_replace_after_turns_a_reversal_into_the_donor_walk():
    out, back = straight(1000, 10.0), straight(1000, 10.0)[::-1] + [0.0, 0.0]
    xy = np.vstack([out, back + [out[-1, 0] - back[0, 0], 0.0]])  # 10 km out and the same way back
    glide = np.ones(len(xy), bool)
    donors = [straight(4000, 10.0)]
    new = su.replace_after(xy, glide, 1000, donors, np.random.default_rng(3))
    assert np.hypot(*(xy[-1] - xy[0])) < 100.0 and np.hypot(*(new[-1] - new[0])) > 15e3  # the real flight comes home, the surrogate keeps going


def test_far_piece_is_the_farthest_point_over_all_pieces():
    plist = [{"xy": straight(100)}, {"xy": straight(100) + [5000.0, 0.0]}]
    assert su.far_piece(plist) == (1, 99)
