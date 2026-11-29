"""Strokes, smoothing and the opening of crest paths on networks whose paths are known by construction."""

import numpy as np

from analyses.motion.crests import crest_paths as cp

W = 200  # width of the grid; the corner (r, c) has id r * (W + 1) + c


def corner(r, c):
    return r * (W + 1) + c


def line(r, c, dr, dc, n):
    """n sides from the corner (r, c) in the direction (dr, dc)."""
    return [(corner(r + i * dr, c + i * dc), corner(r + (i + 1) * dr, c + (i + 1) * dc)) for i in range(n)]


def staircase(r, c, n):
    """n sides to the south-east, alternately east and south."""
    out = []
    for i in range(n):
        r2, c2 = (r, c + 1) if i % 2 == 0 else (r + 1, c)
        out.append((corner(r, c), corner(r2, c2)))
        r, c = r2, c2
    return out


def lengths(e, max_deflection):
    cv, so, _, _ = cp.strokes(np.array(e), W, 0.0, 0.0, max_deflection)
    return sorted(np.diff(so))


def test_corner_xy_is_the_corner_of_the_cell():
    xy = cp.corner_xy([corner(0, 0), corner(2, 3)], W, 1000.0, 2000.0)
    assert np.allclose(xy, [[1000 - 12.5, 2000 + 12.5], [1000 - 12.5 + 75, 2000 + 12.5 - 50]])


def test_a_t_junction_goes_straight_on():
    e = line(100, 0, 0, 1, 40) + line(100, 20, -1, 0, 40)  # a horizontal line and a branch up from its middle
    assert lengths(e, 30) == [41, 41]


def test_the_deflection_limit_decides_the_pairs():
    e = line(100, 60, 0, -1, 40) + line(100, 60, -1, 0, 40) + staircase(100, 60, 40)  # branches west, north, south-east
    assert lengths(e, 30) == [41, 41, 41]  # every pair turns by at least 45 degrees
    assert lengths(e, 50) == [41, 81]  # one pair is joined, the third branch ends at the junction


def test_a_closed_loop_is_one_stroke():
    e = line(100, 100, 0, 1, 10) + line(100, 110, 1, 0, 10) + line(110, 110, 0, -1, 10) + line(110, 100, -1, 0, 10)
    assert lengths(e, 30) == [41]


def test_smooth_resamples_every_step_and_keeps_a_straight_line():
    cv, so, xy, _ = cp.strokes(np.array(line(100, 0, 0, 1, 80)), W, 0.0, 0.0, 30)
    (p,) = cp.smooth(cv, so, xy)
    assert np.allclose(np.hypot(*np.diff(p, axis=0).T), cp.STEP_M)
    assert np.allclose(p[:, 1], p[0, 1], atol=1e-6)
    assert np.isclose(cp.length(p), 2000.0, atol=cp.STEP_M)
    assert np.isclose(cp.opening(p), 1.0)


def test_opening_of_a_closed_path_is_zero():
    t = np.linspace(0, 2 * np.pi, 201)
    p = 1000 * np.c_[np.cos(t), np.sin(t)]
    assert cp.opening(p) < 1e-9


def test_the_spline_keeps_long_waves_and_removes_short_ones():
    assert cp.spline_gain(2000.0) > 0.99
    assert cp.spline_gain(100.0) < 0.1
    assert 0.3 < cp.spline_gain(200.0) < 0.5 < cp.spline_gain(250.0) < 0.7
