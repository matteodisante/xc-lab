"""Selection, main-branch paths, splits at the turns, smoothing and opening on networks whose paths are known by construction."""

import numpy as np

from analyses.motion.crests import crest_paths as cp

W = 200  # width of the grid; the corner (r, c) has id r * (W + 1) + c


def corner(r, c):
    return r * (W + 1) + c


def line(r, c, dr, dc, n):
    """n sides from the corner (r, c) in the direction (dr, dc)."""
    return [(corner(r + i * dr, c + i * dc), corner(r + (i + 1) * dr, c + (i + 1) * dc)) for i in range(n)]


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


def paths(e):
    """The paths of the sides e as lists of Lambert-93 vertices, and the decomposition."""
    d = cp.decompose(np.array(e), W, 0.0, 0.0)
    return sorted(len(d.vertices[a:b]) for a, b in zip(d.offsets[:-1], d.offsets[1:])), d


def test_corner_xy_is_the_corner_of_the_cell():
    xy = cp.corner_xy([corner(0, 0), corner(2, 3)], W, 1000.0, 2000.0)
    assert np.allclose(xy, [[1000 - 12.5, 2000 + 12.5], [1000 - 12.5 + 75, 2000 + 12.5 - 50]])


def test_the_selection_keeps_segments_with_both_dd_and_hr():
    keep = cp.select(np.array([5000.0, 5000.0, 100.0, np.nan]), np.array([200.0, 10.0, 200.0, 200.0]))
    assert keep.tolist() == [True, False, False, False]


def test_the_main_branch_runs_on_a_long_trunk_and_the_spur_is_a_path_of_its_own():
    # a trunk of 80 sides with a spur of 30 sides at its middle: the first path is the longest one (trunk end to the spur's far
    # end is 40 + 30 = 70 < 80 sides), the spur starts at the attachment node
    n, d = paths(line(100, 0, 0, 1, 80) + line(100, 40, -1, 0, 30))
    assert n == [31, 81] and d.splits == 0 and d.cycle_chains == 0


def test_the_trunk_continues_on_the_longer_branch_at_a_junction_whatever_the_angle():
    # a stem of 20 sides ends at a junction where two branches of 40 and 25 sides leave in opposite directions, at a right angle
    # to the stem: the first path is the two branches (65 sides, the diameter), the stem starts at the junction as a path of its own
    e = line(100, 50, 0, 1, 20) + line(100, 70, -1, 0, 40) + line(100, 70, 1, 0, 25)
    n, d = paths(e)
    assert n == [21, 66] and d.splits == 0


def test_a_cycle_is_cut_at_its_shortest_chain_and_that_chain_is_a_path_of_its_own():
    # a square of 4 x 40 sides closed on a junction, with a tail of 30 sides: the square is one chain from the junction to itself,
    # it closes a cycle and is cut; the tail is the tree
    e = line(60, 60, 0, 1, 40) + line(60, 100, 1, 0, 40) + line(100, 100, 0, -1, 40) + line(100, 60, -1, 0, 40) + line(60, 60, 0, -1, 30)
    n, d = paths(e)
    assert n == [31, 161] and d.cycle_chains == 1 and d.paths_before_split == 2 and d.splits == 0


def test_an_isolated_loop_is_one_path():
    e = line(60, 60, 0, 1, 40) + line(60, 100, 1, 0, 40) + line(100, 100, 0, -1, 40) + line(100, 60, -1, 0, 40)
    n, d = paths(e)
    assert n == [161] and d.loops == 1


def test_a_path_is_split_where_it_turns_back():
    # 40 sides east, then 40 sides back west one row below: a U-turn
    e = line(100, 50, 0, 1, 40) + line(100, 90, 1, 0, 1) + line(101, 90, 0, -1, 40)
    n, d = paths(e)
    assert d.splits == 1 and len(n) == 2
    # a right-angle bend is not a turn back
    n, d = paths(line(100, 50, 0, 1, 40) + line(100, 90, 1, 0, 40))
    assert d.splits == 0 and n == [81]


def test_smooth_resamples_every_step_and_keeps_a_straight_line():
    (p,) = cp.smooth(cp.decompose(np.array(line(100, 0, 0, 1, 80)), W, 0.0, 0.0))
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


