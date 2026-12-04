"""Tests of trunk_boxdim.py: the box counter on a line and on a filled square, the trunk of a toy tree, the macros against the JSON."""

import json

import numpy as np
import pytest

from analyses.motion.crests import boxdim, trunk_boxdim as tb

W = 40  # width of the toy grid: corner (row, col) has id row * (W + 1) + col


def cid(row, col):
    return row * (W + 1) + col


def chain(cells):
    """Sides joining consecutive (row, col) corners of the list."""
    return [(cid(*a), cid(*b)) for a, b in zip(cells[:-1], cells[1:])]


def test_line_has_dimension_one():
    x = np.arange(0.0, 200000.0, 10.0)
    line = np.c_[x, 0.3 * x]
    eps = boxdim.eps_grid(200.0, 5000.0)
    d = tb.trunk_dimension([line, line + [1000.0, 0.0]], eps, n_boot=20)
    assert np.allclose(d["value"][1:-1], 1.0, atol=0.04)  # the two ends of the grid use one-sided slopes


def test_filled_square_has_dimension_two_at_small_r():
    g = np.arange(0.0, 1000.0, 1.0)
    pts = np.c_[np.repeat(g, len(g)), np.tile(g, len(g))]
    eps = boxdim.eps_grid(4.0, 12.0, 6)  # larger boxes feel the edge of the square
    assert np.allclose(tb.cloud_dimension(pts, eps), 2.0, atol=0.05)


def test_trunk_of_a_y_tree_is_its_longest_path():
    stem = [(r, 5) for r in range(0, 11)]  # 10 sides, ending at the junction (10, 5)
    left = [(10, 5)] + [(10 + k, 5 - k) for k in range(1, 7)]  # 6 sides
    right = [(10, 5)] + [(10 + k, 5 + k) for k in range(1, 9)]  # 8 sides: the longer arm
    other = [(30, 30), (30, 31), (30, 32)]  # a second tree, 2 sides
    e = np.array(chain(stem) + chain(left) + chain(right) + chain(other))
    t = sorted(tb.trunk_nodes(e), key=len, reverse=True)
    assert len(t) == 2
    assert len(t[0]) == 10 + 8 + 1  # the stem and the long arm
    assert set(t[0]) == {cid(*c) for c in stem + right}
    assert set(t[1]) == {cid(*c) for c in other}


def test_cohort_prefers_100_km_when_it_has_enough_trunks():
    assert tb.cohort(np.full(10, 120e3))[0] == 100e3
    l_min, sel = tb.cohort(np.r_[np.full(9, 120e3), np.full(5, 60e3)])
    assert l_min == 50e3 and len(sel) == 14


def test_macros_from_a_toy_result():
    eps = np.array(boxdim.eps_grid(100.0, 10000.0))
    d = dict(value=np.linspace(1.0, 1.2, len(eps)).tolist(), band=[np.linspace(0.9, 1.1, len(eps)).tolist(), np.linspace(1.1, 1.3, len(eps)).tolist()])
    one = dict(trees=1604, trunk_km_quantiles={}, longest_km=661.4, l_min_km=50.0, trunks=17, eps=eps.tolist(), D=d, paths=None,
               network=dict(points=10, eps=eps.tolist(), D=np.linspace(1.0, 1.8, len(eps)).tolist()))
    m = tb.macros(dict(alps=one, pyrenees=one))
    assert m["TrunksAlps"] == "17" and m["LongestKmAlps"] == "661" and m["LMinKmPyrenees"] == "50"
    assert m["DTenKmAlps"] == "1.20" and m["DTenKmAlpsLo"] == "1.10" and m["DTenKmAlpsHi"] == "1.30"
    assert m["NetDTenKmAlps"] == "1.80"


def test_written_macros_equal_the_json():
    j, f = tb.OUT / "trunk_boxdim.json", tb.STORY / "generated" / "trunk_boxdim_macros.tex"
    if not (j.exists() and f.exists()):
        pytest.skip("run trunk_boxdim first")
    want = "".join(f"\\newcommand{{\\tk{k}}}{{{v}}}\n" for k, v in sorted(tb.macros(json.loads(j.read_text())).items()))
    assert f.read_text() == want
