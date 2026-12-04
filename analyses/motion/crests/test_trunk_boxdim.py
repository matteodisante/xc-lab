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
    pr = dict(r=eps.tolist(), value=np.linspace(1.1, 1.3, len(eps)).tolist(), lo=np.linspace(1.0, 1.2, len(eps)).tolist(), hi=np.linspace(1.2, 1.4, len(eps)).tolist())
    one = dict(d_pred=pr, d_minus_pred=dict(pr, value=np.linspace(-0.1, 0.0, len(eps)).tolist()), trees=1604, trunk_km_quantiles={}, longest_km=661.4, l_min_km=50.0, trunks=17, eps=eps.tolist(), D=d, paths=None,
               network=dict(points=10, eps=eps.tolist(), D=np.linspace(1.0, 1.8, len(eps)).tolist()))
    m = tb.macros(dict(alps=one, pyrenees=one))
    assert m["TrunksAlps"] == "17" and m["LongestKmAlps"] == "661" and m["LMinKmPyrenees"] == "50"
    assert m["DTenKmAlps"] == "1.20" and m["DTenKmAlpsLo"] == "1.10" and m["DTenKmAlpsHi"] == "1.30"
    assert m["NetDTenKmAlps"] == "1.80"
    assert m["DPredTenKmAlps"] == "1.30" and m["DPredTenKmAlpsLo"] == "1.20" and m["DPredTenKmAlpsHi"] == "1.40"
    assert m["DDiffTenKmAlps"] == "$-$0.00" or m["DDiffTenKmAlps"] == "0.00"


def test_written_macros_equal_the_json():
    j, f = tb.OUT / "trunk_boxdim.json", tb.STORY / "generated" / "trunk_boxdim_macros.tex"
    if not (j.exists() and f.exists()) or "d_pred" not in json.loads(j.read_text())["alps"]:
        pytest.skip("run trunk_boxdim first")
    want = "".join(f"\\newcommand{{\\tk{k}}}{{{v}}}\n" for k, v in sorted(tb.macros(json.loads(j.read_text())).items()))
    assert f.read_text() == want


# --- D = 1 / alpha*(s(r)) from the MSD ------------------------------------------------------------------------

def worm_chain(lam, length, step, seed):
    """A smooth random curve of persistence length lam: the tangent angle is a Brownian motion with <cos(dtheta)> = exp(-s / lam), so
    the MSD is 2 lam (s - lam (1 - exp(-s / lam))): alpha* = 1 for s << lam, 1/2 for s >> lam."""
    th = np.cumsum(np.random.default_rng(seed).normal(0, np.sqrt(2 * step / lam), int(length / step)))
    return np.vstack([[0.0, 0.0], np.cumsum(step * np.c_[np.cos(th), np.sin(th)], axis=0)])


def pred(curves_, eps, step):
    ks, s = tb.lag_grid((len(curves_[0]) - 1) * step, step)
    msd = tb.trunk_msd(curves_, ks)
    w = tb.cg.draws(len(curves_), 20, tb.SEED)
    return w, msd, s, tb.predicted(w, msd, s, eps)


def test_straight_line_has_alpha_one_and_dpred_one():
    x = np.arange(0.0, 200000.0, 10.0)
    line = np.c_[0.6 * x, 0.8 * x]  # unit speed: the points are 10 m apart along the line
    eps = boxdim.eps_grid(200.0, 5000.0)
    w, msd, s, (dp, sr) = pred([line, line + [1000.0, 0.0]], eps, 10.0)
    alpha = 0.5 * np.gradient(np.log(msd[0]), np.log(s))
    assert np.allclose(alpha, 1.0, atol=1e-6)
    assert np.allclose(dp, 1.0, atol=1e-6)
    assert np.allclose(sr[0], eps, rtol=1e-6)  # the chord of a line is its arc length


def test_dpred_follows_a_known_msd_and_s_of_r_is_monotone():
    s = 100.0 * 10 ** (np.arange(0, 46) / 15)
    msd = (s ** 1.6)[None, :]  # alpha* = 0.8: D_pred = 1.25
    eps = boxdim.eps_grid(100.0, 5000.0)
    dp, sr = tb.predicted(np.ones((1, 1)), msd, s, eps)
    assert np.allclose(dp, 1.25, atol=1e-6)
    assert np.all(np.diff(sr[0]) > 0)
    assert np.allclose(sr[0], eps ** (1 / 0.8), rtol=1e-6)  # sqrt(s^1.6) = r


def test_dpred_tracks_d_on_a_persistent_random_walk():
    """The tolerances are the point of the check. r <= lam / 4: a smooth line, D and D_pred both about 1 (within 0.1). r >> lam (here r >= 8 lam):
    D_pred -> 1 / (1/2) = 2 but the box count of a random walk of finite length approaches 2 only logarithmically (measured about 1.55 for
    10 curves of 2000 km, lam = 1 km, against D_pred about 1.9), so there only the same direction is required: both above 1.4, within 0.5."""
    lam, step = 1000.0, 100.0
    cur = [worm_chain(lam, 2000e3, step, i) for i in range(10)]
    eps = boxdim.eps_grid(200.0, 40000.0)
    w, d = tb.trunk_draws(cur, eps, n_boot=20)
    w, msd, s, (dp, _) = pred(cur, eps, step)
    small, large = (eps <= 0.25 * lam) & (eps >= 2 * step), eps >= 8 * lam
    assert np.all(np.abs(d[0][small] - dp[0][small]) <= 0.1) and np.all(dp[0][small] < 1.15)
    assert np.all(d[0][large][:-3] > 1.4) and np.all(dp[0][large][:-3] > 1.4)  # the last sizes are noisy (few boxes)
    assert np.all(np.abs(d[0][large][:-3] - dp[0][large][:-3]) <= 0.5)
    msd_th = 2 * lam * (s - lam * (1 - np.exp(-s / lam)))
    ok = s <= 1e5  # beyond L / 20 the few pairs make the sample MSD noisy
    assert np.allclose(((w[0] @ msd) / w[0].sum())[ok], msd_th[ok], rtol=0.15)  # the MSD of the walk is the known one
