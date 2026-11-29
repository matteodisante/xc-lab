"""alpha*, C(u) and D(r) of the crest paths on paths whose geometry is known."""

import numpy as np

from analyses.motion.crests import boxdim, crest_geometry as cg
from analyses.motion.crests import crest_paths as cp


def straight(n):
    return np.c_[np.arange(n) * cp.STEP_M, np.zeros(n)]


def walk(n, turn, seed):
    """A path with a random heading changing by `turn` rad per step (a smooth random curve)."""
    th = np.cumsum(np.random.default_rng(seed).normal(0, turn, n))
    return np.cumsum(cp.STEP_M * np.c_[np.cos(th), np.sin(th)], axis=0)


def sums(paths):
    ks, s = cg.lags_m(max(cp.length(p) for p in paths))
    off = np.r_[0, np.cumsum([len(p) for p in paths])].astype(np.int64)
    msd, cos = cg.per_path(np.ascontiguousarray(np.concatenate(paths)), off, ks)
    return s, msd, cos, cg.enters(np.array([cp.length(p) for p in paths]), s)


def test_lags_start_at_the_cutoff_and_stay_within_the_longest_path():
    ks, s = cg.lags_m(20000.0)
    assert s[0] == cg.S_MIN_M and s[-1] <= 20000.0 and np.all(np.diff(s) > 0) and np.all(s == ks * cp.STEP_M)


def test_a_straight_path_has_alpha_one_and_memory_one():
    paths = [straight(1500)] * (cg.MIN_PATHS + 5)
    s, msd, cos, ok = sums(paths)
    assert np.allclose(msd[0], s ** 2)
    assert np.allclose(cos[0][np.isfinite(cos[0])], 1.0)
    w = np.ones((1, len(paths)))
    a, n = cg.alpha_star(w, msd, ok, s)
    assert np.allclose(a[0], 1.0)
    assert np.allclose(cg.cos_mean(w, cos, ok, n)[0], 1.0)


def test_a_path_enters_a_lag_when_it_is_long_enough():
    ok = cg.enters(np.array([1000.0, 2000.0]), np.array([800.0, 1000.0, 1600.0]))
    assert ok.tolist() == [[True, False, False], [True, True, True]]


def test_a_random_curve_bends_alpha_below_one_and_loses_its_direction():
    paths = [walk(3000, 0.1, k) for k in range(cg.MIN_PATHS + 5)]
    s, msd, cos, ok = sums(paths)
    a, n = cg.alpha_star(np.ones((1, len(paths))), msd, ok, s)
    assert a[0, 0] > 0.9 and a[0, n - 1] < 0.7
    c = cg.cos_mean(np.ones((1, len(paths))), cos, ok, n)[0]
    assert c[0] > 0.9 and c[n - 1] < 0.3


def test_band_is_zero_for_identical_draws_and_wide_for_scattered_ones():
    same = np.tile([[1.0, 2.0]], (5, 1))
    b = cg.band(same)
    assert b["band"][0] == b["band"][1] == [1.0, 2.0]
    spread = np.vstack([[1.0], [0.0], [2.0], [1.0], [3.0]])
    b = cg.band(spread)
    assert b["band"][0][0] < 1.0 < b["band"][1][0]


def test_draws_resample_the_paths():
    w = cg.draws(30, size=10)
    assert w.shape == (11, 30) and np.all(w[0] == 1) and np.all(w[1:].sum(1) == 30)


def test_the_box_dimension_of_a_straight_path_is_one():
    eps = boxdim.eps_grid(200.0, 2000.0)
    nb = cg.box_counts([straight(4000)] * 3, eps)
    assert np.allclose(cg.dimension(np.ones((1, 3)), nb, eps)[0][1:-1], 1.0, atol=0.05)


def test_inverse_alpha_interpolates_in_log_s():
    s = np.array([100.0, 1000.0, 10000.0])
    inv = cg.inverse_alpha(np.array([[1.0, 0.8, 0.5]]), s, np.array([316.2278, 3162.278]))
    assert np.allclose(inv[0], [1 / 0.9, 1 / 0.65], atol=1e-3)
