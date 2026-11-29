import numpy as np

from analyses.motion.against import geometry, gyration


def test_gyration_straight_line():
    n, m, h = 101, 20, 10.0
    xy = np.column_stack([h * np.arange(n), np.zeros(n)])
    g = gyration.per_path(xy, np.array([0, n]), np.array([m]))[0, 0]
    assert np.isclose(g[0], h**2 * ((m + 1) ** 2 - 1) / 12)
    assert g[1] == 0 and g[2] == 0


def test_gyration_circle_is_round():
    n = 400
    a = 2 * np.pi * np.arange(n) / n
    xy = 1000 * np.column_stack([np.cos(a), np.sin(a)])
    g = gyration.per_path(xy, np.array([0, n]), np.array([n - 1]))[0, 0]
    assert np.isclose(g[2], 1, atol=1e-6) and np.isclose(g[0], 1000**2 / 2, rtol=1e-6)


def test_gyration_too_short_path_is_nan():
    xy = np.column_stack([np.arange(10.0), np.zeros(10)])
    assert np.isnan(gyration.per_path(xy, np.array([0, 10]), np.array([20]))).all()


def test_weighted_median_follows_the_weights():
    draws = geometry.Draws(np.array([[1, 1, 5], [5, 1, 1]], np.uint8), np.arange(3), False)
    v = np.array([1.0, 2.0, 3.0])
    assert gyration.weighted_median(v, draws, np.ones(3, bool)).tolist() == [2.0, 3.0, 1.0]


def test_share_pairs_the_draws():
    n = geometry.N_BOOT
    crest = np.vstack([[0.9], np.full((n, 1), 0.8)])
    route = np.vstack([[0.8], np.full((3 * n, 1), 0.6)])
    s = geometry.share(crest, route)
    assert s.shape == route.shape and np.isclose(s[0, 0], 0.5) and np.isclose(s[1:, 0], 0.5).all()


def test_estimates_of_a_straight_path():
    s = 100.0 * 10 ** (np.arange(8) / 5)
    msd = np.tile(s**2, (4, 1))
    ok = np.ones_like(msd, bool)
    cols = geometry.columns(msd, np.ones_like(msd), ok)
    alpha, cos = geometry.estimates(cols.sum(0, keepdims=True), s, len(s))
    assert np.allclose(alpha, 1) and np.allclose(cos, 1)
