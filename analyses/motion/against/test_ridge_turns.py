import numpy as np
import pytest
from scipy.spatial import cKDTree

from analyses.motion.against import ridge_turns as rt
from analyses.motion.decomposition import flights as fl, selection


def test_stroke_end_distance_toy():
    xy = np.array([[0., 0.], [100., 0.], [200., 0.], [1000., 1000.], [1000., 1100.], [1000., 1200.]])
    off = np.array([0, 3, 6])
    ends = end_pts = rt.end_points(xy, off)
    assert ends.tolist() == [[0, 0], [1000, 1000], [200, 0], [1000, 1200]]
    tree = cKDTree(end_pts)
    pts = np.array([[0., 300.], [100., 0.], [1000., 1100.], [1200., 1200.]])
    assert np.allclose(rt.nearest(tree, pts), [300.0, 100.0, 100.0, 200.0])
    # the nearest point of the strokes is not the nearest end
    assert np.allclose(rt.nearest(cKDTree(xy), pts), [300.0, 0.0, 0.0, 200.0])


def test_pair_sums_parallel_and_random():
    rng = np.random.default_rng(1)
    n = 4000
    x, y = rng.random(n) * 50_000, rng.random(n) * 50_000
    o = np.argsort(x)
    x, y = x[o], y[o]
    reg = np.zeros(n, np.int64)
    cell = np.zeros(n, np.int64)
    lo, hi, nb = 1000.0, 40_000.0, 6

    def g(phi):
        S, N = rt.pair_sums(x, y, np.cos(2 * phi), np.sin(2 * phi), reg, cell, 1, lo, hi, nb)
        return S[2, 0] / N[2, 0], N[2, 0]

    par, n_par = g(np.full(n, 0.7))
    assert np.allclose(par, 1.0) and (n_par > 100).all()
    rnd, n_rnd = g(rng.random(n) * np.pi)
    assert (np.abs(rnd) < 5 / np.sqrt(n_rnd)).all()
    # an axial field: opposite directions are the same orientation
    anti, _ = g(np.where(rng.random(n) < 0.5, 0.7, 0.7 + np.pi))
    assert np.allclose(anti, 1.0)
    # perpendicular segments
    perp, _ = g(np.where(rng.random(n) < 0.5, 0.0, np.pi / 2))
    assert abs(perp.mean()) < 0.05
    # pair count equals the brute force count in the bins
    d = np.hypot(x[:, None] - x[None], y[:, None] - y[None])[np.triu_indices(n, 1)]
    assert n_par.sum() == ((d >= lo) & (d < hi)).sum()


def test_g_reading_exponential():
    r = np.sqrt(rt.R_EDGES[:-1] * rt.R_EDGES[1:])
    g = np.exp(-r / 20_000.0)[None, :] * np.ones((3, 1))
    out = rt.g_reading(r, g)
    assert abs(out["G_at_km"]["20"]["value"] - np.exp(-1)) < 0.02
    # G falls to G0 / e at r - r0 = 20 km, r0 the first bin centre
    assert abs(out["r_1_over_e_m"]["value"] - (r[0] + 20_000.0)) < 1500.0


def test_lambert_round_trip():
    from common.legacy import geodetic_to_ecef  # noqa: F401
    from soaring.analysis.preproc.enu import geodetic_to_enu

    rng = np.random.default_rng(2)
    lat0, lon0, alt0 = 45.9, 6.9, 1200.0
    lat, lon = lat0 + (rng.random(50) - 0.5) * 1.5, lon0 + (rng.random(50) - 0.5) * 1.5  # about 100 km
    e, n, _ = geodetic_to_enu(lat, lon, np.full(50, alt0), lat0, lon0, alt0)
    x, y = rt.to_lambert(e, n, lat0, lon0, alt0)
    X, Y = fl.lambert93(lat, lon)
    assert np.hypot(x - X, y - Y).max() < 1.0
    # the origin itself
    x0, y0 = rt.to_lambert(np.zeros(1), np.zeros(1), lat0, lon0, alt0)
    assert np.allclose(np.c_[x0, y0], np.c_[fl.lambert93(lat0, lon0)], atol=0.01)
    # a known point of Lambert-93: Paris Notre-Dame is near (652 400, 6 862 000)
    X, Y = fl.lambert93(48.853, 2.35)
    assert abs(X - 652_400) < 500 and abs(Y - 6_862_000) < 500
    # altitude: 2 km above alt0 shifts a point 100 km out by tens of metres only
    e2, n2, _ = geodetic_to_enu(lat, lon, np.full(50, alt0 + 2000.0), lat0, lon0, alt0)
    x2, y2 = rt.to_lambert(e2, n2, lat0, lon0, alt0)
    assert np.hypot(x2 - x, y2 - y).max() < 60.0


def test_lambert_matches_pyproj():
    pyproj = pytest.importorskip("pyproj")
    t = pyproj.Transformer.from_crs(4326, 2154, always_xy=True)
    lat, lon = np.array([44.5, 45.9, 42.8]), np.array([6.0, 6.9, 0.2])
    X, Y = fl.lambert93(lat, lon)
    px, py = t.transform(lon, lat)
    assert np.hypot(X - px, Y - py).max() < 1.0


def test_resample_and_chords():
    xy = np.c_[np.arange(0, 1001, 5.0), np.zeros(201)]
    (p,) = rt.resample(xy, np.array([0, 201]), 50)
    assert len(p) == 5 and np.allclose(np.diff(p[:, 0]), 250.0)
    t, m = rt.chords(p)
    assert np.allclose(t, [[1, 0]] * 4) and np.allclose(m[:, 0], [125, 375, 625, 875])


def test_ridge_c_straight_stroke_is_one():
    xy = np.c_[np.arange(0, 40_001, 5.0), np.zeros(8001)]
    (p,) = rt.resample(xy, np.array([0, 8001]), 50)
    c, ok = rt.ridge_c([p])
    assert ok[0, 0] == 1 and np.allclose(c[0][ok[0] > 0], 1.0)
    # support: a 40 km stroke enters lags up to 32 km only
    assert rt.U[ok[0] > 0].max() <= 32_000 and rt.U[ok[0] == 0].min() > 32_000


def test_pilot_bootstrap_share():
    pil = np.repeat(np.arange(4), 50)
    ind = (np.arange(200) % 2).astype(float)
    w = rt.pilot_weights(4)
    s = rt.share_boot(ind, pil, 4, w)
    assert s[0] == 0.5 and np.allclose(s[1:], 0.5)
    d = np.r_[np.full(100, 1.0), np.full(100, 5.0)]
    m = rt.median_boot(d, pil, 4, w)
    assert m[0] == 3.0 and set(np.unique(m[1:])) <= {1.0, 5.0}


def test_route_key_interp_and_mask():
    R = rt.SimpleNamespace(X=np.r_[0., 10., 100., 200.], Y=np.zeros(4), S=np.r_[0., 10., 0., 100.], off=np.r_[0, 2, 4], n=2)
    key = rt.route_key(R)
    x, _ = rt.point_at(R, key, np.array([0, 1]), np.array([5.0, 50.0]))
    assert np.allclose(x, [5.0, 150.0])
    m = (np.array([[True, False], [False, False]]), 0.0, 2000.0, 1000.0)
    assert rt.in_mask(m, [500, 1500, -5], [1500, 1500, 1500]).tolist() == [True, False, False]


def test_real_route_lies_in_mask():
    if not rt.CACHE.exists() or not selection.MASKS.exists():
        pytest.skip("disk not mounted")
    import pandas as pd

    d = pd.read_parquet(rt.CACHE / "flights.parquet")
    z = np.load(sorted(rt.CACHE.glob("chunk_*.npz"))[0])
    oc = np.r_[0, np.cumsum(z["n_coarse"])]
    masks = selection.load_masks()
    shares = []
    for r in range(len(z["i"])):
        pop = d["population"].iat[z["i"][r]]
        if pop not in rt.REGIONS or z["L_c"][r] < 20_000:
            continue
        a, b = oc[r], oc[r + 1]
        x, y = rt.to_lambert(z["cx"][a:b].astype(float), z["cy"][a:b].astype(float), z["lat0"][r], z["lon0"][r])
        shares.append(rt.in_mask(masks[pop], x, y).mean())
    assert len(shares) > 20 and np.median(shares) > 0.9
