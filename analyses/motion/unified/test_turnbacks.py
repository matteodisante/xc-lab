import numpy as np

from analyses.motion.unified import turnbacks as tb


def line(points, step=10.0):
    """Fixes every `step` metres along the polyline through `points` (m)."""
    P = np.asarray(points, float)
    seg = np.hypot(*np.diff(P, axis=0).T)
    s = np.arange(0, seg.sum(), step)
    c = np.r_[0, np.cumsum(seg)]
    return np.interp(s, c, P[:, 0]), np.interp(s, c, P[:, 1])


def detect(x, y, **kw):
    t = np.arange(len(x), dtype=float)
    k = tb.coarse(t, x, y)
    px, py = x[k], y[k]
    s, ang, idx = tb.turnbacks(px, py, **kw)
    return s / tb.arc(px, py)[-1], ang


def test_straight_line_has_no_turnback():
    u, _ = detect(*line([(0, 0), (40000, 0)]))
    assert len(u) == 0


def test_out_and_return_is_one_turnback_at_half():
    u, ang = detect(*line([(0, 0), (20000, 0), (0, 300)]))
    assert len(u) == 1 and abs(u[0] - 0.5) < 0.02 and abs(np.rad2deg(abs(ang[0])) - 180) < 5


def test_circles_drifting_along_a_line_are_not_turnbacks():
    t = np.arange(0, 12000.0)  # 3 m/s drift, circles of radius 80 m, period 30 s
    x, y = 3 * t + 80 * np.cos(2 * np.pi * t / 30), 80 * np.sin(2 * np.pi * t / 30)
    k = tb.coarse(t, x, y)
    assert 30 < len(k) < len(t) / 20  # the circles are gone
    assert len(tb.turnbacks(x[k], y[k])[0]) == 0


def test_corner_of_90_degrees_is_not_a_turnback_at_120():
    u, _ = detect(*line([(0, 0), (15000, 0), (15000, 15000)]))
    assert len(u) == 0
    u90, ang = detect(*line([(0, 0), (15000, 0), (15000, 15000)]), thr_deg=60)
    assert len(u90) == 1 and abs(np.rad2deg(ang[0]) - 90) < 5  # left turn is positive


def test_zigzag_with_three_reversals():
    u, ang = detect(*line([(0, 0), (10000, 0), (0, 200), (10000, 400), (0, 600)]))
    assert len(u) == 3 and np.allclose(u, [0.25, 0.5, 0.75], atol=0.03)


def test_grid_counts_include_the_main_setting():
    x, y = line([(0, 0), (20000, 0), (0, 300)])
    k = tb.coarse(np.arange(len(x), dtype=float), x, y)
    g = tb.grid_counts(x[k], y[k])
    assert g.shape == (3, 3) and g[1, 1] == 1 and g[0, 0] >= 1


def test_time_grid_is_every_10s_from_the_first_fix():
    t = np.arange(100.0, 160.0)
    g, x, y = tb.time_grid(t, 2 * t, 0 * t)
    assert np.allclose(np.diff(g), 10) and g[0] == 0 and np.allclose(x, 2 * (g + 100))


def test_best_course_and_near_course():
    p = np.array([(0, 0), (1000, 0), (2000, 0), (4000, 0), (2000, 10), (0, 20)], float)
    idx = tb.best_course(p, 1)
    assert list(idx) == [3]
    s = tb.arc(p[:, 0], p[:, 1])
    assert list(tb.near_course(np.array([s[3] + 2900, s[3] + 3100]), s, idx)) == [True, False]


# --- the cache and the numbers of out/turnbacks.json -------------------------------------------------------------------------------------

import json  # noqa: E402
import glob  # noqa: E402

import pytest  # noqa: E402

from analyses.motion.unified import run_turnbacks as rt  # noqa: E402

needs_cache = pytest.mark.skipif(not (rt.CACHE.exists() and (rt.OUT / "turnbacks.json").exists()), reason="turn-back cache or json missing (disk not mounted)")


@needs_cache
def test_stored_counts_are_the_detector_on_the_stored_coarse_routes():
    z = np.load(sorted(glob.glob(str(rt.CACHE / "chunk_*.npz")))[100])
    o = np.r_[0, np.cumsum(z["n_coarse"])]
    for f in range(min(40, len(z["n_coarse"]))):
        sl = slice(o[f], o[f + 1])
        px, py = z["cx"][sl].astype(float), z["cy"][sl].astype(float)
        assert len(tb.turnbacks(px, py)[0]) == z["n_tb"][f]
        assert tb.grid_counts(px, py)[1, 1] == z["counts"][f, 4] == z["n_tb"][f]


@needs_cache
def test_json_rates_are_recomputed_from_the_cache():
    j = json.loads((rt.OUT / "turnbacks.json").read_text())
    fl, tbs = rt.load_all()
    fl = fl[fl["L_c"] > 0]
    for pop in ("hill", "pyrenees"):
        d = fl[fl["population"] == pop]
        r = j["rate"][f"{pop}/all"]
        assert r["n_flights"] == len(d) and r["n_turnbacks"] == d["n_tb"].sum()
        assert np.isclose(r["per_100km"], 1e5 * d["n_tb"].sum() / d["L_c"].sum())
        assert np.isclose(r["share_with_turnback"], (d["n_tb"] > 0).mean())
        assert r["band90"][0] < r["per_100km"] < r["band90"][1]
        assert np.isclose(j["grid"][f"{pop}/all"]["3000/120"], r["per_100km"])  # the main setting is a point of the grid
    assert len(tbs) == fl["n_tb"].sum()  # no turn-back on a zero-length route
