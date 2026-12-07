"""Tests of the wind estimators on synthetic tracks with a known wind (1 s grid, 0.5 m position noise)."""

import numpy as np

from analyses.motion.lowland import wind

TOL = 0.3  # m/s


def circling(n, w, va=12.0, period=25.0, phase=0.3, sign=1, rng=None, noise=0.5):
    t = np.arange(n, dtype=float)
    ang = phase + sign * TWO_PI * t / period
    r = va * period / TWO_PI
    pos = np.column_stack([w[0] * t + r * np.cos(ang), w[1] * t + r * np.sin(ang)])
    return pos + (rng or np.random.default_rng(0)).normal(0, noise, pos.shape)


TWO_PI = 2 * np.pi


def gliding(n, w, va=10.0, leg=120, rng=None, noise=0.5, headings=None):
    rng = rng or np.random.default_rng(1)
    nleg = n // leg + 1
    th = rng.uniform(0, TWO_PI, nleg) if headings is None else np.resize(headings, nleg)
    th = np.repeat(th, leg)[:n]
    v = np.column_stack([va * np.cos(th) + w[0], va * np.sin(th) + w[1]])
    pos = np.vstack([[0, 0], np.cumsum(v, axis=0)[:-1]])
    return pos + rng.normal(0, noise, pos.shape)


def test_climb_wind_recovers_wind():
    rng = np.random.default_rng(5)
    for w in [(0.0, 0.0), (4.0, -2.0), (-3.0, 3.0), (0.0, 6.0)]:
        for period in (20.0, 25.0, 30.0):
            for sign in (1, -1):
                c = wind.climb_wind(circling(150, w, period=period, sign=sign, phase=rng.uniform(0, 6), rng=rng))
                assert c is not None
                assert abs(c["wx"] - w[0]) < TOL and abs(c["wy"] - w[1]) < TOL, (w, period, sign, c)
                assert c["k"] >= 3


def test_climb_wind_needs_a_whole_turn():
    assert wind.climb_wind(circling(30, (3.0, 0.0))) is None  # shorter than 60 s
    straight = np.column_stack([10.0 * np.arange(120), np.zeros(120)])
    assert wind.climb_wind(straight) is None


def test_climb_wind_cap():
    assert wind.climb_wind(circling(120, (30.0, 0.0))) is None


def test_circle_fit_exact_and_noisy():
    th = np.linspace(0, TWO_PI, 40, endpoint=False)
    cx, cy, r = wind.circle_fit(3 + 10 * np.cos(th), -2 + 10 * np.sin(th))
    assert np.allclose([cx, cy, r], [3, -2, 10], atol=1e-6)
    rng = np.random.default_rng(2)
    th = rng.uniform(0, TWO_PI, 200)
    cx, cy, r = wind.circle_fit(3 + 10 * np.cos(th) + rng.normal(0, 0.3, 200), -2 + 10 * np.sin(th) + rng.normal(0, 0.3, 200))
    assert np.allclose([cx, cy, r], [3, -2, 10], atol=0.2)


def glide_window(w, n=3000, **kw):
    pos = gliding(n, w, **kw)
    st = np.zeros(n, int)
    t, vx, vy = wind.glide_blocks(pos, st, np.arange(n, dtype=float))
    return t, vx, vy


def test_glide_blocks_count():
    t, vx, vy = glide_window((0, 0), n=100)
    assert len(t) == 9 or len(t) == 10
    assert np.allclose(np.hypot(vx, vy).mean(), 10, atol=0.3)


def test_window_glide_recovers_wind_and_airspeed():
    for seed, w in enumerate([(4.0, -2.0), (-3.0, 3.0), (0.0, 5.0), (1.0, 1.0)]):
        t, vx, vy = glide_window(w, rng=np.random.default_rng(seed + 10))
        g = wind.window_glide(vx, vy)
        assert g is not None
        assert abs(g["wx"] - w[0]) < TOL and abs(g["wy"] - w[1]) < TOL, (w, g)
        assert abs(g["va"] - 10) < TOL and g["va_ok"]


def test_window_glide_rejects_alike_headings():
    t, vx, vy = glide_window((3.0, 0.0), headings=[0.0, 0.2, -0.2])
    assert wind.resultant(vx, vy) > wind.MAX_RESULTANT
    assert wind.window_glide(vx, vy) is None


def test_window_glide_rejects_few_blocks():
    t, vx, vy = glide_window((3.0, 1.0), n=150)
    assert wind.window_glide(vx, vy) is None


def test_flight_estimates_windows():
    w = (3.0, -1.0)
    n_g = 3500
    glide = gliding(n_g, w, rng=np.random.default_rng(3))
    climb = circling(120, w, rng=np.random.default_rng(4)) + glide[-1]
    pos = np.vstack([glide, climb, glide + climb[-1] - glide[0]])
    st = np.concatenate([np.zeros(n_g, int), np.full(120, 2), np.zeros(n_g, int)])
    grid = np.arange(len(pos), dtype=float)
    climbs, win = wind.flight_estimates([(grid, pos, st)])
    assert len(climbs) == 1 and abs(climbs[0]["wx"] - w[0]) < TOL
    assert set(win) == {0, 1}
    assert len(win[0]["climbs"]) + len(win[1]["climbs"]) == 1
    for k in win:
        g = win[k]["glide"]
        assert g is not None and abs(g["wx"] - w[0]) < TOL and abs(g["wy"] - w[1]) < TOL


def test_agreement():
    rng = np.random.default_rng(0)
    cx, cy = rng.normal(0, 4, 100), rng.normal(0, 4, 100)
    a = wind.agreement(cx, cy, cx + rng.normal(0, 0.3, 100), cy + rng.normal(0, 0.3, 100))
    assert a["median_dw"] < 0.6 and a["corr_east"] > 0.99 and a["median_angle"] < 10
    null = wind.agreement(cx, cy, rng.permutation(cx), rng.permutation(cy))
    assert null["median_dw"] > 3 and abs(null["corr_east"]) < 0.3
    assert wind.agreement([], [], [], []) == dict(n=0)
    assert abs(wind.angle_deg(1, 0, 0, 1) - 90) < 1e-9
