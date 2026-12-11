"""Tests of the step-2a walker: von Mises orders of the goal and of the lock, streamlines, the 1/e crossing, and that the axis correlation sums are those of `inputs.axis_sums`."""

import numpy as np
import pytest

from analyses.motion.model.v2.heading import inputs as ip
from analyses.motion.model.v2.heading import sde_check as sc
from analyses.motion.model.v2.sim import axis_test as at

D = 0.044


def run(F, N, L_km, th0, tg, a_g, D, lam, an, **kw):
    n = np.full(N, 1.0)
    return at.walk(F, np.zeros(N), np.zeros(N), th0 * n, L_km * 1e3 * n, tg * n, a_g * n, D, lam, an, return_theta=True, seed=3, **kw)


def test_goal_only_matches_von_mises():
    tg, a_g = 0.7, 0.10
    r = run(sc.Const(0.7), 1500, 300.0, tg, tg, a_g, D, 0.0, [0, 0, 0, 0])
    obs = np.cos(r["th_s"][:, 80:] - tg).mean()  # after 40 km
    assert obs == pytest.approx(sc.vm(a_g / D), abs=0.03)


def test_lock_only_matches_von_mises():
    phi, A = 0.35, 0.07
    r = run(sc.Const(0.7, phi), 1500, 300.0, phi, 0.0, 0.0, D, 0.0, [A] * 4)  # c = 0.7 is the bin 3 of the lock
    obs = np.cos(2 * (r["th_s"][:, 80:] - phi)).mean()
    assert obs == pytest.approx(sc.vm(A / (2 * D)), abs=0.03)


def test_streamline_walker_goes_straight_along_the_axis():
    phi = 0.5
    for th0, off in ((phi + 0.3, 0.0), (phi + np.pi - 0.3, np.pi)):
        r = run(sc.Const(0.7, phi), 50, 50.0, th0, 0.0, 0.0, 0.0, 0.0, [0] * 4, streamline=True)
        assert np.allclose(np.cos(r["th_s"][:, 1:100] - (phi + off)), 1.0)
        assert (r["S"][..., 0].sum(1) / r["S"][..., 1].sum(1) == pytest.approx(1.0))


def test_crossing_of_an_exponential_returns_its_length():
    u = np.array(ip.LAGS6) * ip.STEP_KM
    assert ip.crossing(u, np.exp(-u / 20.0))[0] == pytest.approx(20.0, rel=0.05)


def test_jump_kernel_cosine():
    k = np.random.default_rng(0).uniform(-np.radians(30), np.radians(30), 400000)
    assert at.jump_cos() == pytest.approx(np.cos(np.pi + k).mean(), abs=2e-3)


def test_pair_sums_equal_inputs_axis_sums_on_a_route():
    F = sc.Smooth(8.0, 0.7, seed=2)
    s = np.arange(0, 120e3 + 1, 500.0)
    x, y = 1e3 * np.cumsum(np.cos(0.4 + 0.3 * np.sin(s / 4e4))) / 2, 1e3 * np.cumsum(np.sin(0.4 + 0.3 * np.sin(s / 4e4))) / 2
    a = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    ref = ip.axis_sums(F, x, y, a, (x[0], y[0]), np.random.default_rng(1))[:, 0]  # data part
    n = int(a[-1] // 500) + 1
    phi = F.at(np.interp(np.arange(n) * 500.0, a, x), np.interp(np.arange(n) * 500.0, a, y))[0][None].astype(np.float32)
    got = at.pair_sums(phi, np.array([n]))[0]
    assert np.allclose(got[:, 1], ref[:, 1])
    assert np.allclose(got[:, 0], ref[:, 0], atol=1e-3 * ref[:, 1].max())


def test_starts_table_on_disk():
    if not at.CACHE.exists() or not (at.CACHE / "starts.npz").exists():
        pytest.skip("starts not built or SSD_DATA not mounted")
    st = at.load_starts()
    assert len(st["L"]) == 16349
    assert 0.015 < float(st["lam_per_km"]) < 0.03
    assert np.isfinite(st["theta0"]).all() and (st["L"] > 0).all()


def test_ground_sums_on_a_straight_line():
    n = 120
    x = np.arange(n, dtype=np.float32)[None] * 500.0
    y = np.zeros((1, n), np.float32)
    chord, rb = at.ground_sums(np.full((1, n), 0.3, np.float32), x, y, np.array([n]))
    u = np.array(ip.LAGS6) * ip.STEP_KM
    assert np.allclose(chord[0, :, 0] / chord[0, :, 1] / 1e3, u)
    assert np.allclose(rb[0, :, 0], rb[0, :, 1]) and rb[0, :, 1].sum() == chord[0, :, 1][u <= 47.9].sum()  # C = 1; pairs below 48 km
