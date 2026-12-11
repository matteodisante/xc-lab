"""Tests of the step-2b guide term: the walker converges to a synthetic ridge, not without the pull; b = 0 is the step-2a walker; the perpendicular gradient and the TPI."""

import numpy as np
import pytest

from analyses.motion.model.v2.heading import sde_check as sc
from analyses.motion.model.v2.sim import axis_test as at
from analyses.motion.model.v2.sim import guide as gd


class Ridge:
    """psi = -c (y / w)^2: a crest along the x axis (psi > 0 means higher; the maximum is on y = 0)."""

    def __init__(self, w=3000.0, c=100.0):
        self.w, self.c = w, c

    def grad(self, x, y):
        return np.zeros_like(np.asarray(y, float)), -2 * self.c * np.asarray(y, float) / self.w ** 2


def final_y(b, N=200):
    R = Ridge()
    F = sc.Const(0.7, 0.0)  # axis along x
    P = {"F": F, "A_n": np.full(4, 0.07), "D": 0.01, "lam": 0.0, "b": b, "form": "pull", "guide": R, "sign": 1.0, "g_med": abs(R.grad(0, 2000.0)[1]), "tg": 0.0, "a_g": 0.0}
    r = gd.walk_guide(np.zeros(N), np.full(N, 2000.0), np.zeros(N), np.full(N, 150e3), np.zeros(N), np.zeros(N), P, seed=2)
    return np.abs(r["y_s"][:, -100:]).mean()  # last 50 km


def test_walker_converges_to_the_ridge_only_with_the_pull():
    assert final_y(0.2) < 1.0e3
    assert final_y(0.0) > 3e3


def test_b_zero_is_the_step_2a_walker():
    F = sc.Const(0.7, 0.3)
    N = 40
    th0, tg, ag = np.linspace(0, 3, N), np.linspace(1, 2, N), np.full(N, 0.1)
    x0, y0, L = np.zeros(N), np.zeros(N), np.full(N, 30e3)
    an = np.array([0.03, 0.04, 0.06, 0.08])
    a = at.walk(F, x0, y0, th0, L, tg, ag, 0.044, 0.02, an, seed=5)
    P = {"F": F, "A_n": an, "D": 0.044, "lam": 0.02, "b": 0.0, "form": "pull", "guide": Ridge(), "g_med": 1.0}
    b = gd.walk_guide(x0, y0, th0, L, tg, ag, P, seed=5)
    assert np.allclose(a["x_s"], b["x_s"], equal_nan=True) and np.allclose(a["S"], b["S"])


def test_perp_gradient_is_across_the_axis():
    px, py = gd.perp_gradient(np.array([1.0, 1.0]), np.array([1.0, 1.0]), np.array([0.0, np.nan]))
    assert (px[0], py[0]) == pytest.approx((0.0, 1.0)) and (px[1], py[1]) == (1.0, 1.0)  # axis along x: only the y part; NaN axis: g itself


def test_tpi_of_a_bump_is_positive_on_top_and_nan_free_on_ground():
    z = np.zeros((101, 101), np.float32)
    z[45:56, 45:56] = 100.0
    z[:, :5] = np.nan
    p = gd.tpi(z, 200.0, 1.0)
    assert p[50, 50] > 30 and p[10, 90] == pytest.approx(0.0, abs=1.0) and np.isnan(p[50, 2])


def ridge_path(k, y0=2000.0, N=20):
    """Tilted-lock walker without noise on the ridge, y_med = 20 km (|g_perp| = g_med there), heading relaxing at A = 0.3 per km; returns the lateral offset at the 500 m samples."""
    R = Ridge()
    P = {"F": sc.Const(0.7, 0.0), "A_n": np.full(4, 0.3), "D": 0.0, "lam": 0.0, "k": k, "guide": R, "sign": 1.0, "g_med": abs(R.grad(0, 20e3)[1]), "tg": 0.0, "a_g": 0.0, "form": "tilt"}
    r = gd.walk_guide(np.zeros(N), np.full(N, y0), np.zeros(N), np.full(N, 300e3), np.zeros(N), np.zeros(N), P, seed=2)
    return r["y_s"][0]


def test_tilted_lock_converges_to_the_ridge_without_overshoot():
    y = ridge_path(1.0)
    assert y.min() > -0.1 * 2000.0 and abs(y[-1]) < 0.1 * 2000.0  # no overshoot past the crest line beyond 10% of the offset, converged
    assert ridge_path(0.0)[-1] == pytest.approx(2000.0, abs=1.0)  # k = 0: the lock alone keeps the lateral offset


def test_drift_walker_converges_to_the_crest_and_keeps_moving_along_x():
    R = Ridge()
    N, y0, L = 20, 2000.0, 100e3
    P = {"F": sc.Const(0.7, 0.0), "A_n": np.full(4, 0.3), "D": 0.0, "lam": 0.0, "u0": 0.2, "guide": R, "sign": 1.0, "g_med": abs(R.grad(0, y0)[1]), "form": "drift"}
    r = gd.walk_drift(np.zeros(N), np.full(N, y0), np.zeros(N), np.full(N, L), np.zeros(N), np.zeros(N), P, seed=2)
    y, x = r["y_s"][0], r["x_s"][0]
    assert y.min() > -0.1 * y0 and abs(y[-1]) < 0.1 * y0
    assert x[-1] > 0.9 * L and np.all(np.diff(x) > 0)
    P0 = {**P, "u0": 0.0}
    r0 = gd.walk_drift(np.zeros(N), np.full(N, y0), np.zeros(N), np.full(N, L), np.zeros(N), np.zeros(N), P0, seed=2)
    assert r0["y_s"][0][-1] == pytest.approx(y0, abs=1.0)
