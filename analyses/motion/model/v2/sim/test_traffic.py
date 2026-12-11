"""Tests of step 2d: the traffic axis from sums, the field lookup, the year split, the 500 m chord order, the traffic lock of `heading_step`, and the files on disk."""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion.model.v2.heading import sde_check as sc
from analyses.motion.model.v2.sim import axis_test as at
from analyses.motion.model.v2.sim import guide as gd
from analyses.motion.model.v2.sim import traffic as tr


def test_axis_from_sums_recovers_axis_and_coherence():
    n = 60
    Cx, Cy, Wt, Nn = (np.zeros((n, n)) for _ in range(4))
    th = 0.3
    Cx[:], Cy[:], Wt[:], Nn[:] = 500 * np.cos(2 * th), 500 * np.sin(2 * th), 500.0, 1.0
    phi, coh, rho = tr.axis_from_sums(Cx, Cy, Wt, Nn, 2.0)
    assert phi[30, 30] == pytest.approx(th, abs=1e-3) and coh[30, 30] == pytest.approx(1.0, abs=1e-3)
    # half of the steps along 0, half along pi/2: the axial vector cancels, coherence 0
    Cx[:], Cy[:] = 0.0, 0.0
    phi, coh, rho = tr.axis_from_sums(Cx, Cy, Wt, Nn, 2.0)
    assert coh[30, 30] == pytest.approx(0.0, abs=1e-6)
    # low density: NaN
    Nn[:] = 1e-4
    assert np.isnan(tr.axis_from_sums(Cx, Cy, Wt, Nn, 2.0)[0]).all()


def test_traffic_field_nearest_cell_and_nan_off_grid(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "ROOT", tmp_path)
    f = tr.folder(2.0)
    f.mkdir(parents=True)
    phi = np.full((10, 10), np.nan, np.float32)
    phi[2, 3] = 1.0
    for name, a in (("phi", phi), ("coh", np.full((10, 10), 0.5, np.float32)), ("rho", np.full((10, 10), 9.0, np.float32))):
        np.save(f / f"{name}.npy", a)
    T = tr.TrafficField(2.0)
    x, y = T.x0 + 3.5 * tr.CELL_M, T.y0 - 2.5 * tr.CELL_M
    p, c = T.at(np.array([x, x, T.x0 - 10.0]), np.array([y, y - 5 * tr.CELL_M, y]))
    assert p[0] == 1.0 and c[0] == 0.5 and np.isnan(p[1]) and np.isnan(p[2])


def test_year_split_parity():
    fl = pd.DataFrame({"date": ["2015-06-01", "2016-07-02", "", "2020-01-01"]})
    y = tr.year_of(fl)
    assert list(y[[0, 1, 3]] % 2) == [1, 0, 0] and np.isnan(y[2])


def test_route_S_and_farthest():
    X = np.arange(40, dtype=np.float32)[None] * 500.0 + 1e5
    Y = np.full((1, 40), 2e5, np.float32)
    S = tr.route_S(sc.Const(0.7, 0.0), X, Y, np.array([40]))
    assert S[0, 3, 0] / S[0, 3, 1] == pytest.approx(1.0) and S[0, :3, 1].sum() == 0 and S[0, 3, 1] == 39
    assert tr.farthest_km(X, Y, np.array([1e5]), np.array([2e5]))[0] == pytest.approx(19.5)


def test_traffic_lock_uses_the_traffic_field_not_the_terrain_field():
    N = 300
    P = {"F": sc.Const(0.7, np.pi / 2), "T": sc.Const(0.7, 0.0), "A_T": np.full(4, 0.2), "A_n": np.full(4, 0.2), "D": 0.02, "lam": 0.0, "form": "traffic", "tg": 0.0, "a_g": 0.0}
    r = gd.walk_guide(np.zeros(N), np.zeros(N), np.full(N, 0.4), np.full(N, 200e3), np.zeros(N), np.zeros(N), P, seed=4)
    th = np.arctan2(np.diff(r["y_s"][:, 40:], axis=1), np.diff(r["x_s"][:, 40:], axis=1))
    assert np.cos(2 * th).mean() > 0.6  # aligned with the traffic axis (0), not the terrain axis (pi / 2)
    P2 = {**P, "form": "drift"}
    r2 = gd.walk_guide(np.zeros(N), np.zeros(N), np.full(N, 0.4), np.full(N, 200e3), np.zeros(N), np.zeros(N), P2, seed=4)
    th2 = np.arctan2(np.diff(r2["y_s"][:, 40:], axis=1), np.diff(r2["x_s"][:, 40:], axis=1))
    assert np.cos(2 * th2).mean() < -0.4  # the plain walker follows the terrain axis


def test_files_on_disk():
    if not (tr.folder(2.0) / "phi.npy").exists() or not (tr.OUT / "traffic.json").exists():
        pytest.skip("traffic fields or run not built, or SSD_DATA not mounted")
    R = json.loads((tr.OUT / "traffic.json").read_text())
    c = R["counts"]
    assert c["open_HM_odd_years_build"] + c["open_HM_even_years_test"] <= c["open_HM_flights_all_years"] == 16349
    k = R["kappa_T"]["s2"]["kappa_T"]
    assert all(a < b for a, b in zip(k[:-1], k[1:])) and R["params"]["n_test_routes"] == c["open_HM_even_years_test"]
    T = tr.TrafficField(2.0)
    assert np.isfinite(T.phi).sum() > 1e5 and np.nanmax(T.phi) < np.pi + 1e-6


def test_log_density_gradient_points_toward_the_density_ridge():
    n = 80
    Nn = np.zeros((n, n))
    Nn[:, 38:42] = 5.0  # a ridge of traffic along the columns 38-41 (x direction is the column)
    lr, gx, gy = tr.log_density(Nn, 2.0)
    assert gx[40, 32] > 0 and gx[40, 48] < 0  # east of the ridge column? the ridge is at x = 40: left of it the gradient points east, right of it west
    assert abs(gy[40, 40]) < 1e-9 and lr[40, 40] > lr[40, 32]


class RidgeT:
    """Traffic field with the axis along x and a density ridge on y = 0: log(rho + 1) = -(y / w)^2."""

    def __init__(self, w=3000.0):
        self.w = w

    def at(self, x, y):
        return np.zeros_like(np.asarray(x, float)), np.full(np.shape(x), 0.7)

    def lgrad(self, x, y):
        return np.zeros_like(np.asarray(y, float)), -2 * np.asarray(y, float) / self.w ** 2


def test_corridor_walker_converges_to_the_ridge_and_keeps_moving():
    T = RidgeT()
    N, y0, L = 20, 2000.0, 100e3
    P = {"F": sc.Const(0.7, 0.0), "T": T, "A_T": np.full(4, 0.3), "D": 0.0, "lam": 0.0, "u0": 0.2, "g_med": abs(T.lgrad(0, y0)[1]), "form": "corridor"}
    r = gd.walk_drift(np.zeros(N), np.full(N, y0), np.zeros(N), np.full(N, L), np.zeros(N), np.zeros(N), P, seed=2)
    y, x = r["y_s"][0], r["x_s"][0]
    assert y.min() > -0.1 * y0 and abs(y[-1]) < 0.1 * y0 and x[-1] > 0.9 * L
    r0 = gd.walk_drift(np.zeros(N), np.full(N, y0), np.zeros(N), np.full(N, L), np.zeros(N), np.zeros(N), {**P, "u0": 0.0}, seed=2)
    assert r0["y_s"][0][-1] == pytest.approx(y0, abs=1.0)
