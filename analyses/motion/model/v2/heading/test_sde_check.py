"""Tests of the heading-SDE check: the simulator reaches the von Mises order, jumps lower it, the step-0 estimator recovers a_n on fine noise-free routes."""

import numpy as np
import pytest

from analyses.motion.model.v2.heading import heading as hd
from analyses.motion.model.v2.heading import sde_check as sc


def test_terrain_order_matches_von_mises_without_jumps():
    f = sc.Const(0.7)
    _, _, TH, XF, YF, _ = sc.simulate_theta(0.0, 0.4, 0.05, f, 600, length_km=40.0, seed=3, burn_km=20.0)
    obs = np.cos(2 * (TH[:, ::40] - sc.PHI0)).mean()
    assert obs == pytest.approx(sc.vm(0.4 * 0.7 / (2 * 0.05)), abs=0.02)


def test_wind_order_matches_von_mises_without_jumps():
    _, _, TH, _, _, _ = sc.simulate_theta(0.17, 0.0, 0.06, sc.Const(0.7), 600, length_km=40.0, seed=4, burn_km=20.0)
    obs = np.cos(TH[:, ::40] - sc.THETA_W).mean()
    assert obs == pytest.approx(sc.vm(0.17 / 0.06), abs=0.02)


def test_jumps_lower_the_order():
    f = sc.Const(0.7)
    o = [np.cos(2 * (sc.simulate_theta(0.0, 0.4, 0.05, f, 400, length_km=40.0, lam=lam, seed=5, burn_km=20.0)[2][:, ::40] - sc.PHI0)).mean() for lam in (0.0, 0.1)]
    assert o[1] < o[0] - 0.02


def test_estimator_recovers_a_n_and_a_w_on_fine_noise_free_routes(monkeypatch):
    """Steps of 25 m (the 100 m minimum step of the data is lifted); a homogeneous terrain, the estimator is the step-0 one."""
    monkeypatch.setattr(hd, "MIN_STEP_M", 10.0)
    a_w, a_n, D = 0.1, 0.4, 0.03
    f = sc.Const(0.7)
    X0, Y0, TH, XF, YF, _ = sc.simulate_theta(a_w, a_n, D, f, 250, length_km=30.0, seed=6)
    routes = []
    for i in range(XF.shape[0]):
        s = np.arange(XF.shape[1]) * sc.DL_KM * 1e3
        routes.append((s, XF[i], YF[i], s / 10.0))
    e = sc.estimate(routes, f)
    assert e["adj"]["both"]["a_n"] == pytest.approx(a_n, rel=0.15)
    assert e["adj"]["both"]["a_w"] == pytest.approx(a_w, rel=0.2)
    assert e["adj"]["both"]["D"] == pytest.approx(D, rel=0.1)


def test_coarse_routes_sit_on_the_same_terrain_as_the_simulated_walkers():
    """Regression: the route start must be the position after the burn-in; on a smooth axis field the coarse order then equals the fine one."""
    f = sc.Smooth(10.0, 0.7, seed=2)
    X0, Y0, TH, XF, YF, _ = sc.simulate_theta(0.0, 0.3, 0.05, f, 150, length_km=30.0, seed=8)
    X, Y = sc.positions(TH, X0, Y0, False, np.random.default_rng(0))
    assert np.allclose(X, XF) and np.allclose(Y, YF)
    e = sc.estimate(sc.coarse_routes(X, Y, 0.0, np.random.default_rng(0)), f)
    fine = np.cos(2 * (TH - f.at(XF[:, :-1], YF[:, :-1])[0])).mean()
    assert e["cos2psi"] == pytest.approx(fine, abs=0.04)


def test_jumps_inflate_D_unless_the_estimator_keeps_away_from_them():
    """The step-0 estimator drops the steps within 1.5 km of a turn-back; with the jump arcs given it recovers D, without them D is inflated."""
    f = sc.Const(0.7)
    X0, Y0, TH, XF, YF, J = sc.simulate_theta(0.0, 0.3, 0.03, f, 200, length_km=40.0, lam=0.05, seed=9)
    rng = np.random.default_rng(0)
    X, Y = sc.positions(TH, X0, Y0, False, rng)
    with_tb = sc.estimate(sc.coarse_routes(X, Y, 0.0, rng, J), f)["adj"]["terrain"]["D"]
    without = sc.estimate(sc.coarse_routes(X, Y, 0.0, rng), f)["adj"]["terrain"]["D"]
    assert without > 2 * with_tb and with_tb < 0.03
