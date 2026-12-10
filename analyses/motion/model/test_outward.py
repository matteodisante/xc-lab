"""Tests of the ground-frame inputs: the outward part of a flight (`outward.py`), the true leg table and the hazard update (`inputs_ground.py`, `calibrate_ground.py`), on synthetic routes with known answers."""

import numpy as np
import pytest

from analyses.motion.model import calibrate_ground as cg
from analyses.motion.model import inputs_ground as ig
from analyses.motion.model import outward as ou
from analyses.motion.model import simulate as sm
from analyses.motion.paper import referee_tails as rtl
from analyses.motion.unified import turnbacks as tb


def polyline(waypoints_km, step_m=500.0):
    """Coarse route along the segments between waypoints (km, (x, y)) with a point every step_m."""
    pts = [np.array(waypoints_km[0], float) * 1e3]
    for a, b in zip(waypoints_km[:-1], waypoints_km[1:]):
        a, b = np.array(a, float) * 1e3, np.array(b, float) * 1e3
        n = max(int(round(np.hypot(*(b - a)) / step_m)), 1)
        pts += [a + (b - a) * j / n for j in range(1, n + 1)]
    p = np.array(pts)
    return tb.arc(p[:, 0], p[:, 1]), p[:, 0], p[:, 1]


def features(waypoints_km, s_dep_km=3.0):
    cs, cx, cy = polyline(waypoints_km)
    s_tb, ang, _ = tb.turnbacks(cx, cy)
    return ou.outward_features(cs, cx, cy, s_tb, ang, s_dep_km * 1e3), s_tb


def test_far_index_is_the_farthest_point_from_the_takeoff():
    assert ou.far_index(np.array([0.0, 5, 9, 4]), np.array([0.0, 0, 0, 0])) == 2


def test_way_home_cos_is_one_straight_home_and_zero_sideways():
    s, x, y = polyline([(0, 0), (30, 0), (0, 0)])
    k = ou.far_index(x, y)
    a, w = ou.way_home_cos(x, y, k)
    assert w > 20e3 and a / w == pytest.approx(1.0, abs=1e-6)
    s, x, y = polyline([(0, 0), (30, 0), (30, 30)])  # the way after the farthest point goes sideways
    a, w = ou.way_home_cos(x, y, 60)
    assert abs(a / w) < 0.5  # sideways, then away: never toward the take-off


def test_way_home_ignores_the_steps_near_the_takeoff():
    s, x, y = polyline([(0, 0), (30, 0), (1, 0)])
    k = ou.far_index(x, y)
    a, w = ou.way_home_cos(x, y, k)
    assert w == pytest.approx((30e3 - 3e3 - 250), abs=600)  # steps beyond 3 km of the take-off only


def test_outward_part_stops_at_the_farthest_point_and_drops_the_turn_at_it():
    f, s_tb = features([(0, 0), (30, 0), (0, 0)])
    assert f["L_out"] == pytest.approx(27e3)  # 30 km out, departure at 3 km
    assert len(s_tb) == 1  # the detector sees the turn at the farthest point ...
    assert len(f["tb_rel"]) == 0  # ... and the outward part does not count it as a reversal of the walk
    assert f["home"][0] / f["home"][1] == pytest.approx(1.0, abs=1e-6)


def test_outward_reversals_are_counted_and_the_last_leg_is_censored():
    f, s_tb = features([(0, 0), (15, 0), (8, 0), (30, 0), (0, 0)])
    assert len(f["tb_rel"]) == 2
    assert f["tb_rel"] == pytest.approx([15e3 - 3e3, 22e3 - 3e3], abs=1.5e3)
    e, c = ou.leg_hist(f["L_out"], f["tb_rel"])
    assert e.sum() == 2 and c.sum() == 1  # departure -> tb, tb -> tb are events (the first leg ends at the first tb); the last leg is censored
    assert e.sum() + c.sum() == len(f["tb_rel"]) + 1


def test_no_outward_part_when_the_farthest_point_is_before_the_departure():
    cs, cx, cy = polyline([(0, 0), (2, 0), (0, 0)])
    s_tb, ang, _ = tb.turnbacks(cx, cy)
    assert ou.outward_features(cs, cx, cy, s_tb, ang, 3e3) is None


def test_sim_route_of_a_ballistic_track_has_no_turnback_and_the_right_length():
    t_dep, n, v = 600.0, 3000, 10.0
    x, y = v * np.arange(n + 1.0), np.zeros(n + 1)
    cs, cx, cy, s_tb, ang, s_dep = ou.sim_route(x, y, n, t_dep)
    f = ou.outward_features(cs, cx, cy, s_tb, ang, s_dep)
    assert len(s_tb) == 0 and s_dep == pytest.approx(v * t_dep, abs=600)
    assert f["L_out"] == pytest.approx(v * (n - t_dep), abs=600)


# ------------------------------------------------------------------------------------------------------------ true table and hazard
def test_true_table_with_ratio_one_is_the_data_survival_and_ratio_scales_the_hazard():
    x = rtl.EDGES_KM[1:]
    S = np.exp(-x / 80.0)
    k = 25
    t1x, t1S, ell = ig.true_table(S, np.ones(len(S)), k)
    assert t1S[1:] == pytest.approx(S[:k + 1], rel=1e-9) and t1x[1:] == pytest.approx(x[:k + 1] * 1e3)
    assert ell == pytest.approx(80e3, rel=0.05)
    t2x, t2S, ell2 = ig.true_table(S, 0.5 * np.ones(len(S)), k)
    assert t2S[1:] == pytest.approx(S[:k + 1] ** 0.5, rel=1e-9) and ell2 == pytest.approx(160e3, rel=0.05)


def test_hazard_update_is_the_identity_when_the_detected_hazards_agree_and_scales_when_not():
    nb = ou.NB
    E, C = np.full(nb, 40.0), np.full(nb, 5.0)
    r = cg.hazard_update(E, C, E.copy(), C.copy(), 20, np.ones(nb))
    assert r == pytest.approx(np.ones(nb))
    r = cg.hazard_update(E, C, 2 * E, 2 * C, 20, np.ones(nb))  # the model detects at twice the data hazard (same at risk, twice the events: same hazard)
    assert r[:21] == pytest.approx(np.ones(21), abs=1e-6)
    r = cg.hazard_update(2 * E, C, E, C, 20, np.ones(nb), damp=1.0)  # data hazard about twice the model's: ratio about 2
    hd, hm = cg.hazards(2 * E, C)[0][3:6], cg.hazards(E, C)[0][3:6]
    assert r[3] == pytest.approx(-np.log1p(-hd).sum() / -np.log1p(-hm).sum(), rel=1e-9) and r[3] > 1.0 and r[25:] == pytest.approx(np.ones(nb - 25))


# ------------------------------------------------------------------------------------------------------------ the simulator read by the outward code
def test_detected_outward_rate_of_the_simulator_matches_the_true_hazard_without_wobble():
    ell = 60e3  # exponential legs, mean 60 km
    legx = np.r_[0.0, rtl.EDGES_KM[1:] * 1e3]
    legS = np.exp(-legx / ell)
    P = np.zeros(17)
    P[sm.V_F] = P[sm.V_S] = P[sm.VBAR] = 10.0
    P[sm.F_M], P[sm.T_F], P[sm.T_S] = 1.0, 1000.0, 100.0
    P[sm.KAPPA], P[sm.ELL_D], P[sm.ELL_PHI], P[sm.EPS], P[sm.T_H] = 1e4, 3000.0, 1e18, 0.1, -1.0
    P[sm.X_END], P[sm.S_END], P[sm.TAIL], P[sm.TAIL_P] = legx[-1], legS[-1], 0.0, ell
    n_tb, km, n_all, km_all = 0, 0.0, 0, 0.0
    flags = cg.FLAGS_OUT.copy()
    flags[sm.CLOCK] = False
    for fid in range(40):
        x, y, _, n = sm.simulate(1000 + fid, 40000.0, 300.0, P, flags, legx, legS, np.zeros(1), np.zeros(1), 0, 0.0, 0.0, 0.0)
        cs, cx, cy, tbs, tba, s_dep = ou.sim_route(x, y, n, 300.0)
        f = ou.outward_features(cs, cx, cy, tbs, tba, s_dep)
        n_all, km_all = n_all + int((tbs >= s_dep).sum()), km_all + (cs[-1] - s_dep) / 1e3
        if f is not None:
            n_tb, km = n_tb + len(f["tb_rel"]), km + f["L_out"] / 1e3
    assert 100 * n_all / km_all == pytest.approx(100e3 / ell, rel=0.2)  # the whole route: detected per 100 km = 1 / mean leg, up to the detector's merging
    assert 0.5 * 100e3 / ell < 100 * n_tb / km < 100e3 / ell  # the outward part ends at the farthest point, which a long leg tends to reach: fewer reversals per km than the walk has
