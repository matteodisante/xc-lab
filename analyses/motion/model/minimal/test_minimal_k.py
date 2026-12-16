"""Unit checks of the round-2 simulator `minimal_k.kmc2`: stationary wiggle, constant course, turn-back flips of the course, wind drift, loiter after the arrival (position fixed, lasts T),
home phase ends at rho * d_max, end_at_home truncates. Skipped when the clock tables (SSD_DATA) are absent."""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pytest

from analyses.motion.model.minimal import minimal as mm
from analyses.motion.model.minimal import minimal_k as mk

pytestmark = pytest.mark.skipif(not mm.CLOCK.exists(), reason="clock tables (SSD_DATA) not mounted")
Q = None


def run(seed=1, T=6000.0, vg=10.0, vb=10.0, kappa=4.0, ld=1.0, lam=0.0, phi0=0.0, t_turn=-1.0, rho=1.0, wx=0.0, wy=0.0, end=False):
    global Q
    if Q is None:
        Q = mm.clock_tables()["LL"]
    return mk.kmc2(seed, T, vg, vb, kappa, ld, lam, phi0, Q[0], Q[1], t_turn, rho, wx, wy, end)


def test_wiggle_is_bounded_and_course_constant():
    """Without turn-backs the heading stays around phi0: mean cosine = I1(kappa) / I0(kappa), and the track goes along phi0."""
    from scipy import special

    kappa = 3.0
    cs = []
    for seed in range(1, 41):
        x, y, g, n, _ = run(seed=seed, kappa=kappa, ld=0.5, phi0=0.7)
        ang = np.arctan2(np.diff(y), np.diff(x))
        cs.append(np.cos(ang[g[1:]] - 0.7).mean())
        assert abs(((np.arctan2(y[n], x[n]) - 0.7 + np.pi) % (2 * np.pi)) - np.pi) < 1.2  # no drift of the course
    assert abs(np.mean(cs) - special.ive(1, kappa) / special.ive(0, kappa)) < 0.03


def test_turnback_flips_course():
    """With turn-backs the course flips by pi at rate lambda per km of glide: flips counted from the cosine of the smoothed heading with phi0."""
    lam, v = 0.05, 10.0
    flips, km = 0, 0.0
    for seed in range(1, 21):
        x, y, g, n, _ = run(seed=seed, kappa=40.0, ld=0.2, lam=lam, T=8000.0)
        s = np.sign(np.cos(np.arctan2(np.diff(y), np.diff(x))))
        flips += int((np.diff(s) != 0).sum())
        km += g[1:n + 1].sum() * v / 1000.0
    assert abs(flips / km - lam) / lam < 0.2


def test_wind_drift():
    x, y, g, n, _ = run(vg=0.0, vb=0.0, wx=1.5, wy=-0.5)
    assert np.allclose(x[n], 1.5 * n) and np.allclose(y[n], -0.5 * n)


def test_home_arrival_and_loiter():
    """Home from t_turn: arrives at distance <= rho * d_max, then the position stays fixed until T (no drift) and the flight lasts T; the first arrival second is returned."""
    x, y, g, n, n_arr = run(kappa=60.0, ld=1.0, t_turn=2500.0, rho=0.3, T=20000.0, wx=0.1, wy=0.0)
    assert n == 20000 and n_arr < 20000 and n_arr > 2500
    d = np.hypot(x, y)
    assert d[n_arr] <= 0.3 * d[:n_arr + 1].max() + 1e-9 and d[n_arr - 1] > 0.3 * d[:n_arr].max()
    assert np.all(x[n_arr:] == x[n_arr]) and np.all(y[n_arr:] == y[n_arr])


def test_end_at_home_truncates():
    x, y, g, n, n_arr = run(kappa=60.0, ld=1.0, t_turn=2500.0, rho=0.3, T=20000.0, end=True)
    assert n == n_arr < 20000


def test_never_arrives_without_home():
    x, y, g, n, n_arr = run()
    assert n == 6000 and n_arr == 6001


def test_beta_draw_excludes_the_flight():
    pools = {(0, -1): (np.array([1, 2, 3]), np.array([0.1, 0.2, 0.3])), **{(0, c): (np.zeros(0, int), np.zeros(0)) for c in range(4)}}
    for fid in (1, 2, 3):
        assert mk.draw_beta(pools, 0, 0, True, fid) != {1: 0.1, 2: 0.2, 3: 0.3}[fid]


def run3(seed=1, T=12000.0, rho=0.2, u_h=3.0, lam=0.0, lam_ret=0.0, wx=0.0, wy=0.0):
    from analyses.motion.model.minimal import minimal_r3 as m3

    qg, qb = mm.clock_tables()["LL"]
    return m3.kmc3(seed, T, 10.0, 3.0, 40.0, 1.0, lam, lam_ret, 0.0, qg, qb, rho, u_h, wx, wy)


def test_r3_turn_rule_arrival_and_loiter():
    """rho < 0.8: the flight turns at the first second with d (1 - rho) >= u_h (T - t), arrives at d <= rho * d_max, then loiters until T."""
    x, y, g, t_home, n_arr = run3()
    d = np.hypot(x, y)
    assert t_home > 0
    assert d[t_home - 1] * 0.8 >= 3.0 * (12000 - t_home) - 1e-6 and d[t_home - 2] * 0.8 < 3.0 * (12000 - t_home + 1)
    assert n_arr > t_home and n_arr <= 12000
    assert d[n_arr] <= 0.2 * d[:n_arr + 1].max() + 1e-9
    assert np.all(x[n_arr:] == x[n_arr]) and len(x) == 12001


def test_r3_open_draw_has_no_home():
    x, y, g, t_home, n_arr = run3(rho=0.9)
    assert t_home == -1 and n_arr == 12001


def run4(seed=1, T=12000.0, rho=0.2, u_h=3.0, loiter=False, kappa=40.0, wx=0.0, wy=0.0):
    from analyses.motion.model.minimal import minimal_r5 as m5

    qg, qb = mm.clock_tables()["LL"]
    return m5.kmc4(seed, T, 10.0, 3.0, kappa, 1.25, 0.0, 0.0, qg, qb, rho, u_h, wx, wy, loiter)


def test_k4_home_leg_speed_and_arrival():
    """K4 home leg: after the turn every step is exactly u_h toward the take-off, the flight ends at the arrival (d <= rho * d_max), near T."""
    x, y, g, t_home, n_arr, n = run4(wx=0.3, wy=0.1)
    d = np.hypot(x, y)
    assert t_home > 0 and n == n_arr and n < 12001
    steps = np.hypot(np.diff(x[t_home - 1:n + 1]), np.diff(y[t_home - 1:n + 1]))
    assert np.allclose(steps[:-1], 3.0, atol=1e-9)  # the last step may be shorter only at the take-off
    assert d[n] <= 0.2 * d[:n + 1].max() + 3.0
    assert abs(n - 12000) < 0.1 * 12000  # arrival close to T by the turn rule
    assert g[t_home:n + 1].all()


def test_k4_loiter_mode_and_break_aims_home():
    """Loiter mode: lasts T, position fixed after the arrival; a break after the turn heads to the take-off."""
    x, y, g, t_home, n_arr, n = run4(loiter=True, T=20000.0)
    assert n == 20000 and n_arr < 20000 and np.all(x[n_arr:] == x[n_arr])
    d = np.hypot(x, y)
    br = np.flatnonzero(~g[t_home + 1:n_arr]) + t_home + 1
    br = br[(br > t_home + 2) & (br < n_arr)]
    assert len(br) > 0 and np.all(d[br] < d[br - 1] + 1e-9)


def test_k4_open_draw_no_home():
    x, y, g, t_home, n_arr, n = run4(rho=0.95)
    assert t_home == -1 and n == 12000
