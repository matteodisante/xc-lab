"""Unit checks of the simulator of minimal.py: ballistic glide MSD, break speed, circle-free breaks, turn-back rate, diffusion, home phase reaches rho * dmax, wind drift, downwind bias.
Skipped when the clock tables (SSD_DATA) are absent."""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pytest

from analyses.motion.model.minimal import minimal as mm

pytestmark = pytest.mark.skipif(not mm.CLOCK.exists(), reason="clock tables (SSD_DATA) not mounted")
Q = None


def tables():
    global Q
    if Q is None:
        Q = mm.clock_tables()["LL"]
    return Q


def run(seed=1, T=6000.0, vg=10.0, vb=2.0, D=0.0, lam=0.0, lb=0.0, t_turn=-1.0, rho=1.0, wx=0.0, wy=0.0):
    qg, qb = tables()
    return mm.kmc(seed, T, vg, vb, D, lam, lb, qg, qb, t_turn, rho, wx, wy)


def test_ballistic_glide_msd():
    """D = 0, lambda = 0, break speed = glide speed: a straight line at that speed, MSD(t) = (v t)^2."""
    x, y, g, n = run(vg=7.0, vb=7.0)
    assert n == 6000
    t = np.arange(n + 1)
    assert np.allclose(np.hypot(x, y), 7.0 * t, rtol=1e-9, atol=1e-6)


def test_break_net_speed_and_clock():
    """Straight motion: the step is v_g in glides and v_b in breaks, and both states occur; the first second is a glide."""
    x, y, g, n = run(vg=9.0, vb=2.0)
    step = np.hypot(np.diff(x), np.diff(y))
    assert g[1]
    assert (~g).any() and g.any()
    assert np.allclose(step[g[1:]], 9.0) and np.allclose(step[~g[1:]], 2.0)


def test_no_circling_heading_constant_across_breaks():
    """With D = 0 and no turn-back the heading never changes: the track is one straight line."""
    x, y, g, n = run(vg=9.0, vb=2.0)
    ang = np.arctan2(np.diff(y), np.diff(x))
    assert np.ptp(np.unwrap(ang)) < 1e-9


def test_rotational_diffusion():
    """Heading variance after an arc length s of glides = 2 D s (glides only, vb = vg, so every step is a glide step of ds = v / 1000 km)... measured on glide steps of many flights."""
    D, v = 0.2, 10.0
    dth = []
    for seed in range(1, 41):
        x, y, g, n = run(seed=seed, T=4000.0, vg=v, vb=v, D=D)
        ang = np.unwrap(np.arctan2(np.diff(y), np.diff(x)))
        d = np.diff(ang)[g[2:] & g[1:-1]]
        dth.append(d)
    d = np.concatenate(dth)
    assert abs(d.var() - 2 * D * v / 1000.0) / (2 * D * v / 1000.0) < 0.08


def test_turnback_rate():
    """Turn-backs flip the heading by pi at the rate lambda per km of glide: count of flips in ~600 km of glide track."""
    lam, v = 0.05, 10.0
    flips, km = 0, 0.0
    for seed in range(1, 21):
        x, y, g, n = run(seed=seed, T=8000.0, vg=v, vb=v, lam=lam)
        ang = np.arctan2(np.diff(y), np.diff(x))
        d = np.abs((np.diff(ang) + np.pi) % (2 * np.pi) - np.pi)
        flips += int((d > 3.0).sum())
        km += g[1:n + 1].sum() * v / 1000.0  # turn-backs happen in glides only
    assert abs(flips / km - lam) / lam < 0.15


def test_home_phase_reaches_rho_dmax():
    """With a home phase the flight ends when its distance falls to rho * d_max: at the end d <= rho * dmax_so_far, just before it d > rho * dmax."""
    rho = 0.3
    x, y, g, n = run(vg=10.0, vb=5.0, D=0.02, t_turn=2500.0, rho=rho, T=20000.0)
    assert n < 20000
    d = np.hypot(x[:n + 1], y[:n + 1])
    assert d[n] <= rho * d[:n + 1].max() + 1e-9
    assert d[n - 1] > rho * d[:n].max()
    assert n > 2500


def test_home_not_reached_ends_at_T():
    """rho = 0 and no wind noise would need distance 0: a flight that cannot get there ends at T (here T is right after the turn)."""
    x, y, g, n = run(vg=10.0, vb=5.0, t_turn=5990.0, rho=0.0, T=6000.0)
    assert n == 6000


def test_wind_drift():
    """A constant drift (wx, wy) with no motion of its own adds (wx t, wy t) to the position."""
    x, y, g, n = run(vg=0.0, vb=0.0, wx=1.5, wy=-0.5)
    assert np.allclose(x[n], 1.5 * n) and np.allclose(y[n], -0.5 * n)


def test_downwind_bias_mean_cosine():
    """The stationary mean cosine of the glide heading with the wind direction is I1(kappa)/I0(kappa) = m, kappa = 1 / (D l_b)."""
    m = 0.5
    kap = mm.kappa_of(m)
    D = 0.1
    lb = 1.0 / (D * kap)
    cs = []
    for seed in range(1, 31):
        x, y, g, n = run(seed=seed, T=6000.0, vg=10.0, vb=10.0, D=D, lb=lb, wx=0.0, wy=1.0 * 1e-9)
        ang = np.arctan2(np.diff(y), np.diff(x))
        cs.append(np.sin(ang[g[1:]]).mean())  # the wind points along +y
    assert abs(np.mean(cs) - m) < 0.05


def test_kappa_of():
    from scipy import special

    for m in (0.17, 0.4, 0.69):
        k = mm.kappa_of(m)
        assert abs(special.ive(1, k) / special.ive(0, k) - m) < 1e-9
