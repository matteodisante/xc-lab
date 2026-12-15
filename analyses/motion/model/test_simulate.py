"""Tests of simulate.py: each ingredient against its closed form on a few hundred flights."""

import numpy as np
import pytest
from scipy.stats import spearmanr

from analyses.motion.model import simulate as sm

NOWIND = (np.zeros(1), np.zeros(1), 0, 0.0, 0.0, 0.0)  # w_wx, w_wy, w_k0, shift, fb_x, fb_y


def params(**kw):
    P = np.zeros(16)
    P[[sm.V_F, sm.V_S, sm.T_F, sm.T_S, sm.KAPPA, sm.ELL_D, sm.ELL_PHI, sm.EPS, sm.TAIL, sm.X_END, sm.S_END, sm.TAIL_P, sm.RHO_COP, sm.T_H, sm.VBAR, sm.F_M]] = \
        [10.0, 2.0, 200.0, 200.0, 50.0, 300.0, 1e18, 1e-9, 0.0, 1e6, 1e-9, 1e5, 0.0, -1.0, 10.0, 0.5]
    for k, v in kw.items():
        P[getattr(sm, k.upper())] = v
    return P


def expo_table(lam, n=400):
    x = np.linspace(0.0, 40 * lam, n)
    return x, np.exp(-x / lam)


def run(seed, P, flags, T=8000, t_dep=300, table=None, wind=NOWIND):
    legx, legS = table if table is not None else expo_table(1e4)
    f = np.zeros(6, np.bool_)
    for k in flags:
        f[getattr(sm, k.upper())] = True
    return sm.simulate(seed, T, t_dep, P, f, legx, legS, *wind)


def test_m0_is_ballistic_after_a_straight_stub():
    x, y, g, n = run(1, params(), ())
    assert n == 8000 and np.hypot(x[300], y[300]) == pytest.approx(3000.0)
    assert np.hypot(x[-1], y[-1]) == pytest.approx(3000.0 + 10.0 * 7700, rel=1e-9)
    assert g.all()


def test_constant_wind_adds_its_drift():
    P = params()
    w = (np.array([2.0]), np.array([-1.0]), 0, 0.0, 0.0, 0.0)
    x, y, _, _ = run(2, P, ("wind",), T=3000, wind=w)  # one window: file clock 0-3600 s
    x0, y0, _, _ = run(2, P, (), T=3000)
    assert x[-1] - x0[-1] == pytest.approx(2.0 * 2700) and y[-1] - y0[-1] == pytest.approx(-1.0 * 2700)


def test_window_index_uses_the_file_clock_and_the_fallback():
    P = params()
    w = (np.array([1.0, np.nan]), np.array([0.0, np.nan]), 0, 3000.0, 0.0, 5.0)  # window 0 until file clock 3600 (t = 600: step 600 already takes the fallback), then the fallback (0, 5)
    x, y, _, _ = run(3, P, ("wind",), T=1600, t_dep=100, wind=w)
    x0, y0, _, _ = run(3, P, (), T=1600, t_dep=100)
    assert x[599] - x0[599] == pytest.approx(499.0) and y[599] - y0[599] == pytest.approx(0.0)
    assert y[1600] - y0[1600] == pytest.approx(5.0 * 1001)


def test_clock_time_share_and_speeds():
    P = params(t_f=300.0, t_s=100.0, f_m=0.75)
    sh = np.mean([run(s, P, ("clock",), T=20000)[2].mean() for s in range(40)])
    assert sh == pytest.approx(0.75, abs=0.03)


def test_poisson_reversals_give_exponential_memory():
    """psi = pi, no detours: C(u) = exp(-2 u / lambda) (G of Poisson places with f = -1)."""
    lam, v = 10e3, 10.0
    P = params(vbar=v)
    c = []
    for s in range(300):
        x, y, _, n = run(s, P, ("rev",), T=6000, t_dep=100, table=expo_table(lam))
        vx, vy = np.diff(x[200:]), np.diff(y[200:])
        h = np.arctan2(vy, vx)
        c.append(np.mean(np.cos(h[:-500] - h[500:])))  # u = 5 km
    assert np.mean(c) == pytest.approx(np.exp(-2 * 5e3 / lam), abs=0.03)


def test_leg_lengths_follow_the_table_and_the_tail():
    P = params(tail=0.0, x_end=20e3, s_end=0.1, tail_p=5e3)
    x = np.linspace(0, 20e3, 50)
    S = np.exp(-x / 8700.0)  # S(20 km) = 0.1
    rng = np.random.default_rng(0)
    L = np.array([sm.draw_leg(u, x, S, P) for u in rng.uniform(size=20000)])
    assert (L > 20e3).mean() == pytest.approx(0.1, abs=0.01)  # the share beyond the table is S_end
    assert np.median(L) == pytest.approx(8700 * np.log(2), rel=0.03)
    assert np.mean(L[L > 20e3] - 20e3) == pytest.approx(5e3, rel=0.1)  # exponential tail scale
    P2 = params(tail=1.0, x_end=20e3, s_end=0.1, tail_p=1.5)
    L2 = np.array([sm.draw_leg(u, x, S, P2) for u in rng.uniform(size=20000)])
    assert (L2 > 40e3).mean() == pytest.approx(0.1 * 2 ** -1.5, abs=0.006)  # power law: S(x) = S_end (x / x_end)^-beta


def test_paired_legs_have_the_requested_rank_correlation():
    """Gaussian copula on the survival: rho = 2 sin(pi r / 6) gives a Spearman correlation r between consecutive legs (psi = pi, no detours, constant speed)."""
    r = -0.31
    P = params(vbar=10.0, rho_cop=2 * np.sin(np.pi * r / 6))
    legs = []
    for s in range(40):
        x, y, _, n = run(s, P, ("rev", "paired"), T=60000, t_dep=100, table=expo_table(5e3))
        vx, vy = np.diff(x[100:n]), np.diff(y[100:n])
        flip = np.flatnonzero((vx[1:] * vx[:-1] + vy[1:] * vy[:-1]) < 0) + 1
        legs.append(np.diff(flip) * 10.0)
    a = np.concatenate([l[:-1] for l in legs])
    b = np.concatenate([l[1:] for l in legs])
    assert spearmanr(a, b)[0] == pytest.approx(r, abs=0.05)
    P0 = params(vbar=10.0)
    legs0 = []
    for s in range(40):
        x, y, _, n = run(s, P0, ("rev",), T=60000, t_dep=100, table=expo_table(5e3))
        vx, vy = np.diff(x[100:n]), np.diff(y[100:n])
        flip = np.flatnonzero((vx[1:] * vx[:-1] + vy[1:] * vy[:-1]) < 0) + 1
        legs0.append(np.diff(flip) * 10.0)
    assert abs(spearmanr(np.concatenate([l[:-1] for l in legs0]), np.concatenate([l[1:] for l in legs0]))[0]) < 0.05  # i.i.d. legs: no correlation


def test_homing_lands_at_the_take_off():
    P = params(t_h=2000.0)
    for s in range(10):
        x, y, _, n = run(s, P, ("home", "bend"), T=20000, t_dep=300)
        assert n < 20000 and np.hypot(x[n], y[n]) < 1100.0


def test_detours_have_the_von_mises_mean_cosine():
    """Stationary detour: <cos delta> = I1(kappa) / I0(kappa); measured on the heading of a constant-speed flight."""
    from scipy.special import i0, i1
    P = params(kappa=4.0, ell_d=300.0, vbar=10.0)
    c = []
    for s in range(60):
        x, y, _, n = run(s, P, ("bend",), T=30000, t_dep=100)
        h = np.arctan2(np.diff(y[200:n]), np.diff(x[200:n]))
        c.append(np.cos(h - np.angle(np.exp(1j * h).mean())).mean())
    assert np.mean(c) == pytest.approx(i1(4.0) / i0(4.0), abs=0.03)


# ------------------------------------------------------------------------------------------------------------ simulate_c: downwind bias, hazard multiplier, break jumps
NOTAB = np.full((1, 1), np.nan)


def run_c(seed, P, flags, T=6000, t_dep=300, wind=(np.zeros(1), np.zeros(1), 0, 0.0, 1.0, 0.0), jtab=NOTAB, phi0=np.nan):
    legx, legS = expo_table(1e4)
    f = np.zeros(6, np.bool_)
    for k in flags:
        f[getattr(sm, k.upper())] = True
    return sm.simulate_c(seed, T, t_dep, P, f, legx, legS, *wind, phi0, NOTAB, jtab)


def test_simulate_c_without_extras_is_simulate_dur():
    P = params(ell_phi=2e6)
    f = np.zeros(6, np.bool_)
    f[[sm.BEND, sm.REV, sm.CLOCK]] = True
    legx, legS = expo_table(1e4)
    a = sm.simulate_dur(5, 4000, 300, P, f, legx, legS, *NOWIND, np.nan, NOTAB)
    b = sm.simulate_c(5, 4000, 300, np.r_[P, np.zeros(5)], f, legx, legS, *NOWIND, np.nan, NOTAB, NOTAB)
    assert all(np.array_equal(u, v) for u, v in zip(a, b))


def test_downwind_bias_aligns_the_course_without_drifting_it():
    # no WIND flag: the wind gives the direction only; fallback wind to the east (1, 0)
    P = np.r_[params(ell_phi=1e18), np.zeros(5)]
    P[sm.L_W] = 500.0
    cos = []
    for s in range(30):
        x, y, g, n = run_c(s, P, (), phi0=np.pi - 1.0)  # starts nearly upwind (exactly upwind is the unstable fixed point)
        cos.append(x[n] / np.hypot(x[n], y[n]))
    assert np.mean(cos) > 0.95  # relaxed to the downwind direction within a few l_w
    # with l_w off the course stays
    P[sm.L_W] = 0.0
    x, y, g, n = run_c(1, P, (), phi0=np.pi - 1.0)
    assert np.cos(np.arctan2(y[n], x[n]) - (np.pi - 1.0)) == pytest.approx(1.0)  # keeps its course
    # the bias moves the course only: with the course already downwind (phi0 = 0) the track is a straight line to the east, with no extra drift
    P[sm.L_W] = 500.0
    x, y, g, n = run_c(1, P, (), phi0=0.0)
    assert abs(y[n]) < 1e-6 * abs(x[n])


def test_hazard_multiplier_shortens_the_legs():
    P = np.r_[params(), np.zeros(5)]
    d = {}
    for h in (1.0, 4.0):
        P[sm.HAZ] = h
        e = []
        for s in range(60):
            x, y, g, n = run_c(s, P, ("rev",), T=6000)
            e.append(np.hypot(x[n], y[n]))
        d[h] = np.mean(e)
    assert d[4.0] < 0.6 * d[1.0]  # four times the reversal rate: a much smaller net displacement


def test_break_jumps_reset_or_continue():
    P = np.r_[params(t_f=300.0, t_s=300.0, f_m=0.5, ell_phi=1e18), np.zeros(5)]
    P[sm.JUMP_MIN_S] = 60.0
    jt = np.full((1, 11), np.pi / 2)
    for reset in (1.0, 0.0):
        P[sm.JUMP_RESET] = reset
        x, y, g, n = run_c(3, P, ("clock",), T=5000, wind=(np.zeros(1), np.zeros(1), 0, 0.0, 0.0, 0.0), jtab=jt, phi0=0.0)
        head = np.arctan2(np.diff(y[:n + 1]), np.diff(x[:n + 1]))
        gl = g[1:n + 1]
        # the stub (to t_dep = 300 s) is a glide at the initial course 0; later steps: glide heading is 0 (reset) or grows by pi/2 at every long break (continue)
        runs = np.flatnonzero(np.diff(np.r_[1, gl.astype(int), 1]) != 0)
        segs = [(a, b) for a, b in zip(runs[:-1], runs[1:])]
        gh = [(a, b, np.angle(np.exp(1j * head[a:b]).mean()), gl[a]) for a, b in segs if b > 301]
        glide_h = [h for a, b, h, isg in gh if isg]
        break_h = [(b - a, h) for a, b, h, isg in gh if not isg and a > 301]  # the break that may start the clock at the departure is not a jump
        assert len(glide_h) >= 3
        if reset > 0.5:
            assert np.allclose(np.abs(np.angle(np.exp(1j * np.array(glide_h)))), 0.0, atol=1e-6)
            assert all(abs(abs(h) - np.pi / 2) < 1e-6 for dur, h in break_h if dur >= 61)
        else:
            assert any(abs(h) > 0.5 for h in glide_h[1:])  # the course has moved away from 0 after some break
