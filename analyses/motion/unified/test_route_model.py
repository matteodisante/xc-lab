"""Tests of route_model.py: the limits of C_delta, the exact cases of C_phi, the closed forms for a = 1 and a -> infinity."""

import numpy as np

from analyses.motion.unified import route_model as rm

U = np.array([10.0, 50.0, 100.0, 300.0, 1000.0, 3000.0, 1e4, 1e5, 1e6])


def test_c_delta_limits():
    for kappa, ell in ((0.5, 100.0), (3.0, 400.0), (50.0, 200.0)):
        c = rm.c_delta(U, kappa, ell)
        assert abs(rm.c_delta(np.array([0.0]), kappa, ell)[0] - 1.0) < 1e-10  # C(0) = 1
        assert abs(c[-1] - rm.a_squared(kappa)) < 1e-9  # C(infinity) = (I1 / I0)^2
        assert np.all(np.diff(c) < 1e-12)  # decays monotonically


def test_c_delta_small_fluctuation_limit():
    c = rm.c_delta(U, 50.0, 200.0)
    assert np.abs(c - rm.c_delta_small(U, 50.0, 200.0)).max() < 2e-3  # kappa = 50: OU limit exp(-(1/kappa)(1 - e^(-u/ell)))
    assert abs(rm.a_squared(50.0) - np.exp(-1 / 50.0)) < 5e-4


def test_c_delta_eig_equals_expm_and_nmax():
    for kappa, ell in ((0.3, 100.0), (10.0, 300.0), (50.0, 10.0)):
        assert np.abs(rm.c_delta(U, kappa, ell) - rm.c_delta(U, kappa, ell, exact_expm=True)).max() < 1e-9
    assert np.abs(rm.c_delta(U, 50.0, 200.0) - rm.c_delta(U, 50.0, 200.0, nmax=80)).max() < 1e-6  # |n| <= 40 is converged at kappa = 50


def test_m_psi_uniform_and_histogram():
    assert abs(rm.m_psi_uniform() - (np.sin(np.pi) - np.sin(2 * np.pi / 3)) / (np.pi / 3)) < 1e-12
    assert abs(rm.m_psi_uniform() + 0.827) < 1e-3
    assert abs(rm.m_psi_histogram([170, 180], [5]) - np.cos(np.radians(175))) < 1e-12


def brute(x, t, n=400001):
    """Lengths (units of L) of s in [0, 1 - x] with n crossings, on a fine grid of s, for the positions t."""
    s = np.linspace(0, 1 - x, n)
    cnt = sum(((s < tk) & (tk <= s + x)).astype(int) for tk in t)
    return np.array([np.mean(cnt == j) * (1 - x) for j in range(len(t) + 1)])


def test_crossing_lengths_against_a_grid():
    t = np.array([[0.2, 0.55, 0.9], [0.5, 0.75, -1.0]])
    for x in (0.05, 0.3, 0.45, 0.8):
        got = rm.crossing_lengths(np.array([x]), t)[:, 0, :]
        for i, ti in enumerate(t):
            tk = ti[ti >= 0]
            assert np.abs(got[i][:len(tk) + 1] - brute(x, tk)).max() < 1e-4
    assert np.allclose(rm.crossing_lengths(np.array([0.3]), t).sum(-1)[:, 0], 0.7)


def test_c_phi_without_turn_points_is_the_wander():
    u, L = np.array([100.0, 1e4, 3e4]), np.array([5e4, 1e5])
    got = rm.c_phi(u, L, np.array([0, 0]), 2.0, 0.7, -0.9, 1.0)
    assert np.abs(got - np.exp(-u[None, :] / (2.0 * L[:, None]))).max() < 1e-12


def test_c_phi_one_certain_turnback_equal_legs():
    """K = 1, p = 1, psi = 180 deg, c -> infinity: C_phi = (L - 3u) / (L - u) for u < L / 2 (the window of length u around L / 2
    holds the turn point for u of the L - u starting points), and -1 beyond L / 2."""
    L = np.array([40000.0])
    u = np.array([100.0, 5000.0, 19000.0, 21000.0, 30000.0])
    got = rm.c_phi(u, L, np.array([1]), np.inf, 1.0, -1.0, np.inf)[0]
    want = np.where(u < L[0] / 2, (L[0] - 3 * u) / (L[0] - u), -1.0)
    assert np.abs(got - want).max() < 5e-4  # linear interpolation on the grid of u / L


def test_c_phi_large_a_is_equal_legs():
    L, u = np.array([40000.0]), np.array([100.0, 5000.0, 12000.0, 19000.0, 30000.0])
    for K in (1, 2, 3):
        eq = rm.c_phi(u, L, np.array([K]), np.inf, 0.8, -0.9, np.inf)
        big = rm.c_phi(u, L, np.array([K]), np.inf, 0.8, -0.9, 1e4)
        assert np.abs(eq - big).max() < 0.02  # 1e4: the legs differ from equal by about 1%


def test_c_phi_a_one_is_independent_uniform_positions():
    """a = 1: the positions are the order statistics of K uniform points, the factors multiply: C_phi = e^(-u/(cL)) [1 - p (u/L)(1 - m)]^K."""
    L, u, c, p, m = np.array([40000.0]), np.array([100.0, 2000.0, 8000.0, 20000.0, 33000.0]), 3.0, 0.7, -0.9
    for K in (1, 2, 3):
        got = rm.c_phi(u, L, np.array([K]), c, p, m, 1.0)[0]
        want = np.exp(-u / (c * L[0])) * (1 - p * (u / L[0]) * (1 - m)) ** K
        assert np.abs(got - want).max() < 4e-3  # 2048 quasi-random draws


def test_small_a_puts_the_turn_points_at_the_ends():
    """a << 1: legs very unequal, positions near 0 and 1 (U-shaped): a window of length u << L rarely holds one, C_phi stays above equal legs'."""
    L, u = np.array([40000.0]), np.array([4000.0])
    small = rm.c_phi(u, L, np.array([3]), np.inf, 1.0, -1.0, 0.1)[0, 0]
    equal = rm.c_phi(u, L, np.array([3]), np.inf, 1.0, -1.0, np.inf)[0, 0]
    assert small > equal


def test_cohort_model_weights():
    """Two pieces of different L: the cohort model is the pair-count weighted mean."""
    u = np.array([100.0, 1000.0])
    L = np.array([30000.0, 60000.0])
    K = np.array([2, 3])
    geo = rm.geometry(u, L, K)
    w = np.array([[3.0, 3.0], [1.0, 1.0]])
    par = (5.0, 200.0, 4.0, 0.5, -0.9, 2.0)
    got = rm.cohort_model(u, par[0], par[1], par[2], par[3], par[4], par[5], geo, L, w)
    cphi = rm.c_phi(u, L, K, par[2], par[3], par[4], par[5])
    assert np.allclose(got, rm.c_delta(u, 5.0, 200.0) * (0.75 * cphi[0] + 0.25 * cphi[1]))


def test_c_phi3_pieces_equals_c_phi3_for_constant_p():
    rng = np.random.default_rng(5)
    n = 40
    L = rng.uniform(1e4, 8e4, n)
    K = rng.integers(0, 4, n)
    f0 = rng.uniform(0, 0.6, n)
    f1 = np.minimum(1.0, f0 + rng.uniform(0.0, 0.5, n))
    f1[0], f0[0] = f0[0], f0[0]  # a zero-width piece
    u = np.array([100.0, 1e3, 5e3, 2e4, 9e4])
    geo = rm.geometry3(u, L, K, f0, f1)
    for p, a in ((0.3, 1.0), (0.85, 0.3), (1.0, 5.0)):
        assert np.abs(rm.c_phi3_pieces(geo, np.full(n, p), -0.9, a) - rm.c_phi3(geo, p, -0.9, a)).max() < 1e-12
    # reuse of the stack, and one p per piece: each row equals the constant-p row of its own p
    stack = rm.c_phi3_stack(geo, 1.0)
    p = rng.uniform(0, 1, n)
    mixed = rm.c_phi3_pieces(geo, p, -0.9, 1.0, stack=stack)
    for i in (1, 7, 20):
        assert np.abs(mixed[i] - rm.c_phi3(geo, p[i], -0.9, 1.0)[i]).max() < 1e-12


def test_p_of_LF_forms():
    LF = np.array([4e4, 8e4, 1.6e5, 5e5])
    pw = rm.p_of_LF(LF, {"form": "power", "p0": 0.5, "g": 1.0})
    assert np.allclose(pw, [0.25, 0.5, 1.0, 1.0])
    assert np.allclose(rm.p_of_LF(LF, {"form": "power", "p0": 0.7, "g": 0.0}), 0.7)
    th = rm.p_of_LF(LF, {"form": "threshold", "p_hi": 0.9, "L_star": 8e4})
    assert np.allclose(th, [0, 0.9, 0.9, 0.9])
