import numpy as np

from analyses.motion.unified import toy_theory as tt


def test_ornstein_furth_M_closed_form():
    s_grid, m, _ = tt.m_and_i(tt.c_exp, s_max=60.0)
    for x in (0.05, 0.3, 1.0, 5.0, 40.0):
        k = int(round(x / (s_grid[1] - s_grid[0])))
        assert abs(m[k] / (2 * (x - 1 + np.exp(-x))) - 1) < 2e-3


def test_ornstein_furth_alpha_limits_and_numeric():
    s = np.array([0.01, 0.1, 1.0, 10.0, 100.0])
    num = tt.alpha_star(tt.c_exp, s)
    assert np.allclose(num, tt.alpha_ornstein_furth(s), atol=2e-3)
    assert tt.alpha_ornstein_furth(1e-3) > 0.999 and abs(tt.alpha_ornstein_furth(1e4) - 0.5) < 1e-3


def test_regular_legs_first_leg_is_linear():
    u = np.linspace(0, 1, 50, endpoint=False)
    assert np.allclose(tt.c_regular(u), 1 - (1 - tt.F_TURN) * u)
    assert np.isclose(tt.c_regular(1.0), tt.F_TURN) and np.isclose(tt.c_regular(2.0), tt.F_TURN**2)


def test_poisson_positive_and_decays():
    u = np.linspace(0, 20, 400)
    c = tt.c_poisson(u)
    assert np.all(c > 0) and c[0] == 1 and np.isclose(tt.c_poisson(1.0), np.exp(-(1 - tt.F_TURN)))


def test_one_turn_point_endpoints():
    assert tt.c_one(0.0) == 1 and np.isclose(tt.c_one(tt.L_FLIGHT), tt.F_TURN)


def test_poisson_stays_above_half_regular_falls_below():
    s = np.logspace(-2, 2, 200)
    assert np.all(tt.alpha_star(tt.c_poisson, s) >= 0.5 - 1e-3)
    s13 = np.linspace(1.0, 3.0, 41)
    assert tt.alpha_star(tt.c_regular, s13).min() < 0.5
