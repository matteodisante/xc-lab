"""Tests of telegraph.py: closed-form MSD against a numerical integral of C_v, ballistic and diffusive limits, D_S against a simulated two-speed clock,
the angular integrals (identities, quadrature, an SDE simulation, the small-fluctuation limit), and the numbers of the output json."""

import json

import numpy as np
import pytest

from analyses.motion.unified import route_model as rm
from analyses.motion.unified import telegraph as tg

PAR = dict(pop="x", L=5e4, kappa=4.0, kappa0=4.0, b=0.0, lref=4e4, ell_d=300.0, c=1.0, ell0=1e4, ell_phi=6e4, T_f=240.0, T_s=310.0, var_f=240.0 ** 2,
           var_s=310.0 ** 2, v_f=12.0, v_s=4.0, f_m=240.0 / 550.0, f_m_fit=240.0 / 550.0, v_bar_fit=0.0, D_S_fit=None)
D = tg.derived(PAR)


def test_derived_formulas():
    fm = 240.0 / 550.0
    assert abs(D["v_bar"] - (fm * 12 + (1 - fm) * 4)) < 1e-12
    assert abs(D["sigma_V2"] - fm * (1 - fm) * 64) < 1e-12
    assert abs(D["tau_V"] - 1 / (1 / 240 + 1 / 310)) < 1e-9
    assert abs(D["A2"] - (rm.a_squared(4.0))) < 1e-15
    assert abs(D["D_S_exp"] - D["sigma_V2"] * D["tau_V"]) < 1e-9 * D["D_S_exp"]  # exponential durations: D_S = sigma_V^2 tau_V
    assert abs(D["D_S"] - D["D_S_exp"]) < 1e-9 * D["D_S"]  # var = T^2 in PAR


@pytest.mark.parametrize("obj", ["flight", "route", "clock"])
def test_msd_closed_form_vs_numerical_integral(obj):
    m = tg.modes(D, obj)
    for tau in (30.0, 300.0, 3000.0, 20000.0):
        a, b = tg.msd_modes(tau, m), tg.msd_numeric(tau, m)
        assert abs(a / b - 1) < 1e-6


def test_c_v_at_zero_and_ballistic_limit():
    m = tg.modes(D, "flight")
    assert abs(sum(w for w, _ in m) - (D["v_bar"] ** 2 + D["sigma_V2"])) < 1e-9  # C_v(0) = <v^2>
    tau = np.array([1e-3, 1e-2, 0.1])
    msd = tg.msd_modes(tau, m)
    assert np.allclose(msd / tau ** 2, D["v_bar"] ** 2 + D["sigma_V2"], rtol=1e-3)
    assert np.allclose(tg.alpha_modes(tau, m), 1.0, atol=1e-3)


def test_diffusive_limit():
    m = tg.modes(D, "flight")
    tau = np.array([1e9, 1e10])
    assert np.allclose(tg.alpha_modes(tau, m), 0.5, atol=1e-3)
    assert np.allclose(tg.msd_modes(tau, m) / tau, 2.0 * sum(w * r for w, r in m), rtol=1e-3)


def test_ballistic_forever_without_wander_and_clock():
    par = dict(PAR, ell_phi=np.inf)
    d = tg.derived(par)
    m = tg.modes(d, "route")  # the A^2 mode never decays: alpha* -> 1 at every long lag
    assert (tg.alpha_modes(np.array([1e4, 1e6, 1e8]), m) > 0.99).all()
    assert abs(tg.msd_modes(1e6, [(2.0, np.inf)]) - 2.0 * 1e12) < 1e-3 * 1e12  # MSD = w tau^2 for an infinite mode


def test_clock_object_is_the_advance_including_its_mean():
    m = tg.modes(D, "clock")
    tau = 1e6
    assert abs(tg.msd_modes(tau, m) / tau ** 2 / D["v_bar"] ** 2 - 1) < 1e-2  # E[(S(t + tau) - S(t))^2] ~ vbar^2 tau^2 at long lags
    assert tg.alpha_modes(np.array([10.0, 3000.0]), m).min() > 0.95  # alpha*_clock >= 0.95 (logbook 2026-12-07, mountain_motion)


def test_derivative_matches_finite_difference():
    m = tg.modes(D, "flight")
    for tau in (50.0, 700.0, 9000.0):
        h = 1e-4
        fd = 0.5 * (np.log(tg.msd_modes(tau * (1 + h), m)) - np.log(tg.msd_modes(tau * (1 - h), m))) / (np.log(1 + h) - np.log(1 - h))
        assert abs(fd - tg.alpha_modes(tau, m)) < 1e-6


# ---- D_S ----------------------------------------------------------------------------------------------------------------------------------

def simulate_clock_variance(draw_f, draw_s, vf, vs, fm, t1, t2, n=20000, phases=500, seed=3):
    """Variance of the advance S(t) of an alternating two-speed clock at t1 and t2, n paths (random first state)."""
    rng = np.random.default_rng(seed)
    first_fast = rng.random(n) < fm
    dur = np.empty((n, phases))
    sp = np.empty((n, phases))
    for k in range(phases):
        fast = first_fast ^ (k % 2 == 1)
        dur[:, k] = np.where(fast, draw_f(rng, n), draw_s(rng, n))
        sp[:, k] = np.where(fast, vf, vs)
    t = np.cumsum(dur, axis=1)
    s = np.cumsum(dur * sp, axis=1)
    out = []
    for T in (t1, t2):
        k = (t <= T).sum(axis=1)
        assert k.max() < phases - 1
        s_prev = np.where(k > 0, s[np.arange(n), np.maximum(k - 1, 0)], 0.0)
        t_prev = np.where(k > 0, t[np.arange(n), np.maximum(k - 1, 0)], 0.0)
        out.append((s_prev + sp[np.arange(n), k] * (T - t_prev)).var())
    return out


@pytest.mark.parametrize("shape", [1.0, 2.0])
def test_clock_diffusion_vs_simulation(shape):
    tf, ts, vf, vs = 240.0, 310.0, 12.0, 4.0
    var_f, var_s = tf ** 2 / shape, ts ** 2 / shape  # gamma(shape): variance mean^2 / shape; shape 1 = exponential
    ds = tg.clock_diffusion(vf, vs, tf, ts, var_f, var_s)
    draw_f = lambda r, n: r.gamma(shape, tf / shape, n)
    draw_s = lambda r, n: r.gamma(shape, ts / shape, n)
    t1, t2 = 15000.0, 30000.0
    v1, v2 = simulate_clock_variance(draw_f, draw_s, vf, vs, tf / (tf + ts), t1, t2)
    d_sim = (v2 - v1) / (2 * (t2 - t1))
    assert abs(d_sim / ds - 1) < 0.06


def test_clock_diffusion_exponential_is_sigma2_tau():
    assert abs(tg.clock_diffusion(12, 4, 240, 310, 240 ** 2, 310 ** 2) - D["sigma_V2"] * D["tau_V"]) < 1e-6


# ---- angular integrals --------------------------------------------------------------------------------------------------------------------

U = np.geomspace(1.0, 3e4, 4000)


@pytest.mark.parametrize("kappa,ell", [(0.7, 200.0), (4.0, 300.0), (30.0, 150.0)])
def test_angular_identities(kappa, ell):
    ang = tg.angular(kappa, ell)
    cd, cc, ss = tg.correlations(U, ang)
    assert np.abs(cd - rm.c_delta(U, kappa, ell)).max() < 1e-7  # same C_delta as route_model
    assert np.abs(cc + ss - cd).max() < 1e-12
    A2 = rm.a_squared(kappa)
    z = tg.correlations(np.array([0.0]), ang)
    i0, i2 = rm.ive(0, kappa), rm.ive(2, kappa)
    assert abs(z[1][0] - 0.5 * (1 + i2 / i0)) < 1e-9  # E cos^2 delta
    assert abs(z[2][0] - 0.5 * (1 - i2 / i0)) < 1e-9  # E sin^2 delta
    assert abs(cc[-1] - A2) < 1e-6 and abs(ss[-1]) < 1e-6  # plateaus A^2 and 0


@pytest.mark.parametrize("kappa,ell", [(0.7, 200.0), (4.0, 300.0), (30.0, 150.0)])
def test_angular_integrals_vs_quadrature(kappa, ell):
    ang = tg.angular(kappa, ell)
    u = np.r_[0.0, np.geomspace(1e-3, 60 * ell / min(1.0, kappa) + 1e3, 60000)]
    _, cc, ss = tg.correlations(u, ang)
    A2 = rm.a_squared(kappa)
    i_cos, i_sin = tg.angular_integrals(kappa, ell)
    assert abs(np.trapezoid(cc - A2, u) / i_cos - 1) < 1e-4
    assert abs(np.trapezoid(ss, u) / i_sin - 1) < 1e-4


def test_angular_correlations_vs_sde_simulation():
    kappa, ell, h, n = 4.0, 300.0, 1.5, 20000
    rng = np.random.default_rng(11)
    d0 = rng.vonmises(0.0, kappa, n)
    d = d0.copy()
    Dd = 1.0 / (kappa * ell)
    steps = int(ell / h)
    for _ in range(steps):
        d += -kappa * Dd * np.sin(d) * h + np.sqrt(2 * Dd * h) * rng.standard_normal(n)
    _, cc, ss = tg.correlations(np.array([steps * h]), tg.angular(kappa, ell))
    assert abs(np.mean(np.cos(d) * np.cos(d0)) - cc[0]) < 0.012
    assert abs(np.mean(np.sin(d) * np.sin(d0)) - ss[0]) < 0.012


def test_small_fluctuation_limit_of_D_perp_and_cov_cos():
    for kappa in (50.0, 100.0, 300.0):
        i_cos, i_sin = tg.angular_integrals(kappa, 300.0)
        assert abs(i_sin / (300.0 / kappa) - 1) < 0.5 / kappa + 1e-4  # D_perp = vbar int E[sin sin] du -> vbar ell_d / kappa
        assert abs(i_cos / (300.0 / (4 * kappa ** 2)) - 1) < 3.0 / kappa  # Cov[cos] ~ exp(-2u / ell_d) / (2 kappa^2): integral ell_d / (4 kappa^2)
    d = tg.derived(dict(PAR, kappa=200.0))
    dif = tg.diffusion(d, with_clock=False)
    assert abs(dif["D_perp"] / (d["v_bar"] * 300.0 / 200.0) - 1) < 5e-3


def test_diffusion_decomposition_and_levels():
    dif = tg.diffusion(D, True)
    i_cos, i_sin = tg.angular_integrals(D["kappa"], D["ell_d"])
    assert abs(dif["D_par"] - (D["A2"] * D["D_S"] + D["v_bar"] * i_cos)) < 1e-9
    assert abs(dif["D_perp"] - D["v_bar"] * i_sin) < 1e-9
    assert tg.diffusion(D, False)["D_par"] < dif["D_par"]  # the route alone has no clock diffusion
    # drift-diffusion with a fixed course: alpha* -> 1 for tau short of the course memory, wander: -> 1/2 at the longest lags
    tau = np.array([5e2, 2e3])
    assert (tg.dd_alpha(tau, D, dif, fixed_course=True) > 0.85).all()
    assert abs(tg.dd_alpha(np.array([1e9]), D, dif)[0] - 0.5) < 1e-3
    de = tg.d_eff(D, dif)
    assert abs(tg.dd_msd(1e9, D, dif) / (4 * de["D_eff_dd"] * 1e9) - 1) < 1e-3  # MSD -> 4 D_eff tau
    assert abs(de["D_eff_leading"] / (0.5 * D["A2"] * D["v_bar"] * D["ell_phi"]) - 1) < 1e-12  # (A vbar)^2 ell_phi / (2 vbar)


def test_estimator_equals_local_slope_for_a_power_law():
    lags = np.array([10, 20, 30, 40, 50, 60, 80, 90, 100, 110, 140, 170, 210, 260, 320], float)
    assert np.allclose(tg.alpha_estimator(lambda t: 3.0 * t ** 1.4, lags), 0.7, atol=1e-9)


def test_agreement_runs():
    lags = np.array([1.0, 2, 3, 4, 5, 6])
    a = np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.0])
    r = tg.agreement(lags, a, np.zeros(6), 0.01, np.array([False, True, True, True, True, True]))
    assert r["runs"] == [[2.0, 2.0], [4.0, 6.0]] and r["longest"] == [4.0, 6.0]


# ---- the fitted parameters and the json ------------------------------------------------------------------------------------------------

FITS = tg.default_fits()
JSON = tg.OUT / "telegraph" / "telegraph.json"


@pytest.mark.skipif(not FITS.exists(), reason="no fits json")
@pytest.mark.parametrize("pop", tg.POPS)
def test_fitted_parameters_consistent(pop):
    d = tg.derived(tg.load_params(pop, FITS, 5e4))
    assert abs(d["f_m"] - d["f_m_fit"]) < 5e-3  # f_m = T_f / (T_f + T_s)
    assert abs(d["v_bar"] / d["v_bar_fit"] - 1) < 5e-3
    if d["D_S_fit"] is not None:
        assert abs(d["D_S"] / d["D_S_fit"] - 1) < 1e-6  # the D_S of fit_clock is the same formula with the fitted variances
    assert 0.0 < d["A2"] < 1.0 and d["tau_V"] > 0


@pytest.mark.skipif(not JSON.exists(), reason="run telegraph.py first")
def test_json_numbers():
    j = json.loads(JSON.read_text())["populations"]
    for pop, r in j.items():
        p = r["params"]
        assert abs(r["V_bar"] - p["A"] * p["v_bar"]) < 1e-9
        assert abs(r["diffusion_flight"]["D_par"] - (p["A2"] * p["D_S"] + p["v_bar"] * r["diffusion_flight"]["I_cos"])) < 1e-6
        assert abs(r["diffusion_flight"]["D_perp"] - p["v_bar"] * r["diffusion_flight"]["I_sin"]) < 1e-6
        assert abs(p["ell_phi"] - (p["ell0"] + p["c"] * r["L_m"])) < 1e-6
        for lvl in ("telegraph", "drift_diffusion"):
            for k in ("analytic", "estimator"):
                for run in r["levels"][lvl]["flight"]["vs_data"][k]["runs"]:
                    assert run[0] <= run[1]
        a = np.array(r["levels"]["telegraph"]["flight"]["alpha_analytic_data_lags"])
        assert len(a) == len(r["lags_data"]) and (a > 0.4).all() and (a < 1.0).all()
