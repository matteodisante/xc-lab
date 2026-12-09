"""Tests of telegraph.py: closed-form MSD against a numerical integral of C_v, ballistic and diffusive limits, D_S against a simulated two-speed clock,
the angular integrals (identities, quadrature, an SDE simulation, the small-fluctuation limit), the average over the real pieces (one piece = the
single curve, identical pieces unchanged, hand-computed weights), the fits_v3 layout, and the windows of the output json telegraph_v3.json."""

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


# ---- average over the pieces ---------------------------------------------------------------------------------------------------------------

PAR_B = dict(PAR, b=0.3, kappa0=4.0, kappa=4.0 * (5e4 / 4e4) ** 0.3, ell0=5e3, c=0.5, ell_phi=5e3 + 0.5 * 5e4)  # at L_F = 50 km
D_B = tg.derived(PAR_B)
LAGS = np.array([10.0, 30, 60, 100, 210, 470, 1000, 2250, 5080, 11450])


def single_curve(level, obj, d, lags):
    """The closed form at one L_F, as telegraph.py had it before the pooling: log10 MSD."""
    if level == "telegraph":
        return np.log10(tg.msd_modes(lags, tg.modes(d, obj)))
    dif = tg.diffusion(d, obj == "flight")
    return np.log10(tg.dd_msd(lags, d, dif, fixed_course=level.endswith("fixed_course")))


@pytest.mark.parametrize("weighting", ["pairs", "chain"])
@pytest.mark.parametrize("level", tg.LEVELS)
@pytest.mark.parametrize("obj", tg.OBJECTS)
def test_mix_of_one_piece_is_the_single_curve(weighting, level, obj):
    mix = tg.PieceMix(D_B, [5e4], [20000.0], weighting)
    lg, logs = mix.log_msd(level, obj, LAGS)
    assert len(lg) == len(LAGS)  # T = 20000 s reaches every lag, also at 0.8 T
    assert np.allclose(logs, single_curve(level, obj, D_B, lg), atol=1e-9)
    a = tg.alpha_estimator(lambda t: 10 ** single_curve(level, obj, D_B, t), lg)
    assert np.allclose(mix.alpha(level, obj, LAGS)[1], a, atol=1e-9)


@pytest.mark.parametrize("weighting", ["pairs", "chain"])
@pytest.mark.parametrize("level", tg.LEVELS)
def test_two_identical_pieces_do_not_change_it(weighting, level):
    one = tg.PieceMix(D_B, [5e4], [20000.0], weighting).log_msd(level, "flight", LAGS)
    two = tg.PieceMix(D_B, [5e4, 5e4], [20000.0, 20000.0], weighting).log_msd(level, "flight", LAGS)
    assert np.array_equal(one[0], two[0]) and np.allclose(one[1], two[1], atol=1e-12)


def test_pair_weights_by_hand():
    L, T = np.array([2e4, 8e4]), np.array([300.0, 4000.0])
    mix = tg.PieceMix(D_B, L, T, "pairs")
    lags = np.array([100.0, 250.0, 1000.0])
    lg, logs = mix.log_msd("telegraph", "flight", lags)
    assert np.array_equal(lg, lags)  # both pieces reach 100 and 250; at 1000 only the long one: its weight 3000, and the short one has weight 0
    ms = []
    for Li in L:
        kappa = 4.0 * (Li / 4e4) ** 0.3
        di = tg.derived(dict(PAR_B, kappa=kappa, ell_phi=5e3 + 0.5 * Li))
        ms.append(tg.msd_modes(lags, tg.modes(di, "flight")))
    w = np.maximum(0.0, T[:, None] - lags[None, :])
    assert np.allclose(10 ** logs, (w * np.array(ms)).sum(0) / w.sum(0), rtol=1e-9)
    # lags beyond the longest piece are dropped
    lg2, _ = mix.log_msd("telegraph", "flight", np.array([100.0, 3000.0, 4500.0, 9000.0]))
    assert list(lg2) == [100.0, 3000.0]


def test_chain_weights_by_hand():
    L, T = np.array([2e4, 8e4]), np.array([300.0, 4000.0])
    mix = tg.PieceMix(D_B, L, T, "chain")
    lags = np.array([100.0, 250.0, 1000.0])
    lg, logs = mix.log_msd("telegraph", "flight", lags)
    ms = []
    for Li in L:
        kappa = 4.0 * (Li / 4e4) ** 0.3
        di = tg.derived(dict(PAR_B, kappa=kappa, ell_phi=5e3 + 0.5 * Li))
        ms.append(tg.msd_modes(lags, tg.modes(di, "flight")))
    ms = np.array(ms)
    # lag 100 reached by both (T >= 125); lag 250 by the long one only (300 < 250 / 0.8 = 312.5); lag 1000 by the long one
    expect = [np.log10(ms[:, 0].mean())]
    expect.append(expect[0] + np.log10(ms[1, 1] / ms[1, 0]))
    expect.append(expect[1] + np.log10(ms[1, 2] / ms[1, 1]))
    assert np.allclose(logs, expect, atol=1e-12)


def test_angular_integral_grid_interpolation():
    L = np.linspace(5e3, 3e5, 40)
    mix = tg.PieceMix(D_B, L, np.full(40, 1e4))
    for i in (0, 13, 39):
        ic, is_ = tg.angular_integrals(float(mix.kappa[i]), D_B["ell_d"])
        assert abs(mix.i_cos[i] / ic - 1) < 2e-3 and abs(mix.i_sin[i] / is_ - 1) < 2e-3


# ---- the fitted parameters and the json ------------------------------------------------------------------------------------------------

FITS = tg.default_fits()
JSON = tg.OUT / "telegraph" / "telegraph_v3.json"


@pytest.mark.skipif(not FITS.exists(), reason="no fits json")
@pytest.mark.parametrize("pop", tg.POPS)
@pytest.mark.parametrize("model", ["M3", "M4"])
def test_fitted_parameters_consistent(pop, model):
    d = tg.derived(tg.load_params(pop, FITS, 5e4, model))
    assert abs(d["f_m"] - d["f_m_fit"]) < 5e-3  # f_m = T_f / (T_f + T_s)
    assert abs(d["v_bar"] / d["v_bar_fit"] - 1) < 5e-3
    if d["D_S_fit"] is not None:
        assert abs(d["D_S"] / d["D_S_fit"] - 1) < 1e-6  # the D_S of fit_clock is the same formula with the fitted variances
    assert 0.0 < d["A2"] < 1.0 and d["tau_V"] > 0
    assert abs(d["kappa"] - d["kappa0"] * (5e4 / d["lref"]) ** d["b"]) < 1e-9
    assert abs(d["ell_phi"] - (d["ell0"] + d["c"] * 5e4)) < 1e-6


@pytest.mark.skipif(not FITS.exists() or "ladder" not in json.loads(FITS.read_text()), reason="no fits_v3 json")
@pytest.mark.parametrize("pop", tg.POPS)
def test_load_params_reads_the_ladder(pop):
    f = json.loads(FITS.read_text())
    for model in ("M3", "M4"):
        par = f["ladder"][model][pop]["par"]
        d = tg.load_params(pop, FITS, 4e4, model)
        assert abs(d["kappa0"] - par["kappa"]) < 1e-12 and abs(d["ell_d"] - par["ell_d"]) < 1e-12 and abs(d["c"] - par["c"]) < 1e-12
        assert abs(d["kappa"] - par["kappa"]) < 1e-12  # L = 40 km = lref


@pytest.mark.skipif(not JSON.exists(), reason="run telegraph.py first")
def test_json_numbers_and_windows_match_the_stored_curves():
    j = json.loads(JSON.read_text())["models"]
    assert set(j) == {"M3", "M4"}
    for model, pops in j.items():
        for pop, r in pops.items():
            p = r["params"]
            assert abs(p["V"] - p["A"] * p["v_bar"]) < 1e-9
            assert abs(r["diffusion_flight"]["D_par"] - (p["A2"] * p["D_S"] + p["v_bar"] * r["diffusion_flight"]["I_cos"])) < 1e-6
            assert abs(r["diffusion_flight"]["D_perp"] - p["v_bar"] * r["diffusion_flight"]["I_sin"]) < 1e-6
            assert abs(p["ell_phi"] - (p["ell0"] + p["c"] * r["L_F_median_m"])) < 1e-6
            assert r["d_eff_pieces_median"] > 0 and r["rho_phi_median_s"] > r["rho_d_s"]
            d = dict(rho_d=r["rho_d_s"], tau_V=r["tau_V_s"])
            data = tg.load_data(pop)
            mcs = {m: tg.load_mc(pop, tg.default_mc_dir(), m) for m in ("M3", "M4")}
            for lvl in tg.LEVELS:
                for obj in tg.OBJECTS:
                    rec = r["levels"][lvl][obj]
                    lg, a = np.array(rec["lags_data"]), np.array(rec["alpha_data_lags"])
                    n = len(lg)
                    assert len(a) == n and n <= len(data["lags"]) and lg.max() < r["T_max_s"]
                    ad = tg.assumptions(d, lg, r["rho_phi_median_s"])[lvl]
                    w = tg.agreement(lg, a, data[obj]["value"][:n], data[obj]["tol"][:n], ad)
                    assert w["runs"] == rec["vs_data"]["runs"] and w["n_ok"] == rec["vs_data"]["n_ok"]
                    for m, mc in mcs.items():
                        sm = rec["alpha_mc_lags"][m]
                        lgm, am = np.array(sm["lags"]), np.array(sm["alpha"])
                        k = len(lgm)
                        mo = tg.LEVEL_OBJECT[obj]
                        w = tg.agreement(lgm, am, mc[mo][:k], mc[mo + "_tol"][:k], tg.assumptions(d, lgm, r["rho_phi_median_s"])[lvl])
                        assert w["runs"] == rec["vs_mc"][m]["runs"]
                        for run in w["runs"]:
                            assert run[0] <= run[1]
                    if lvl == "telegraph":
                        assert (a > 0.4).all() and (a < 1.1).all()


@pytest.mark.skipif(not JSON.exists(), reason="run telegraph.py first")
def test_m3_and_m4_json_agree_where_there_are_no_turnbacks():
    j = json.loads(JSON.read_text())["models"]
    for pop in ("plain", "hill"):  # p = 0 in the fit of M4: same parameters, same curves
        a3 = j["M3"][pop]["levels"]["telegraph"]["flight"]["alpha_data_lags"]
        a4 = j["M4"][pop]["levels"]["telegraph"]["flight"]["alpha_data_lags"]
        assert np.allclose(a3, a4, atol=1e-3)
