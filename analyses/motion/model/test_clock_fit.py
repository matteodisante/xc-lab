"""Tests of clock_fit.py (censored MLE of the glide and break duration laws, quantile tables) and of the duration option of the simulator; the numbers of out/icrw_open/clock_fit.json are recomputed
from the cache of the legs (skipped when the run or the disks are absent).

    MOTION_POPULATION=relief80 common/memguard.sh 3 python -m pytest analyses/motion/model/test_clock_fit.py
"""

import json
import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pytest

from analyses.motion.model import clock_fit as cf
from analyses.motion.model import icrw_open as io
from analyses.motion.model import simulate as sm

JSON = cf.OUT / "clock_fit.json"
needs_fit = pytest.mark.skipif(not JSON.exists() or not io.cache_dir().exists() or not (io.cache_dir() / "dur").exists(), reason="clock_fit run or its disks are not there")


def test_leg_durations_censor_first_and_last_leg():
    g = np.r_[np.zeros(5), np.ones(10), np.zeros(7), np.ones(4), np.zeros(3)].astype(bool)
    d, c, isg = cf.leg_durations(g)
    assert list(isg) == [False, True, False, True, False] and list(c) == [True, False, False, False, True]
    assert d.sum() == len(g) - 1  # the legs cover the piece
    d1, c1, g1 = cf.leg_durations(np.ones(50, bool))
    assert list(d1) == [49] and list(c1) == [True]


def censored_sample(rng, family, theta, n, cens_at):
    x = cf.dist(family, theta).rvs(n, random_state=rng)
    cens = x > cens_at
    return np.where(cens, cens_at, x), cens


@pytest.mark.parametrize("family, theta", [("exponential", [200.0]), ("weibull", [1.4, 250.0]), ("lognormal", [5.0, 0.8]), ("gamma", [2.0, 120.0])])
def test_mle_recovers_the_parameters_with_censoring(family, theta):
    rng = np.random.default_rng(5)
    x, c = censored_sample(rng, family, theta, 40000, 900.0)
    xs, cs, ws = cf.compress(np.round(x) + 0.5 * (x < 1), c)
    th, v = cf.fit(family, xs, ws, cs)
    assert np.allclose(th, theta, rtol=0.03), (th, theta)
    assert v == pytest.approx(cf.nll(family, th, xs, ws, cs))


def test_aic_picks_the_generating_family_and_closed_forms_match_scipy():
    rng = np.random.default_rng(2)
    x, c = censored_sample(rng, "weibull", [1.6, 300.0], 60000, 1200.0)
    xs, cs, ws = cf.compress(np.round(x) + 0.5 * (x < 1), c)
    a = {f: cf.aic(cf.fit(f, xs, ws, cs)[1], len(cf.PARAMS[f])) for f in cf.FAMILIES}
    assert min(a, key=a.get) == "weibull" and a["weibull"] < a["exponential"] - 100
    t = np.linspace(1, 900, 60)
    for fam, th in (("weibull", [0.8, 250.0]), ("lognormal", [5.0, 1.1]), ("gamma", [0.7, 300.0]), ("exponential", [250.0])):
        lp, ls = cf.logpdf_logsf(fam, th, t)
        assert np.allclose(lp, cf.dist(fam, th).logpdf(t)) and np.allclose(ls, cf.dist(fam, th).logsf(t))


def test_kaplan_meier_with_censoring():
    d = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    c = np.array([False, False, True, False, True])
    t, S, n = cf.kaplan_meier(d, c)
    assert list(t) == [1.0, 2.0, 4.0] and list(n) == [5, 4, 2]
    assert np.allclose(S, [0.8, 0.6, 0.3])
    assert np.allclose(cf.km_at(t, S, np.array([0.5, 1.0, 3.0])), [1.0, 0.8, 0.6])
    w = cf.km_weighted(d, c, np.ones(5), np.array([0.5, 1.0, 3.0, 4.0]))
    assert np.allclose(w, [1.0, 0.8, 0.6, 0.3])


def test_quantile_tables_exponential_is_memoryless_and_gamma_residual_mean():
    q, r = cf.quantile_tables("exponential", [200.0], 0.0)
    u = np.minimum(np.arange(cf.NQ + 1) / cf.NQ, 1 - 1e-7)
    assert np.allclose(q[:-100], -200.0 * np.log1p(-u[:-100]), rtol=1e-6, atol=1e-6)
    assert np.allclose(r[100:-100], q[100:-100], rtol=0.01)  # residual life of an exponential is the same exponential
    qg, rg = cf.quantile_tables("gamma", [2.0, 100.0], 0.0)
    # E[residual] = E[D^2] / (2 E[D]) = (k + 1) s / 2 ; E[D] = k s
    mean_d = np.trapezoid(qg, u)
    mean_r = np.trapezoid(rg, u)
    assert mean_d == pytest.approx(200.0, rel=0.01) and mean_r == pytest.approx(150.0, rel=0.02)


def clock_args(P):
    flags = np.zeros(6, np.bool_)
    flags[sm.CLOCK] = True
    z = np.zeros(1)
    return flags, np.array([0.0, 1e4]), np.array([1.0, 0.5]), z, z


def base_P():
    P = np.zeros(17)
    P[sm.V_F], P[sm.V_S], P[sm.T_F], P[sm.T_S], P[sm.F_M], P[sm.VBAR] = 10.0, 3.0, 200.0, 300.0, 0.4, 7.0
    P[sm.KAPPA], P[sm.ELL_D], P[sm.ELL_PHI] = 5.0, 800.0, 1e18
    P[sm.X_END], P[sm.S_END], P[sm.TAIL_P], P[sm.T_H] = 1e4, 0.5, 1e4, -1.0
    return P


def test_default_clock_is_unchanged_and_nan_table_is_the_default():
    P = base_P()
    flags, lx, lS, z, _ = clock_args(P)
    a = sm.simulate(3, 5000.0, 100.0, P, flags, lx, lS, z, z, 0, 0.0, 0.0, 0.0)
    b = sm.simulate_dur(3, 5000.0, 100.0, P, flags, lx, lS, z, z, 0, 0.0, 0.0, 0.0, np.nan, np.full((1, 1), np.nan))
    assert all(np.array_equal(u, v) for u, v in zip(a, b))


def leg_means(P, qtab, n_fl=300):
    flags, lx, lS, z, _ = clock_args(P)
    dg, db = [], []
    for s in range(n_fl):
        _, _, g, n = sm.simulate_dur(s, 20000.0, 50.0, P, flags, lx, lS, z, z, 0, 0.0, 0.0, 0.0, np.nan, qtab)
        d, c, isg = cf.leg_durations(g[60:n + 1])
        ok = ~c
        dg += list(d[ok & isg])
        db += list(d[ok & ~isg])
    return np.mean(dg), np.mean(db)


def test_table_durations_follow_the_tabulated_laws():
    P = base_P()
    qs = []
    for fam, th in (("gamma", [2.0, 100.0]), ("weibull", [1.5, 250.0])):  # glide mean 200, break mean 250 * Gamma(1 + 1/1.5) = 225.7
        qs.append(cf.quantile_tables(fam, th, 0.0))
    tab = np.vstack([qs[0][0], qs[1][0], qs[0][1], qs[1][1]])
    mg, mb = leg_means(P, tab)
    assert mg == pytest.approx(200.0, rel=0.08) and mb == pytest.approx(225.7, rel=0.08)
    # the exponential default with the same means
    P[sm.T_F], P[sm.T_S] = 200.0, 225.7
    mg0, mb0 = leg_means(P, np.full((1, 1), np.nan))
    assert mg0 == pytest.approx(200.0, rel=0.08) and mb0 == pytest.approx(225.7, rel=0.08)


# ------------------------------------------------------------------------------------------------------------ the numbers of the JSON
@pytest.fixture(scope="module")
def fit_res():
    return json.loads(JSON.read_text())


@pytest.fixture(scope="module")
def legs():
    io.setup()
    L = cf.read_legs()
    L["ti"] = io.G["fl"].set_index("flight_id")["ti"].reindex(L["fid"].to_numpy()).to_numpy()
    return L[L["ti"].notna()]


@needs_fit
@pytest.mark.parametrize("code", io.TERR)
@pytest.mark.parametrize("state", cf.STATES)
def test_cell_numbers_recompute(fit_res, legs, code, state):
    t = io.TERR.index(code)
    x = legs[(legs["ti"] == t) & (legs["glide"] == (state == "glide"))]
    d, c = x["d"].to_numpy(), x["cens"].to_numpy(bool)
    J = fit_res["terrains"][code][state]
    assert J["n_legs"] == len(d) and J["n_censored"] == int(c.sum()) and J["n_flights"] == x["fid"].nunique()
    fits = cf.fit_cell(d, c, J["floor_s"])
    order = sorted(cf.FAMILIES, key=lambda f: fits[f]["aic"])
    assert J["best"] == order[0] and J["order"] == order
    for f in cf.FAMILIES:
        assert np.allclose(J["fits"][f]["theta"], fits[f]["theta"], rtol=1e-6)
        assert J["fits"][f]["aic"] == pytest.approx(fits[f]["aic"], rel=1e-9)
    assert J["delta_aic_to_second"] == pytest.approx(fits[order[1]]["aic"] - fits[order[0]]["aic"], rel=1e-6)
    b = J["best"]
    v, at = cf.survival_check(b, fits[b]["theta"], J["floor_s"], d, c)
    assert J["max_dS"][b]["value"] == pytest.approx(v, abs=1e-9) and J["max_dS"][b]["at_s"] == at
    assert v < 0.10  # reported per cell; above 0.10 the report must say where the fit misses (none does)
    bt = J["bootstrap"]
    assert all(lo <= p <= hi for lo, p, hi in zip(bt["lo"], fits[b]["theta"], bt["hi"]))
    assert J["floor_s"] == 0.0 and J["share_at_min"] < 0.01  # no spike at the shortest duration: no floor


@needs_fit
def test_fitted_laws_are_in_the_simulator_tables(fit_res):
    z = np.load(io.cache_dir() / "clock_tables.npz")
    for code in io.TERR:
        for st in cf.STATES:
            J = fit_res["terrains"][code][st]
            q, r = z[f"{code}_{st}_q"], z[f"{code}_{st}_r"]
            u = np.minimum(np.arange(cf.NQ + 1) / cf.NQ, 1 - 1e-7)
            assert np.allclose(q, cf.dist(J["best"], J["fits"][J["best"]]["theta"]).ppf(u) + J["floor_s"])
            assert np.all(np.diff(q) >= 0) and np.all(np.diff(r) >= -1e-9)
