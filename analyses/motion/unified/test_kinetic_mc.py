"""Tests of kinetic_mc.py with placeholder parameters (no fits.json, no cache needed): the delta process against route_model's exact C_delta and
I1/I0; the MC MSD of route_clock against E_S[M_R(Delta S)] of the analytic C of the same parameters and the same clocks (model/asymptotic's
recipe: M_R from autocorr.msd_from_c, linear between steps)."""

import numpy as np
from scipy.special import ive

from analyses.motion.decomposition import sums
from analyses.motion.model.autocorr import msd_from_c
from analyses.motion.unified import kinetic_mc as mc
from analyses.motion.unified import route_model as rm
from common.laws import Law

PSI = (np.array([120.0, 180.0]), np.array([1.0]))
CLK = {"fast": Law("exponential", [200.0], 15.5), "slow": Law("gamma", [1.5, 100.0], 15.5), "v_f": 10.0, "v_s": 3.0}
CLK["f_m"] = CLK["fast"].mean() / (CLK["fast"].mean() + CLK["slow"].mean())


def delta_paths(kappa, ell, n_paths=3000, n=2000, seed=1):
    rng = np.random.default_rng(seed)
    return np.array([mc.delta_process(rng, n, kappa, ell) for _ in range(n_paths)])


def test_delta_stationary_mean_cos():
    for kappa, ell in ((0.7, 300.0), (5.0, 300.0), (30.0, 20.0)):
        d = delta_paths(kappa, ell, n_paths=1500, n=1500)
        assert abs(np.cos(d).mean() - ive(1, kappa) / ive(0, kappa)) < 0.01


def test_delta_c_matches_exact():
    for kappa, ell in ((0.7, 300.0), (5.0, 300.0), (30.0, 20.0)):
        d = delta_paths(kappa, ell)
        for k in (1, 5, 20, 60, 150):
            c_sim = np.cos(d[:, k:] - d[:, :-k]).mean()
            assert abs(c_sim - rm.c_delta(np.array([k * mc.H]), kappa, ell)[0]) < 0.01, (kappa, ell, k)


def test_msd_route_clock_matches_analytic():
    """p = 0, c = inf: the route is the delta process alone (phi fixed); MSD of route_clock at tau = E_S[M_R(S(t + tau) - S(t))]."""
    kappa, ell, L, n_pieces = 5.0, 300.0, 15000.0, 3000
    par = {"kappa": kappa, "ell_d": ell, "c": np.inf, "p": 0.0, "a": 1.0}
    ks = np.arange(0, int(L / mc.H) + 400)
    cm = rm.c_delta(ks * mc.H, kappa, ell)
    m_r = msd_from_c(cm)  # M_R(k h)
    taus = (60, 320, 1000)
    num, den, exp_num = np.zeros(len(taus)), np.zeros(len(taus)), np.zeros(len(taus))
    rng = np.random.default_rng(3)
    for _ in range(n_pieces):
        p = mc.simulate_piece(rng, L, 0, par, CLK, PSI)
        n, s2, _, _ = sums.piece_sums({k: p[k] for k in mc.NAMES}, p["v"], names=mc.NAMES)
        for j, tau in enumerate(taus):
            i = int(np.flatnonzero(sums.LAGS == tau)[0])
            num[j] += s2[0, i]
            den[j] += n[i]
            k = (p["S"][tau:] - p["S"][:-tau]) / mc.H
            exp_num[j] += np.interp(k, ks, m_r).sum()
    ratio = (num / den) / (exp_num / den)
    assert np.abs(ratio - 1).max() < 0.02, ratio


def test_piece_shapes_and_clock():
    rng = np.random.default_rng(0)
    par = {"kappa": 5.0, "ell_d": 300.0, "c": 2.0, "p": 0.5, "a": 1.0}
    p = mc.simulate_piece(rng, 20000.0, 3, par, CLK, PSI)
    assert p["S"][0] == 0 and p["S"][-1] == p["L"] and np.all(np.diff(p["S"]) >= 0) and np.diff(p["S"]).max() <= CLK["v_f"] + 1e-9
    assert len(p["route_clock"]) == len(p["route"]) == p["T"] + 1
    assert abs(np.hypot(*np.diff(p["route_clock"], axis=0).T).sum() - p["L"]) < 0.02 * p["L"] + 1  # polyline length ~ L (cuts at vertices are short)


def test_m5_with_flat_p_draws_the_same_turnbacks_as_m4():
    """M5 with g = 0 (power) or L* = 0 (threshold) and p = the M4 p: same seed, same route, same turn points as M4; a real L* changes only the short flights."""
    base = {"kappa": 5.0, "ell_d": 300.0, "c": 2.0, "ell0": 1e4, "a": 1.0, "b": 0.2}
    m4 = {**base, "p": 0.6}
    pw = {**base, "form": "power", "p0": 0.6, "g": 0.0}
    th = {**base, "form": "threshold", "p_hi": 0.6, "L_star": 0.0}
    th_hi = {**base, "form": "threshold", "p_hi": 1.0, "L_star": 1e5}
    for L_F, K in ((3e4, 3), (9e4, 2), (2.5e5, 3)):
        ss = lambda: np.random.SeedSequence([7, int(L_F)]).spawn(4)
        ref = mc.flight_route(ss(), L_F, K, m4, PSI)
        assert np.array_equal(ref, mc.flight_route(ss(), L_F, K, pw, PSI))
        assert np.array_equal(ref, mc.flight_route(ss(), L_F, K, th, PSI))
    short = mc.flight_route(np.random.SeedSequence([7, 1]).spawn(4), 3e4, 3, th_hi, PSI)  # below L*: p = 0, no jump
    off = mc.flight_route(np.random.SeedSequence([7, 1]).spawn(4), 3e4, 3, {**base, "p": 0.0}, PSI)
    assert np.array_equal(short, off)
    assert not np.array_equal(mc.flight_route(np.random.SeedSequence([7, 1]).spawn(4), 2e5, 3, th_hi, PSI), mc.flight_route(np.random.SeedSequence([7, 1]).spawn(4), 2e5, 3, {**base, "p": 0.0}, PSI))
