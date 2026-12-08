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
