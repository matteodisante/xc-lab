"""Tests of route_memory.py on memories whose answer is known."""

import numpy as np

from analyses.motion.model import corr, route_memory as rm


def test_short_classes_are_merged_into_the_one_below():
    L = np.r_[np.full(150, 1500.0), np.full(150, 3000.0), np.full(20, 7000.0), np.full(150, 30000.0)]
    cls = rm.make_classes(L, np.arange(len(L)), edges_km=(1, 2, 5, 10, 50, np.inf), min_flights=100)
    assert [(c["lo"], c["hi"]) for c in cls] == [(1000, 2000), (2000, 10000), (10000, np.inf)]  # [5, 10) joins [2, 5), the empty [50, inf) joins [10, 50)
    assert len(rm.lags_of(1000.0)) and rm.lags_of(1000.0).max() * corr.H_M < 1000


def test_two_exponentials_are_recovered_and_chosen():
    u = corr.KS[corr.KS <= 20000] * corr.H_M
    c = 0.3 * np.exp(-u / 400) + 0.7 * np.exp(-u / 9000)
    noisy = c * np.exp(np.random.default_rng(0).normal(0, 0.003, len(c)))
    fit, n = rm.fit_all(u, noisy[None])
    assert n == int(np.argmax(c < rm.C_FLOOR))
    l1, l2, w = fit["two_exp"][0][0]
    assert abs(l1 - 0.4) < 0.05 and abs(l2 - 9.0) < 0.5 and abs(w - 0.3) < 0.03
    aics = {f: rm.aic(fit[f][1][0], n, rm.FORMS[f][0]) for f in fit}
    assert min(aics, key=aics.get) == "two_exp"


def test_the_window_stops_where_c_falls_below_the_floor():
    u = np.arange(1, 101) * 100.0
    c = np.exp(-u / 2000.0)
    _, n = rm.fit_all(u, c[None])
    assert n == int(np.argmax(c < rm.C_FLOOR))


def test_alpha_of_the_predicted_msd():
    ks = corr.KS[corr.KS <= 20000]
    lags = ks * corr.H_M
    assert np.allclose(rm.predicted_alpha(lambda x: np.ones_like(x), ks, lags), 1.0, atol=1e-6)  # a straight line is ballistic
    a = rm.predicted_alpha(lambda x: np.exp(-x / 0.5), ks, lags)  # memory 500 m: diffusive far beyond it
    assert abs(a[-1] - 0.5) < 0.03 and a[0] > 0.95


def test_the_law_is_recovered_from_class_parameters():
    rng = np.random.default_rng(1)
    L = np.geomspace(1.5, 230, 9)
    p = np.stack([np.full(9, 0.3), 3.0 * L ** 0.4, np.full(9, 0.25)], axis=1)  # l1, l2, w
    draws = p[None] * np.exp(rng.normal(0, 0.05, (60, 9, 3)))
    draws[0] = p
    law, const = rm.fit_law(np.log(L), draws)
    assert abs(law["l2"][0, 1] - 0.4) < 0.02 and abs(np.exp(law["l2"][0, 0]) - 3.0) < 0.2
    assert const == {"l1": True, "w": True}
    assert np.isclose(rm.law_curve(1.0, 100e3, {k: law[k][0] for k in law}), 0.25 * np.exp(-1 / 0.3) + 0.75 * np.exp(-1 / (3.0 * 100 ** 0.4)), rtol=0.05)
