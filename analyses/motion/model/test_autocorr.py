"""Tests of the autocorrelations (corr.py, autocorr.py) and of the model (asymptotic.py)."""

import numpy as np

from analyses.motion.decomposition.objects import piece_objects
from analyses.motion.model import asymptotic, autocorr, corr

ELL = 2000.0  # m, persistence length of the worm-like chains of the tests
STEPS = 65536  # steps of a simulated route


def worm_like_paths(ell=ELL, n_paths=16, seed=1):
    """Angle paths of the worm-like chain C = exp(-u / ell): the tangent angle is a Brownian motion, Var = 2 u / ell."""
    gamma = 2 * np.arange(STEPS + 2) * corr.H_M / ell
    lam, clipped = asymptotic.increment_spectrum(gamma)
    rng = np.random.default_rng(seed)
    paths = [a for _ in range(n_paths // 2) for a in asymptotic.angle_paths(lam, rng, STEPS)]
    return paths, clipped


def test_straight_line_has_full_memory():
    t = np.arange(3000.0)
    objects, info = piece_objects(np.column_stack([10 * t, 0 * t]), np.ones(len(t), bool))
    g = corr.piece_sums(objects, info["v"], keep_clock=True)
    ok = g["dir_cnt"][0] > 0
    assert np.allclose(g["dir_num"][0][ok] / g["dir_cnt"][0][ok], 1.0)
    assert np.allclose(g["msd_num"][:3] / (g["dir_cnt"][0][:3] + 1), (corr.KS[:3] * corr.H_M) ** 2)
    assert np.allclose(g["vel_num"][3], 0) and len(g["clock_speed"]) == 2999  # a constant clock has no speed fluctuation


def test_autocov_matches_the_direct_sum():
    x = np.random.default_rng(0).normal(size=(500, 2))
    lags = np.array([1, 5, 100, 499, 600])
    direct = [(x[:-k] * x[k:]).sum() if k < 500 else 0.0 for k in lags]
    assert np.allclose(corr.autocov(x, lags), direct)


def test_exponential_memory_is_recovered():
    paths, clipped = worm_like_paths()
    assert clipped == 0
    num, cnt = np.zeros(len(corr.KS)), np.zeros(len(corr.KS))
    for theta in paths:
        a, b = corr.direction_sums(np.column_stack([np.cos(theta), np.sin(theta)]))
        num, cnt = num + a, cnt + b
    c, u = num / cnt, corr.KS * corr.H_M
    inside = u <= 3 * ELL
    assert np.abs(c[inside] - np.exp(-u[inside] / ELL)).max() < 0.04
    i0, i1 = int(np.argmax(c < 0.5)), int(np.flatnonzero(c > 0.05)[-1])
    fits = autocorr.tail_fits(u, c[None], i0, i1)
    assert abs(fits["exp"][0][0] - ELL) < 0.15 * ELL and fits["exp"][2][0] < fits["power"][2][0]  # the exponential wins on an exponential


def test_predicted_msd_on_a_worm_like_chain():
    u = corr.KS * corr.H_M
    c = np.exp(-u / ELL)
    ks = corr.KS[corr.KS <= 3000]
    s = ks * corr.H_M
    exact = 2 * ELL ** 2 * (s / ELL - 1 + np.exp(-s / ELL))  # the continuum MSD of the worm-like chain
    assert np.abs(autocorr.predicted_msd(c, ks) / exact - 1).max() < 0.02
    paths, _ = worm_like_paths(seed=2)
    msd = np.mean([corr.msd_sums(np.column_stack(asymptotic.route_points(th)[:2]), ks)[0] / (STEPS + 1 - ks) for th in paths], axis=0)
    assert np.abs(msd[s <= 4 * ELL] / exact[s <= 4 * ELL] - 1).max() < 0.1  # the simulated routes follow it too


def test_oscillation_and_crossing():
    lags = np.arange(1, 301)
    f = autocorr.velocity_features(lags, np.cos(2 * np.pi * lags / 24) * np.exp(-lags / 200))
    assert abs(f["first_zero"] - 6) < 0.5 and f["first_min"][0] == 12 and f["next_max"][0] == 24


def test_tail_start_and_support():
    assert autocorr.first_below(np.array([0.9, 0.6, 0.4, 0.2]), 0.5) == 2
    assert autocorr.kept(np.array([500, 300, 99, 120])) == 2 and autocorr.kept(np.array([500, 300])) == 2


def test_tail_forms_extend_the_measured_memory():
    c = np.exp(-corr.KS[:40] * corr.H_M / ELL)
    tail = {"exp": {"intercept": 0.0, "ell_m": {"value": ELL}}, "power": {"intercept": -1.0, "beta": {"value": 0.7}}}
    n = 3 * corr.KS[39]
    k, u = np.arange(n + 1), np.arange(n + 1) * corr.H_M
    last = corr.KS[39]
    got = {f: asymptotic.extended_c(c, f, tail, n) for f in asymptotic.FORMS}
    assert all(abs(g[0] - 1) < 1e-12 and abs(g[last] - c[-1]) < 1e-12 for g in got.values())  # the measured part is shared
    assert np.allclose(got["exp"][last + 1:], np.exp(-u[last + 1:] / ELL))
    assert np.allclose(got["power"][last + 1:], np.exp(-1.0) * u[last + 1:] ** -0.7) and np.all(got["none"][last + 1:] == 0)
    assert np.allclose(autocorr.msd_from_c(np.ones(5)), (np.arange(5) * corr.H_M) ** 2)  # no turn: ballistic


def test_clock_expectation_of_a_ballistic_route(monkeypatch):
    monkeypatch.setattr(asymptotic, "T_SYN_S", 20000)
    monkeypatch.setattr(asymptotic, "LAGS", np.array([10, 100, 1000]))
    clocks = [np.full(5000, 5.0, np.float16) for _ in range(10)]
    table = autocorr.msd_from_c(np.ones(3000))[None]
    got = asymptotic.clock_expectation(table, clocks, 3, 0)[:, 0]
    assert np.allclose(got, (5.0 * np.array([10, 100, 1000])) ** 2)  # Delta S = 5 tau, M_R = s^2


def test_stream_leaves_out_the_pieces_with_cell_minus_one(tmp_path):
    rng = np.random.default_rng(0)
    for i in range(2):
        np.savez(tmp_path / f"chunk_{i}.npz", flight_id=np.arange(4) + 4 * i, X=rng.normal(size=(4, 3)))
    files = sorted(tmp_path.glob("chunk_*.npz"))
    make = lambda z: (z["X"], np.ones((len(z["X"]), 2), bool))
    cell = np.array([0, -1, 1, 1, -1, 0, 1, -1])
    M, flights = autocorr.stream(files, cell, make)
    X = np.vstack([np.load(f)["X"] for f in files])
    assert np.allclose(M, [X[cell == c].sum(0) for c in (0, 1)]) and flights.tolist() == [5, 5]


def test_tail_window_long_memory_never_below_start():
    """C that never falls below TAIL_START (plain routes): the tail is the decay seen, down to the minimum of C, not the rise after it."""
    c = np.array([0.99, 0.9, 0.8, 0.7, 0.65, 0.66, 0.75])
    low = c - 0.05
    assert autocorr.first_below(c, autocorr.TAIL_START) is None
    assert autocorr.tail_window(c, low) == (2, 4)  # first below (1 + 0.65) / 2 = 0.825 is index 2; the minimum is index 4
    d = np.array([0.99, 0.8, 0.4, 0.2, 0.1])  # as before when C does fall below TAIL_START: from index 2 to the last lag with band above 0
    assert autocorr.tail_window(d, d - 0.15) == (2, 3)


def test_tail_window_ends_at_the_minimum_when_c_rises_again():
    """C falls below TAIL_START, reaches a minimum with the band still above 0, then rises (selection at long lags): the tail stops at the minimum."""
    c = np.array([0.99, 0.8, 0.5, 0.4, 0.45, 0.6, 0.59])
    low = c - 0.1
    assert autocorr.first_below(c, autocorr.TAIL_START) is not None
    assert autocorr.tail_window(c, low) == (autocorr.first_below(c, autocorr.TAIL_START), 3)


def test_regime_break_ends_where_c_leaves_the_exponential():
    u = np.arange(1, 21) * 1000.0
    c = np.exp(-u / 10_000)
    c[15:] *= np.exp(-(u[15:] - u[14]) / 2000)  # C falls faster from u[15] on
    assert autocorr.regime_break(u, c, 2) == 14
    assert autocorr.regime_break(u, np.exp(-u / 10_000), 2) == len(u) - 1
