import numpy as np

from analyses.motion.model import autocorr, noturn_memory as nm, turn_decomp as td
from analyses.motion.unified import turnbacks as tbm

H = nm.H_M


def polyline(theta, step=500.0):
    n = len(theta)
    return np.arange(n + 1) * step, np.r_[0, np.cumsum(step * np.cos(theta))], np.r_[0, np.cumsum(step * np.sin(theta))]


def legs(lengths_km):
    """Straight legs joined by exact reversals: heading 0, pi, 0, ..."""
    th = np.concatenate([np.full(int(L * 1000 / 500), np.pi * (i % 2)) for i, L in enumerate(lengths_km)])
    tb = np.cumsum(np.array(lengths_km[:-1]) * 1e3)
    return polyline(th), tb


def one(S, N, P, A, F, M):
    return td.derive(S[None], N[None], P[None], A[None], F[None], np.asarray(M, float)[None])


def test_out_and_back_exact():
    (cs, cx, cy), tb = legs([20, 20])
    T = nm.tangents(cs, cx, cy)
    S, N, P, A, ok = td.decomp(T, tb)
    assert ok.sum() > 15
    c = td.derive(S[None], N[None], P[None], A[None], ok[None].astype(float), np.array([[-1.0, 1]]))
    m = ok
    assert np.allclose(c["C_0"][0][m & (N[0] > 0)], 1.0)
    assert np.allclose(c["C_1"][0][m & (N[1] > 0)], -1.0)
    assert np.allclose(c["C_all"][0][m], c["C_sum"][0][m], atol=1e-12)
    assert np.allclose(c["C_all"][0][m], np.array([nm.stretch_c(T)[0]])[0][m])  # own mean = stretch_c
    k30 = int(np.flatnonzero(nm.U == nm.U[np.argmin(abs(nm.U - 30_000))])[0])
    assert np.isclose(P[1, k30], 1.0) and np.isclose(c["p_0"][0][k30], 0.0)  # at 30 km every pair has one point on each leg


def test_prediction_exact_on_reversal_legs():
    (cs, cx, cy), tb = legs([10, 10, 10, 10])  # three exact reversals, 40 km
    T = nm.tangents(cs, cx, cy)
    S, N, P, A, ok = td.decomp(T, tb)
    c = td.derive(S[None], N[None], P[None], A[None], ok[None].astype(float), np.array([[3 * np.cos(np.pi), 3.0]]))
    m = ok & (N[0] > 0)
    assert m.sum() > 10 and (P[3:].sum(0)[ok] > 0).any()  # the n = 3 class is there
    assert np.allclose(c["C_pred"][0][m], c["C_all"][0][m], atol=1e-12)
    assert np.allclose(c["C_sum"][0][ok], c["C_all"][0][ok], atol=1e-12)
    # tb_ang from the detector are +-pi here: cos = -1
    ang = tbm.turnbacks(cx, cy, 3000.0, 120.0)[1]
    assert len(ang) == 3 and np.allclose(np.cos(ang), -1)


def test_decomp_matches_straddle_and_stretch_c():
    rng = np.random.default_rng(5)
    th = np.cumsum(rng.normal(0, 0.15, 800))
    cs, cx, cy = polyline(th)
    T = nm.tangents(cs, cx, cy)
    tb = np.sort(rng.uniform(1000, cs[-1] - 1000, 4))
    S, N, P, A, ok = td.decomp(T, tb)
    c, ok2 = nm.stretch_c(T)
    assert (ok == ok2).all() and np.allclose(A[ok], c[ok])
    sh = nm.straddle_share(len(T), tb)
    assert np.allclose(1 - P[0][ok], sh[ok])
    assert np.allclose(P.sum(0)[ok], 1.0)
    assert np.allclose(S.sum(0)[ok] / N.sum(0)[ok], c[ok])


def test_turnbacks_primitives_equal():
    rng = np.random.default_rng(1)
    th = np.cumsum(rng.normal(0, 0.6, 500))
    cs, cx, cy = polyline(th)
    for thr in (90.0, 120.0, 150.0):
        s, a, _ = tbm.turnbacks(cx, cy, 3000.0, thr)
        s2, a2 = td.flight_turnbacks(cx, cy, (thr,))[thr]
        assert np.array_equal(s, s2) and np.array_equal(a, a2)


def test_cohort_straight_line_is_one():
    cs, cx, cy = polyline(np.full(400, 0.7))  # 200 km
    T = nm.tangents(cs, cx, cy)
    c, ok = td.cohort_c(T)
    assert ok.sum() > 20 and np.allclose(c[ok], 1.0)
    assert 20 in td.KS_COH and 160 in td.KS_COH


def test_crossing():
    u = np.array([1.0, 2.0, 3.0])
    assert np.isclose(td.crossing(u, [1.0, 0.5, -0.5], 0.0), 2.5)
    assert np.isclose(td.crossing(u, [0.0, 0.04, 0.1], 0.05, below=False), 2.0 + (0.05 - 0.04) / 0.06)
    assert np.isnan(td.crossing(u, [1.0, 0.9, 0.8], 0.0))


def test_accum_end_to_end_out_and_back(monkeypatch):
    monkeypatch.setattr(autocorr, "MIN_FLIGHTS", 1)  # nm.summarize keeps the lags with MIN_FLIGHTS flights
    (cs, cx, cy), tb = legs([30, 30])
    acc = td.Accum(classes_km=((10, 20), (20, 40)))
    for p in range(4):
        acc.add(p, cs, cx, cy, tb, np.array([np.pi]))
    res = td.finish(acc, min_flights=1, n_boot=5)
    d = res["decomp_thr120_cache"]
    c = d["curves"]
    u = np.array(d["u_m"])
    i = int(np.argmin(abs(u - 10_000)))
    assert np.isclose(c["C_0"]["value"][i], 1.0) and np.isclose(c["C_1"]["value"][i], -1.0)
    assert d["check"]["max_abs_dev_C_vs_sum_pnCn"] < 1e-12
    assert np.isclose(d["m"]["value"], -1.0)
    assert np.isclose(res["threshold"]["120"]["rate_per_100km"], 100 / 60.0)  # one turn-back in 60 km
    assert res["cohorts"]["20-40"]["n_stretches"] == 8  # two 28.5 km legs per flight, 4 flights
    assert np.allclose(np.array(res["cohorts"]["20-40"]["C"]["value"]), 1.0)
