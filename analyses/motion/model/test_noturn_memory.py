import numpy as np

from analyses.motion.model import autocorr, noturn_memory as nm

H = nm.H_M


def polyline(theta, step=500.0):
    """Coarse polyline (cs, cx, cy) with a point every `step` m and the headings theta (one per step, resampling at H follows)."""
    n = len(theta)
    cx = np.r_[0, np.cumsum(step * np.cos(theta))]
    cy = np.r_[0, np.cumsum(step * np.sin(theta))]
    return np.arange(n + 1) * step, cx, cy


def curve(stretches):
    S = sum(c * ok for c, ok in stretches)
    N = sum(ok.astype(float) for _, ok in stretches)
    return S / np.maximum(N, 1), N


def test_straight_line_is_one():
    cs, cx, cy = polyline(np.full(400, 0.7))  # 200 km
    c, ok = nm.stretch_c(nm.tangents(cs, cx, cy))
    assert ok.sum() > 20 and np.allclose(c[ok], 1.0)


def test_wormlike_recovers_ell():
    ell, n, rng = 20_000.0, 1600, np.random.default_rng(3)  # headings do a random walk, C = exp(-u / ell) at steps of H
    sig = np.sqrt(2 * H / ell)
    st = []
    for _ in range(300):
        th = np.cumsum(rng.normal(0, sig, n))
        st.append(nm.stretch_c(nm.tangents(*polyline(th, step=H))))  # 250 m steps
    c, N = curve(st)
    u = nm.U
    ok = (N > 0) & (u < 3 * ell)
    assert np.allclose(c[ok][:5], np.exp(-u[ok][:5] / ell), atol=0.03)
    i0 = autocorr.first_below(c[ok], 0.5)
    fit = autocorr.tail_fits(u[ok], c[ok][None], i0, ok.sum() - 1)
    assert abs(fit["exp"][0][0] / ell - 1) < 0.1


def out_and_back():
    leg = 20_000.0
    n = int(2 * leg / 500)
    theta = np.r_[np.zeros(n // 2), np.full(n // 2, np.pi)]
    return nm.tangents(*polyline(theta)), leg


def test_cut_at_turnback():
    T, leg = out_and_back()
    k = int(np.flatnonzero(nm.U == nm.U[np.argmin(abs(nm.U - 30_000))])[0])
    c_all, ok = nm.stretch_c(T)
    assert ok[k] and c_all[k] < -0.9  # at 30 km every pair has one point on each leg
    runs = nm.runs_noturn(len(T), [leg])
    assert len(runs) == 2 and all(y - x > 70 for x, y in runs)
    st = [nm.stretch_c(T[x:y]) for x, y in runs]
    c, N = curve(st)
    k10 = int(np.flatnonzero(nm.U == nm.U[np.argmin(abs(nm.U - 10_000))])[0])
    assert N[k10] == 2 and abs(c[k10] - 1) < 1e-9
    assert N[k] == 0  # 30 km does not fit in a 18.5 km run


def test_straddle_and_ahead():
    T, leg = out_and_back()
    sh = nm.straddle_share(len(T), [leg])
    k = int(np.flatnonzero(nm.U == nm.U[np.argmin(abs(nm.U - 10_000))])[0])
    assert abs(sh[k] - 10_000 / (2 * leg - 10_000)) < 0.02  # i in (leg - 10 km, leg] of the 30 km of pair starts
    a = nm.next_ahead(2 * leg, [leg], m=4)  # points at 5, 15, 25, 35 km
    assert np.allclose(a[:2], [15_000, 5_000]) and np.isnan(a[2:]).all()
