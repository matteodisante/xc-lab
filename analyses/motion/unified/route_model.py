"""The route model of the unified model of motion: heading theta(s) = phi(s) + delta(s) in arc length s, pure functions.

Detours delta: d delta = -kappa D sin(delta) ds + sqrt(2 D) dW, D = 1 / (kappa ell_d); stationary law von Mises(kappa).
C_delta(u) = Re E[exp(i (delta_u - delta_0))] is computed exactly from the backward generator in the Fourier basis
e^{i n delta}, |n| <= NMAX:  L e^{i n delta} = -D n^2 e^{i n delta} - (kappa D n / 2) (e^{i (n+1) delta} - e^{i (n-1) delta}),
C_delta(u) = Re sum_n [expm(u L) e_1]_n E[e^{i (n-1) delta}],  E[e^{i m delta}] = I_m(kappa) / I_0(kappa).

Course phi: free wander with memory length c L (factor exp(-u / (c L)) in C) and K turn points (K = 0, 1, 2, 3 for Dist libre, 1 pt,
2 pts, 3 pts) that cut the route length L of the piece into K + 1 legs whose fractions are Dirichlet(a, ..., a) (a -> infinity: equal
legs; a = 1: independent uniform positions; a < 1: very unequal legs). Each turn point is a turn-back with probability p, whose angle
has E[cos psi] = m_psi, else nothing; the factor of one crossed turn point is f = (1 - p) + p m_psi. For a piece of length L
C_phi(u | L, K) = exp(-u / (c L)) * E over the positions of the mean over s in [0, L - u] of f^(number of turn points in (s, s + u]).
With x = u / L the second factor depends on (x, K, a) only: for a set of positions the mean over s is exact (`crossing_lengths`, the
lengths of the intervals of s with n crossings); the expectation over the positions is a mean over fixed quasi-random draws (a scrambled
Sobol set mapped through the inverse gamma law, the same draws at every a, so the cost is smooth in a), tabulated on a grid of x
(`table`) and interpolated linearly.

C(u) = C_delta(u) C_phi(u | L, K) (delta and phi independent); a cohort takes the mean over its pieces weighted by their pair counts.
"""

from functools import lru_cache

import numpy as np
from scipy.linalg import expm
from scipy.special import gammaincinv, ive
from scipy.stats import qmc

NMAX = 40  # Fourier modes |n| <= NMAX of the detour operator; why: plan (tridiagonal 81 x 81), checked against NMAX = 80 in the tests
KMAX = 3  # turn points of the most constrained declared type (Dist 3 pts)
TYPE_K = {"Dist libre": 0, "Dist 1 pt": 1, "Dist 2 pts": 2, "Dist 3 pts": 3}
PSI_FALLBACK_DEG = (120.0, 180.0)  # |psi| uniform on this interval when the measured turn-back law is not available


def m_psi_uniform(lo_deg=PSI_FALLBACK_DEG[0], hi_deg=PSI_FALLBACK_DEG[1]):
    """E[cos psi] for |psi| uniform on [lo, hi] degrees."""
    lo, hi = np.radians(lo_deg), np.radians(hi_deg)
    return float((np.sin(hi) - np.sin(lo)) / (hi - lo))


def m_psi_histogram(edges_deg, counts):
    """E[cos psi] of a histogram of |psi| (bin edges in degrees, counts), the angle taken at the centre of each bin."""
    centre = np.radians(0.5 * (np.asarray(edges_deg[:-1], float) + np.asarray(edges_deg[1:], float)))
    w = np.asarray(counts, float)
    return float(np.sum(w * np.cos(centre)) / np.sum(w))


# ---- detours ------------------------------------------------------------------------------------------------------------------

def a_squared(kappa):
    """The plateau of C_delta: (I_1(kappa) / I_0(kappa))^2."""
    return float((ive(1, kappa) / ive(0, kappa)) ** 2)


def generator(kappa, ell_d, nmax=NMAX):
    """The matrix of the backward generator on e^{i n delta}, n = -nmax .. nmax (column n holds the image of e^{i n delta})."""
    n = np.arange(-nmax, nmax + 1)
    D = 1.0 / (kappa * ell_d)
    M = np.diag(-D * n.astype(float) ** 2)
    up = -kappa * D * n[:-1] / 2.0  # coefficient of e^{i (n+1) delta} in the image of e^{i n delta}
    down = kappa * D * n[1:] / 2.0  # coefficient of e^{i (n-1) delta}
    M[np.arange(1, len(n)), np.arange(len(n) - 1)] += up
    M[np.arange(len(n) - 1), np.arange(1, len(n))] += down
    return M, n


def c_delta(u, kappa, ell_d, nmax=NMAX, exact_expm=False):
    """C_delta(u) at the lags u (m) for kappa and ell_d (m). `exact_expm` uses scipy's matrix exponential at every lag (slow reference);
    the default diagonalises the generator once."""
    u = np.asarray(u, float)
    M, n = generator(kappa, ell_d, nmax)
    w = ive(np.abs(n - 1), kappa) / ive(0, kappa)  # E[e^{i (n - 1) delta}]
    e1 = (n == 1).astype(float)
    if exact_expm:
        return np.array([float(np.real(w @ (expm(M * x) @ e1))) for x in np.atleast_1d(u)]).reshape(u.shape)
    lam, V = np.linalg.eig(M)
    a = np.linalg.solve(V, e1.astype(complex))
    b = w @ V
    return np.real(np.exp(np.multiply.outer(u, lam)) @ (a * b))


def c_delta_small(u, kappa, ell_d):
    """The small-fluctuation limit (kappa >> 1, an Ornstein-Uhlenbeck delta of variance 1 / kappa and relaxation length ell_d)."""
    return np.exp(-(1.0 / kappa) * (1.0 - np.exp(-np.asarray(u, float) / ell_d)))


# ---- course -------------------------------------------------------------------------------------------------------------------

N_DRAWS = 2048  # Dirichlet draws per table (2^11); why: the error of the mean of C_phi is below 3e-3 (checked against the independent-uniform closed form)
DRAW_SEED = 20261208
X_GRID = np.unique(np.r_[0.0, np.geomspace(1e-5, 0.05, 30), np.linspace(0.05, 1.0, 96)])  # u / L; why: dense where the lobes and kinks are
_U = None


def draws_uniform():
    global _U
    if _U is None:
        _U = qmc.Sobol(d=KMAX + 1, scramble=True, seed=DRAW_SEED).random_base2(int(np.log2(N_DRAWS)))
        _U = np.clip(_U, 1e-12, 1 - 1e-12)
    return _U


def positions(a, K, nd=N_DRAWS):
    """Turn-point positions (fractions of L) of nd draws: (nd, KMAX), the points beyond K are -1 (absent). a = inf gives equal legs."""
    t = np.full((1 if np.isinf(a) else nd, KMAX), -1.0)
    if K == 0:
        return t
    if np.isinf(a):
        t[0, :K] = np.arange(1, K + 1) / (K + 1.0)
        return t
    g = gammaincinv(a, draws_uniform()[:nd, :K + 1])
    t[:, :K] = np.cumsum(g / g.sum(1, keepdims=True), 1)[:, :K]
    return t


def crossing_lengths(x, t):
    """For positions t (nd, k <= KMAX) (fractions of L, -1 for an absent point) and the lags x = u / L (nx,): the lengths (in units of L) of
    the s in [0, 1 - x] for which the window (s, s + x] holds n turn points, n = 0 .. k: (nd, nx, k + 1)."""
    x = np.asarray(x, float)[None, :]
    M = np.maximum(1.0 - x, 0.0)  # (1, nx)
    nd, nx = t.shape[0], x.shape[1]
    tt = t[:, None, :]  # (nd, 1, KMAX)
    lo = np.clip(tt - x[..., None], 0.0, M[..., None])
    hi = np.clip(tt, 0.0, M[..., None])
    bp = np.sort(np.concatenate([np.zeros((nd, nx, 1)), np.broadcast_to(M[..., None], (nd, nx, 1)), lo, hi], -1), -1)
    seg = np.diff(bp, axis=-1)
    mid = 0.5 * (bp[..., 1:] + bp[..., :-1])
    cross = (mid[..., None] >= (tt - x[..., None])[..., None, :]) & (mid[..., None] < tt[..., None, :])
    n = cross.sum(-1)
    out = np.zeros((nd, nx, t.shape[1] + 1))
    for j in range(t.shape[1] + 1):
        out[..., j] = np.where(n == j, seg, 0.0).sum(-1)
    return out


@lru_cache(maxsize=24)
def table(a):
    """T[K, n, j] = E over the positions of (length of s with n crossings) / (1 - x_j), x_j = X_GRID[j]; 0 at x = 1. (KMAX + 1)^2 x nx."""
    TT = np.zeros((KMAX + 1, KMAX + 1, len(X_GRID)))
    M = 1.0 - X_GRID
    TT[0, 0] = np.where(M > 0, 1.0, 0.0)
    for K in range(1, KMAX + 1):
        lengths = crossing_lengths(X_GRID, positions(a, K)[:, :K]).mean(0)  # (nx, K + 1)
        TT[K, :K + 1] = np.where((M > 0)[:, None], lengths / np.where(M > 0, M, 1.0)[:, None], 0.0).T
    return TT


def geometry(u, L, K):
    """Interpolation of x = u / L on X_GRID for pieces (L, K) at the lags u: flat index into the table of K, weight, x (P, nu)."""
    x = np.asarray(u, float)[None, :] / np.asarray(L, float)[:, None]
    xc = np.clip(x, 0.0, 1.0)
    idx = np.clip(np.searchsorted(X_GRID, xc, side="right") - 1, 0, len(X_GRID) - 2)
    w = (xc - X_GRID[idx]) / (X_GRID[idx + 1] - X_GRID[idx])
    return {"flat": np.asarray(K)[:, None] * len(X_GRID) + idx, "w": w, "x": x}


def turn_factor(p, m_psi):
    """The factor of one crossed turn point."""
    return (1.0 - p) + p * m_psi


def c_phi(u, L, K, c, p, m_psi, a, geo=None, ell0=0.0):
    """C_phi(u | L, K) for the pieces (L, K) at the lags u: (P, nu). The wander factor is exp(-u / ell_phi) with ell_phi = ell0 + c L
    (ell0 = 0: c L; c = 0: the constant ell0); c = inf: no wander."""
    geo = geometry(u, L, K) if geo is None else geo
    f = turn_factor(p, m_psi)
    Tf = np.tensordot(f ** np.arange(KMAX + 1), table(float(a)), axes=(0, 1)).ravel()  # (K, x) -> the mean over s of f^n, per K and grid point
    mean = (1 - geo["w"]) * Tf.take(geo["flat"]) + geo["w"] * Tf.take(geo["flat"] + 1)
    if np.isinf(c):
        return mean
    if ell0 == 0.0:
        return np.exp(-geo["x"] / c) * mean
    return np.exp(-np.asarray(u, float)[None, :] / (ell0 + c * np.asarray(L, float)[:, None])) * mean


def cohort_model(u, kappa, ell_d, c, p, m_psi, a, geo, L, weights):
    """The cohort C(u) of a class: C_delta(u) times the mean of C_phi over the pieces with weights (P, nu) (their pair counts)."""
    cphi = c_phi(u, L, None, c, p, m_psi, a, geo=geo)
    return c_delta(u, kappa, ell_d) * (weights * cphi).sum(0) / np.maximum(weights.sum(0), 1e-300)


# ---- detours with kappa depending on the piece -----------------------------------------------------------------------------------

KAPPA_CLIP = (0.05, 300.0)
LOG_STEP = 0.12  # grid step of log kappa for the interpolation of C_delta; why: the interpolation error is below 2e-3 (tested)


def nmax_for(kappa):
    """Number of Fourier modes enough for kappa (the stationary law has width 1 / sqrt(kappa)); 40 from kappa ~ 100 on."""
    return int(min(NMAX, max(10, np.ceil(6 + 3.5 * np.sqrt(kappa)))))


def c_delta_fast(u, kappa, ell_d):
    """C_delta with the number of modes adapted to kappa (same as c_delta to < 1e-6)."""
    return c_delta(u, kappa, ell_d, nmax=nmax_for(kappa))


def c_delta_pieces(u, kappas, ell_d):
    """C_delta(u) for each of several kappas (B,): (B, nu). Computed on a grid of log kappa (step LOG_STEP) and interpolated linearly."""
    k = np.clip(np.asarray(kappas, float), *KAPPA_CLIP)
    lk = np.log(k)
    lo, hi = lk.min(), lk.max()
    if hi - lo < 1e-9:
        return np.tile(c_delta_fast(u, float(k[0]), ell_d), (len(k), 1))
    g = max(2, int(np.ceil((hi - lo) / LOG_STEP)) + 1)
    grid = np.linspace(lo, hi, g)
    table_ = np.stack([c_delta_fast(u, float(np.exp(x)), ell_d) for x in grid])
    pos = (lk - lo) / (hi - lo) * (g - 1)
    i = np.clip(np.floor(pos).astype(int), 0, g - 2)
    w = (pos - i)[:, None]
    return (1 - w) * table_[i] + w * table_[i + 1]


# ---- course of the whole flight, seen by a piece (v3) -------------------------------------------------------------------------------

N3 = 2048  # Dirichlet draws of the v3 tables (the Sobol set of 2^11)
D_GRID = np.unique(np.r_[0.0, np.geomspace(1e-4, 0.02, 12), np.linspace(0.02, 1.0, 50)])  # window length in fractions of the flight
PHI_GRID = np.linspace(0.0, 1.0, 101)  # window start in fractions of the flight


@lru_cache(maxsize=24)
def table3(a):
    """G[K, n, i, j] = P(n of the K turn points of a flight lie in the window (phi_j, phi_j + delta_i]) and H = integral of G over phi (trapezoid),
    for Dirichlet(a) legs, over D_GRID x PHI_GRID: arrays (KMAX + 1, KMAX + 1, nd, nphi)."""
    nd, nphi = len(D_GRID), len(PHI_GRID)
    G = np.zeros((KMAX + 1, KMAX + 1, nd, nphi))
    G[0, 0] = 1.0
    ph, dl = PHI_GRID[None, None, :], D_GRID[None, :, None]
    for K in range(1, KMAX + 1):
        t = positions(a, K, N3)[:, :K]
        N = np.zeros((t.shape[0], nd, nphi), np.int8)
        for k in range(K):
            tk = t[:, k][:, None, None]
            N += (tk > ph) & (tk <= ph + dl)
        for n in range(K + 1):
            G[K, n] = (N == n).mean(0)
    h = PHI_GRID[1] - PHI_GRID[0]
    H = np.concatenate([np.zeros(G.shape[:-1] + (1,)), np.cumsum(0.5 * (G[..., 1:] + G[..., :-1]) * h, -1)], -1)
    return G, H


def geometry3(u, L, K, f0, f1):
    """Interpolation indices of a piece (route length L, K turn points on its flight, covering the flight fractions f0..f1) at the lags u:
    flat indices into H of the window ends, their weights, 1 / (w - delta). All arrays (P, nu) except the first-end ones (P,)."""
    u = np.asarray(u, float)[None, :]
    L, f0, f1 = (np.asarray(x, float)[:, None] for x in (L, f0, f1))
    w = np.maximum(f1 - f0, 1e-9)
    delta = np.minimum(u * w / L, w)
    ok = (L > u) & (w - delta > 1e-9)
    nd, nphi = len(D_GRID), len(PHI_GRID)
    i = np.clip(np.searchsorted(D_GRID, delta, side="right") - 1, 0, nd - 2)
    wd = (delta - D_GRID[i]) / (D_GRID[i + 1] - D_GRID[i])
    h = PHI_GRID[1] - PHI_GRID[0]

    def phi_index(phi):
        phi = np.clip(phi, 0.0, 1.0)
        j = np.clip(np.floor(phi / h).astype(int), 0, nphi - 2)
        return j, phi / h - j

    ja, ta = phi_index(np.broadcast_to(f0, delta.shape))
    jb, tb = phi_index(np.maximum(f1 - delta, f0))
    base = np.asarray(K)[:, None] * nd + i  # (K, i) block; row stride nphi
    return {"ia": (base * nphi + ja).astype(np.int64), "ta": ta, "ib": (base * nphi + jb).astype(np.int64), "tb": tb, "wd": wd,
            "inv": np.where(ok, 1.0 / np.where(ok, w - delta, 1.0), 0.0), "nphi": nphi, "nd": nd}


def c_phi3(geo, p, m_psi, a):
    """C_phi of the pieces at the lags of `geo` (P, nu): the mean over the window start of f^N, f = 1 - p + p m_psi (1 if p = 0)."""
    f = turn_factor(p, m_psi)
    if f == 1.0:
        return np.ones(geo["inv"].shape)
    G, H = table3(float(a))
    Hf = np.tensordot(f ** np.arange(KMAX + 1), H, axes=(0, 1)).ravel()  # (K, nd, nphi) flattened

    def at(idx, t):
        nxt = len(D_GRID) * geo["nphi"]
        v0 = (1 - t) * Hf.take(idx) + t * Hf.take(idx + 1)
        v1 = (1 - t) * Hf.take(idx + geo["nphi"]) + t * Hf.take(idx + geo["nphi"] + 1)
        return (1 - geo["wd"]) * v0 + geo["wd"] * v1

    c = (at(geo["ib"], geo["tb"]) - at(geo["ia"], geo["ta"])) * geo["inv"]
    return np.where(geo["inv"] > 0, c, 1.0)  # empty window (a piece of zero width on the flight, or lag beyond L): no turn point crossed


# ---- v4: the turn-back probability depends on the flight length -------------------------------------------------------------------------

LREF_P = 8e4  # m; p_i = p0 (L_F / 80 km)^g in the power form


def p_of_LF(LF, par):
    """Turn-back probability of flights of route length LF (m), array or float. par["form"] = "power": min(1, p0 (LF / 80 km)^g);
    "threshold": p_hi if LF >= L_star else 0."""
    LF = np.asarray(LF, float)
    if par["form"] == "power":
        return np.minimum(1.0, par["p0"] * (LF / LREF_P) ** par["g"])
    if par["form"] == "threshold":
        return np.where(LF >= par["L_star"], par["p_hi"], 0.0)
    raise ValueError(par["form"])


def c_phi3_stack(geo, a):
    """The window statistics of the pieces for each number n of crossed turn points: P[n] = mean over the window start of P(N = n), as c_phi3
    interpolates it: (KMAX + 1, P, nu). They depend on (geo, a) only; C_phi = sum_n f^n P[n]."""
    _, H = table3(float(a))
    inv = geo["inv"]
    out = np.zeros((KMAX + 1,) + inv.shape)
    for n in range(KMAX + 1):
        Hn = H[:, n].ravel()  # (K, nd, nphi) flattened

        def at(idx, t):
            v0 = (1 - t) * Hn.take(idx) + t * Hn.take(idx + 1)
            v1 = (1 - t) * Hn.take(idx + geo["nphi"]) + t * Hn.take(idx + geo["nphi"] + 1)
            return (1 - geo["wd"]) * v0 + geo["wd"] * v1

        out[n] = np.where(inv > 0, (at(geo["ib"], geo["tb"]) - at(geo["ia"], geo["ta"])) * inv, 1.0 if n == 0 else 0.0)
    return out


def c_phi3_pieces(geo, p, m_psi, a, stack=None):
    """c_phi3 with a turn-back probability per piece: p (P,); f_i = 1 - p_i + p_i m_psi, C_phi = sum_n f_i^n P[n]. `stack` = c_phi3_stack(geo, a),
    to be reused when only p changes."""
    stack = c_phi3_stack(geo, a) if stack is None else stack
    f = turn_factor(np.asarray(p, float), m_psi)[:, None]
    return sum(f ** n * stack[n] for n in range(KMAX + 1))
