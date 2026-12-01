"""Per-piece sums over the increments of the objects of objects.py, at the lags of the groups analyses.

For an object x sampled at 1 s over N fixes and a lag tau <= N - 1, the increments are x[t + tau] - x[t] for every
start t (overlapping): n = N - tau of them. Per piece and object: the sum of |d|^2, the sums of |d / v|^q for Q
(v = L / T of the piece), and at HIST_TAUS the histogram of log10(|d| / v) on fixed bins.
"""

import numpy as np

from analyses.motion.decomposition.objects import OBJECTS

# Lags of groups/longlags.LONG_LAGS (tamsd.LAGS to 1000 s, then the same geometric step to about 25 000 s), copied.
TAU_MAX = 1000  # s: end of the base grid, as groups/tamsd.py
_BASE = np.unique(np.r_[np.round(np.geomspace(1, 1000, 35)).astype(int) * 10, 100, 1000])
LAGS = np.unique(np.r_[_BASE[_BASE <= TAU_MAX],
                       np.round(TAU_MAX * (TAU_MAX ** (1 / 34)) ** np.arange(1, 17) / 10).astype(int) * 10])
Q = np.array([0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4])  # why: plan "Beyond H", q up to 4 because high moments rest on few events
HIST_TAUS = (60, 300, 1200, 3600)  # s; why: the lags of the distributions of the plan
HIST_LO, HIST_W, N_BINS = -2.0, 0.05, 160  # log10(|d| / v) from -2 to 6; the end bins hold what lies beyond
# why: |d| / v is a time, at most a few times tau (about 1e5 s at tau = 3600 s); 1e-2 s is a still object


def increments(x, tau):
    """|x[t + tau] - x[t]| over every start t; x is (N,) or (N, 2)."""
    d = x[tau:] - x[:-tau]
    return np.abs(d) if d.ndim == 1 else np.hypot(d[:, 0], d[:, 1])


def moments(a, q=None):
    """sum of a ** q for q in Q, from sqrt(a), a and a few products; for another list `q`, the powers."""
    if q is not None:
        return np.array([(a ** x).sum() for x in q])
    s, a2 = np.sqrt(a), a * a
    return np.array([s.sum(), a.sum(), (a * s).sum(), a2.sum(), (a2 * s).sum(), (a2 * a).sum(), (a2 * a * s).sum(),
                     (a2 * a2).sum()])


def histogram(a):
    """Counts of log10(a) on the fixed bins; values outside go to the end bins."""
    k = np.floor((np.log10(np.maximum(a, 1e-12)) - HIST_LO) / HIST_W).astype(int)
    return np.bincount(np.clip(k, 0, N_BINS - 1), minlength=N_BINS)


def piece_sums(objects, v, names=OBJECTS, q=None):
    """The sums of a piece, for the objects `names` of the dict `objects`, at every lag of LAGS (zeros past the piece):
    n (n_lags), sum2 (objects, n_lags), sumq (objects, Q, n_lags), hist (objects, HIST_TAUS, N_BINS); `q` replaces Q in sumq."""
    n_fixes = len(objects[names[0]])
    n = np.where(LAGS <= n_fixes - 1, n_fixes - LAGS, 0)
    sum2 = np.zeros((len(names), len(LAGS)))
    sumq = np.zeros((len(names), len(Q if q is None else q), len(LAGS)))
    hist = np.zeros((len(names), len(HIST_TAUS), N_BINS), np.int64)
    for i, name in enumerate(names):
        x = objects[name]
        for j in np.flatnonzero(n > 0):
            d = increments(x, int(LAGS[j]))
            sum2[i, j] = (d * d).sum()
            sumq[i, :, j] = moments(d / v, q)
        for j, tau in enumerate(HIST_TAUS):
            if tau <= n_fixes - 1:
                hist[i, j] = histogram(increments(x, tau) / v)
    return n, sum2, sumq, hist
