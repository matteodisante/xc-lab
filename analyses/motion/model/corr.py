"""Per-piece sums of the autocorrelations of the motion, from the objects of decomposition/objects.py.

Direction memory in arc length: a path (the route, or the flight path with its spirals) is resampled every H_M metres of
arc length, the unit tangents t_i of the steps give, for each lag k of KS (in steps), the sum of t_i . t_{i+k} and the number
of pairs; for the route also the sum of |R_{i+k} - R_i|^2 (the MSD in arc length).
Velocity autocorrelation in time: the sum of v(t) . v(t + tau) at every lag of V_LAGS for the flight, route + clock and route
(1 s velocities) and, for the clock, of the speed dS/dt centred on the piece mean v = L / T; with sum |v|^2 of each.
"""

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from analyses.motion.decomposition import sums

H_M = 10.0  # m; why: plan, one step for routes and crests: the paths are resampled every 10 m of arc length
U_PER_DECADE = 15  # why: enough points to see the shape of C(u) and still average the noise of each lag
K_MAX = 40000  # steps (400 km); why: the longest route of the cache is 395 km
KS = np.unique(np.round(10 ** (np.arange(0, np.log10(K_MAX) * U_PER_DECADE + 1e-9) / U_PER_DECADE)).astype(int))
V_SHORT_S = 300  # s; why: 1 s lags up to 300 s resolve the period of a spiral turn (20 to 30 s)
V_LAGS = np.unique(np.r_[np.arange(1, V_SHORT_S + 1), sums.LAGS])  # the long lags are those of step 1
CLOCK_MIN_S = 3600  # s; why: the clocks kept for the model are those of the pieces that cover 1 h
VELOCITIES = ("flight", "route_clock", "route", "clock")  # the series of vel_num, in this order


def arc_resample(xy, s, step=H_M):
    """Points of the polyline xy (N, 2) with arc length s (N,) every `step` metres of arc length, from s = 0 on."""
    grid = np.arange(int(s[-1] // step) + 1) * step
    return np.column_stack([np.interp(grid, s, xy[:, c]) for c in (0, 1)])


def tangents(r):
    """Unit vectors of the steps of the points r (n, 2); a step of length 0 gives the zero vector."""
    d = np.diff(r, axis=0)
    n = np.hypot(d[:, 0], d[:, 1])
    return d / np.where(n > 0, n, 1.0)[:, None]


def lag_sums(a, ks, pair):
    """For each lag k of ks (the lags past the series give 0): the sum over i of pair(a[i], a[i + k]) and the number of pairs."""
    num = np.zeros(len(ks))
    for j, k in enumerate(ks):
        if k < len(a):
            num[j] = pair(a[:-k], a[k:])
    return num, np.maximum(len(a) - ks, 0)


def direction_sums(t, ks=KS):
    """Sums of t_i . t_{i+k} and pair counts, for the unit tangents t (n, 2)."""
    return lag_sums(t, ks, lambda x, y: np.einsum("ij,ij->", x, y))


def msd_sums(r, ks=KS):
    """Sums of |r_{i+k} - r_i|^2 and pair counts, for the points r (n, 2)."""
    return lag_sums(r, ks, lambda x, y: ((y - x) ** 2).sum())


def autocov(x, lags=V_LAGS):
    """The sum over t of x[t] . x[t + lag] for each lag (0 past the series), by FFT; x is (n,) or (n, d)."""
    x = np.asarray(x, float).reshape(len(x), -1)
    size = next_fast_len(2 * len(x))
    ac = irfft((np.abs(rfft(x, size, axis=0)) ** 2).sum(axis=1), size)
    out = np.zeros(len(lags))
    ok = lags < len(x)
    out[ok] = ac[lags[ok]]
    return out


def piece_sums(objects, v, keep_clock):
    """The sums of a piece: dir_num, dir_cnt (route, flight path; lags KS), msd_num (route), L_path, vel_num (VELOCITIES; lags
    V_LAGS), vel_ssq, and the 1 s speeds of the clock (float16) when keep_clock."""
    route, path, clock = objects["route_clock"], objects["flight"], objects["clock"]
    s_path = np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    r, p = arc_resample(route, clock), arc_resample(path, s_path)
    (num_r, cnt_r), (num_p, cnt_p) = direction_sums(tangents(r)), direction_sums(tangents(p))
    msd, _ = msd_sums(r)
    series = [np.diff(path, axis=0), np.diff(route, axis=0), np.diff(objects["route"], axis=0), np.diff(clock) - v]
    ac = np.array([autocov(x) for x in series])
    out = dict(dir_num=np.array([num_r, num_p]), dir_cnt=np.array([cnt_r, cnt_p]), msd_num=msd, L_path=s_path[-1],
               vel_num=ac, vel_ssq=np.array([(x * x).sum() for x in series]))
    if keep_clock:
        out["clock_speed"] = np.diff(clock).astype(np.float16)
    return out
