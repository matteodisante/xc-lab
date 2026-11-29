"""The gyration tensor of the stretches of a path, G_ij = <(x_i - xbar_i)(x_j - xbar_j)> over the points of a stretch, its eigenvalues
lambda_1 >= lambda_2 and their ratio, against the arc length s of the stretch (appendix "The gyration tensor").

A stretch of arc length s holds s / STEP_M + 1 points of a path resampled every STEP_M; the stretches of a path start every half stretch.
A path has, at each s, the median over its stretches of lambda_1, lambda_2 and lambda_2 / lambda_1; the estimate at s is the median of
these over the pieces (routes or crest paths) that enter s, with the weights of the draws of geometry.Draws, row 0 the data.
"""

import numpy as np
from numba import njit

from analyses.motion.crests import crest_geometry as cg

S_MIN_M = 200.0  # why: the plan, a stretch of 20 points; below it the ratio of two eigenvalues rests on a few points
PER_DECADE = 10  # scales per decade; why: enough points for the slopes of lambda_1 and lambda_2 over a decade
OVERLAP = 2  # a stretch starts every 1 / OVERLAP of its length; why: every point enters in two stretches, the median is steady
NAMES = ("l1", "l2", "ratio")


def steps(s_cap):
    """The stretches in steps of the path and their arc lengths (m): PER_DECADE per decade from S_MIN_M up to s_cap."""
    n = np.arange(0, 6 * PER_DECADE)
    m = np.unique(np.round(S_MIN_M / cg.cp.STEP_M * 10 ** (n / PER_DECADE)).astype(np.int64))
    m = m[m * cg.cp.STEP_M <= s_cap]
    return m, m * cg.cp.STEP_M


@njit(cache=True)
def per_path(xy, off, ms):
    """For each path (xy[off[i]:off[i + 1]]) and stretch of ms[j] steps, the median over the stretches of lambda_1, lambda_2 and
    lambda_2 / lambda_1: (paths, stretches, 3), NaN for a path shorter than the stretch."""
    P, S = len(off) - 1, len(ms)
    out = np.full((P, S, 3), np.nan)
    for p in range(P):
        n = off[p + 1] - off[p]
        for j in range(S):
            m = ms[j]
            if m >= n:
                continue
            stride = max(1, m // OVERLAP)
            nw = (n - 1 - m) // stride + 1
            l1, l2, r = np.empty(nw), np.empty(nw), np.empty(nw)
            for w in range(nw):
                a = off[p] + w * stride
                mx = my = 0.0
                for i in range(a, a + m + 1):
                    mx += xy[i, 0]
                    my += xy[i, 1]
                mx /= m + 1
                my /= m + 1
                gxx = gxy = gyy = 0.0
                for i in range(a, a + m + 1):
                    dx, dy = xy[i, 0] - mx, xy[i, 1] - my
                    gxx += dx * dx
                    gxy += dx * dy
                    gyy += dy * dy
                gxx, gxy, gyy = gxx / (m + 1), gxy / (m + 1), gyy / (m + 1)
                half, d = 0.5 * (gxx + gyy), np.sqrt(0.25 * (gxx - gyy) ** 2 + gxy * gxy)
                l1[w], l2[w] = half + d, max(half - d, 0.0)
                r[w] = l2[w] / l1[w] if l1[w] > 0 else np.nan
            out[p, j, 0], out[p, j, 1], out[p, j, 2] = np.median(l1), np.median(l2), np.nanmedian(r)
    return out


def weighted_median(v, draws, sel):
    """The weighted median of v (pieces,) over the pieces of sel (a boolean mask), for every draw: (rows,)."""
    v = v[sel]
    order = np.argsort(v)
    out = []
    for W in draws.chunks(np.flatnonzero(sel)):
        c = np.cumsum(W[:, order], axis=1)
        out.append(v[order][(c >= c[:, -1:] / 2).argmax(axis=1)])
    return np.concatenate(out)


def medians(values, ok, draws, n_keep):
    """{name: (rows, n_keep)} the weighted median over the pieces entering each of the first n_keep stretches (`ok` (pieces, S)) of
    the columns of `values` (pieces, S, 3)."""
    return {name: np.column_stack([weighted_median(values[:, j, k], draws, ok[:, j] & np.isfinite(values[:, j, k])) for j in range(n_keep)])
            for k, name in enumerate(NAMES)}


def slope(s, y, lo, hi):
    """The slope of log10 y against log10 s on lo <= s <= hi, for each row of y (rows, scales)."""
    return np.log10(y) @ cg.fit_weights(np.asarray(s, float), (s >= lo) & (s <= hi))
