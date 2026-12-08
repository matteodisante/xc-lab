"""Turn-back detector of a flight: coarse route of the cleaned fixes, angle between the chords of W metres before and after each point.

Pure functions, no I/O. A turn-back is a reversal of the direction of flight along the route (not the circles of a climb).
"""

import numba
import numpy as np

D0_M = 500.0  # m; why: removes the circles of the climbs (~100-200 m wide) while a leg of the route stays resolved
W_M = 3000.0  # m; why: above the detours (C drops to 0.8 within 300 m) and the drift of one climb, below a leg (tens of km)
THR_DEG = 120.0  # deg; why: a reversal, well above the 90 deg corners of a triangle
GRID_W = (1500.0, 3000.0, 6000.0)
GRID_THR = (90.0, 120.0, 150.0)
DT_S = 10.0  # s; time grid for first passages


@numba.njit(cache=True)
def _coarse(x, y, d0):
    keep = np.empty(len(x), np.int64)
    keep[0] = 0
    n, last, d2 = 1, 0, d0 * d0
    for i in range(1, len(x)):
        dx, dy = x[i] - x[last], y[i] - y[last]
        if dx * dx + dy * dy >= d2:
            keep[n] = i
            n += 1
            last = i
    return keep[:n]


def coarse(t, x, y, d0=D0_M):
    """Lagrangian coarse graining: the first fix, then each next fix at distance >= d0 from the last kept one. Indices of the kept fixes."""
    return _coarse(np.ascontiguousarray(x, float), np.ascontiguousarray(y, float), float(d0))


def arc(px, py):
    """Arc length s (m) at each point of a polyline."""
    return np.r_[0.0, np.cumsum(np.hypot(np.diff(px), np.diff(py)))]


def angles(px, py, W=W_M, s=None):
    """Signed turn angle (rad, positive to the left) at each point between the chord from the point at arc s - W to it and the chord from it
    to the point at arc s + W (nearest points of the polyline); NaN where a window leaves the polyline."""
    s = arc(px, py) if s is None else s
    n = len(px)
    out = np.full(n, np.nan)
    if n < 3 or s[-1] < 2 * W:
        return out
    ok = np.flatnonzero((s - W >= 0) & (s + W <= s[-1]))

    def nearest(target):
        j = np.clip(np.searchsorted(s, target), 1, n - 1)
        return np.where(target - s[j - 1] <= s[j] - target, j - 1, j)

    a, b = nearest(s[ok] - W), nearest(s[ok] + W)
    ax, ay = px[ok] - px[a], py[ok] - py[a]
    bx, by = px[b] - px[ok], py[b] - py[ok]
    out[ok] = np.arctan2(ax * by - ay * bx, ax * bx + ay * by)
    return out


def pick(ang, s, W=W_M, thr_deg=THR_DEG):
    """Turn-backs = local maxima of |angle| above thr, merged within W of arc length (the largest is kept). Indices, in order."""
    a = np.abs(np.nan_to_num(ang, nan=0.0))
    thr = np.deg2rad(thr_deg)
    left, right = np.r_[0.0, a[:-1]], np.r_[a[1:], 0.0]
    cand = np.flatnonzero((a > thr) & (a > left) & (a >= right))
    kept = []
    for i in cand[np.argsort(-a[cand], kind="stable")]:
        if all(abs(s[i] - s[j]) > W for j in kept):
            kept.append(i)
    return np.array(sorted(kept), int)


def turnbacks(px, py, W=W_M, thr_deg=THR_DEG):
    """Turn-backs of a coarse polyline: arc position s (m), signed angle (rad) and point index of each, in order."""
    s = arc(px, py)
    ang = angles(px, py, W, s)
    idx = pick(ang, s, W, thr_deg)
    return s[idx], ang[idx], idx


def grid_counts(px, py, grid_w=GRID_W, grid_thr=GRID_THR):
    """Number of turn-backs for every (W, thr) of the sensitivity grid, array (len(W), len(thr))."""
    s = arc(px, py)
    out = np.zeros((len(grid_w), len(grid_thr)), int)
    for i, W in enumerate(grid_w):
        ang = angles(px, py, W, s)
        for j, thr in enumerate(grid_thr):
            out[i, j] = len(pick(ang, s, W, thr))
    return out


def time_grid(t, x, y, dt=DT_S):
    """Positions every dt seconds from the first fix (linear interpolation): time since the first fix (s), x, y."""
    g = np.arange(0.0, t[-1] - t[0] + 1e-9, dt)
    return g, np.interp(g, t - t[0], x), np.interp(g, t - t[0], y)


# --- the declared course -------------------------------------------------------------------------------------------------------------
# Copied from branch motion-second-round, analyses/motion/model/course.py (best_course); lab rule: copy code freely.

def best_course(points, k):
    """The indices (k,) of the k turn points of the course of maximal length through the points (N, 2), in order, or None when N < k + 2.
    The start (0) and the end (N - 1) are fixed."""
    n = len(points)
    if k == 0 or n < k + 2:
        return None if k else np.zeros(0, int)
    D = np.hypot(points[:, None, 0] - points[None, :, 0], points[:, None, 1] - points[None, :, 1])
    F, back, upper = D[0].copy(), [], np.tril(np.ones((n, n), bool))  # upper: the previous point i' is not before i
    F[0] = -np.inf
    for _ in range(k - 1):
        M = np.where(upper, -np.inf, F[:, None] + D)
        arg = M.argmax(0)
        F = M[arg, np.arange(n)]
        back.append(arg)
    total = F + D[:, -1]
    total[-1] = -np.inf
    i = int(np.argmax(total))
    idx = [i]
    for arg in back[::-1]:
        i = int(arg[i])
        idx.append(i)
    return np.array(idx[::-1])


def near_course(tb_s, s, course_idx, W=W_M):
    """For each turn-back (arc position tb_s) whether a turn point of the course (indices into the polyline of arc s) lies within W of it."""
    if course_idx is None or len(course_idx) == 0:
        return np.zeros(len(tb_s), bool)
    d = np.abs(np.asarray(tb_s)[:, None] - s[np.asarray(course_idx)][None, :])
    return (d <= W).any(1)
