"""The declared course of a flight on its route: the turn points that maximise the distance flown from the start through them to the end.

A flight is its pieces in time order; the route of a piece is its route + clock polyline (objects.py) with the arc length `clock`. The
routes are resampled every STEP_M metres of arc length (the end of each piece included) and joined in one list of points; a turn point is
one of them, so its position is known to STEP_M / 2. With K turn points the course is the choice of K points, in order, that maximises
|start - TP1| + |TP1 - TP2| + ... + |TPK - end| (dynamic programming, K N^2), the start and the end being the first and the last point.
"""

import numpy as np

from analyses.motion.model import corr

STEP_M = 500.0  # m; why: a turn point is a point of the route, 500 m is below the precision of a declared point and keeps N^2 small
WINDOW_M = 2000.0  # m; why: the mean direction of a leg near a turn point is the chord over this length, long enough to leave the thermal turns of a piece


def flight_points(routes, step=STEP_M):
    """The joined points of the routes [(xy, clock)] of a flight, in order: points (N, 2), the piece of each point, its arc length in
    the piece, its arc length S along the joined routes (a gap between pieces adds 0), and the total length."""
    pts, piece, arc, S, offset = [], [], [], [], 0.0
    for j, (xy, clock) in enumerate(routes):
        r = corr.arc_resample(xy, clock, step)
        s = np.arange(len(r)) * step
        if clock[-1] - s[-1] > 1e-6:
            r, s = np.vstack([r, [np.interp(clock[-1], clock, xy[:, c]) for c in (0, 1)]]), np.r_[s, clock[-1]]
        pts.append(r)
        piece.append(np.full(len(r), j))
        arc.append(s)
        S.append(offset + s)
        offset += clock[-1]
    return np.vstack(pts), np.concatenate(piece), np.concatenate(arc), np.concatenate(S), offset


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


def course_length(points, idx):
    """Length of start -> turn points -> end."""
    p = points[np.r_[0, idx, len(points) - 1]]
    return float(np.hypot(*np.diff(p, axis=0).T).sum())


def turn_angles(points, idx, step=STEP_M, window=WINDOW_M):
    """The signed turn angle (rad, in (-pi, pi], positive to the left) at each turn point between the chord of the last `window` metres
    before it and that of the first `window` after it; NaN where a window leaves the points."""
    w = int(round(window / step))
    out = np.full(len(idx), np.nan)
    for j, i in enumerate(idx):
        if i >= w and i + w <= len(points) - 1:
            a, b = points[i] - points[i - w], points[i + w] - points[i]
            out[j] = np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)
    return out


def leg_fractions(S, idx, total):
    """The lengths of the K + 1 legs (start -> TP1 -> ... -> end) along the routes, as fractions of the total length."""
    return np.diff(np.r_[0.0, S[idx], total]) / total


def segment_sums(xy, clock, cuts, min_m):
    """The direction sums of the stretches of a piece route between its cuts (arc lengths of turn points). The route is resampled every
    corr.H_M metres; a stretch of at least `min_m` metres gives (L, dir_num, dir_cnt, msd_num) as the per-piece sums of corr.py (the second
    row of the direction sums, the flight path, is 0). A cut closer than one step to the start or the end of the piece changes nothing."""
    r = corr.arc_resample(xy, clock)
    t = corr.tangents(r)
    edges = np.unique(np.r_[0, np.round(np.asarray(cuts, float) / corr.H_M).astype(int), len(t)])
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        if (b - a) * corr.H_M < min_m:
            continue
        num, cnt = corr.direction_sums(t[a:b])
        msd, _ = corr.msd_sums(r[a:b + 1])
        out.append(dict(L=(b - a) * corr.H_M, dir_num=np.array([num, np.zeros_like(num)]), dir_cnt=np.array([cnt, np.zeros_like(cnt)]), msd_num=msd))
    return out
