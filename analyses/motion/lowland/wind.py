"""Two independent wind estimates from one paraglider track (lowland plan, step 7). Pure functions on a 1 s grid, positions in metres.

1. Climb drift: in a climb the air-relative displacement over whole 360 degree turns is ~0, so the wind is the ground
   displacement over the longest stretch of whole turns divided by its duration (`climb_wind`).
2. Glide circle: in glides the ground velocity is v_a (cos th, sin th) + W, a circle of centre W and radius v_a in the
   velocity plane. 1 s velocities are averaged over 10 s blocks (`glide_blocks`) and a circle is fitted to the blocks of a
   60 min window (`circle_fit`); the window is kept only if its headings span enough directions (`window_glide`).
3. Agreement (`agreement`): per flight and window, the vector mean of the climb winds against the glide estimate.
"""

import numpy as np

TWO_PI = 2 * np.pi
HEAD_HALF_S = 3  # heading of second i: displacement from i - 3 to i + 3
MIN_DISP_M = 3.0  # below 0.5 m/s over that interval the heading is not defined
MIN_CLIMB_S = 60
MAX_WIND = 25.0  # m/s, a climb estimate above this is a track error, not a wind
BLOCK_S = 10
WINDOW_S = 3600
MIN_BLOCKS = 20
MAX_RESULTANT = 0.8
VA_RANGE = (8.0, 14.0)  # m/s, the airspeed of a paraglider: a check on the circle fit
MIN_WIND_FOR_ANGLE = 2.0


# ---- climb drift ----

def headings(pos):
    """(index of the second, heading rad) where the heading is defined; the displacement spans +-HEAD_HALF_S seconds."""
    k = HEAD_HALF_S
    if len(pos) <= 2 * k:
        return np.zeros(0, int), np.zeros(0)
    d = pos[2 * k:] - pos[:-2 * k]
    ok = np.hypot(d[:, 0], d[:, 1]) >= MIN_DISP_M
    idx = np.arange(k, len(pos) - k)
    return idx[ok], np.arctan2(d[ok, 1], d[ok, 0])


def at(pos, t):
    """Position at fractional index t (linear)."""
    i = int(np.clip(np.floor(t), 0, len(pos) - 2))
    f = t - i
    return pos[i] * (1 - f) + pos[i + 1] * f


def whole_turns(idx, phi):
    """The longest stretch with a whole number k >= 1 of full turns, from the unwrapped heading phi at the (consecutive)
    seconds idx: (t_start, t_end, k) in index units, or None. The end is the last time the heading has changed by exactly
    360 k degrees (linear interpolation between seconds)."""
    n = len(phi)
    best = None
    for i in range(n - 1):
        for s in (1.0, -1.0):
            d = s * (phi[i:] - phi[i])
            for k in range(1, int(d.max() // TWO_PI) + 1):
                level = TWO_PI * k
                up = np.flatnonzero((d[:-1] < level) & (d[1:] >= level))
                if not len(up):
                    continue
                j = up[-1]
                t_end = idx[i + j] + (level - d[j]) / (d[j + 1] - d[j]) * (idx[i + j + 1] - idx[i + j])
                dur = t_end - idx[i]
                if best is None or dur > best[1] - best[0]:
                    best = (float(idx[i]), float(t_end), k)
    return best


def climb_wind(pos):
    """Wind from one climb (positions (N, 2) on a 1 s grid, N >= MIN_CLIMB_S): dict(wx, wy, dur, k, t_mid) with t_mid in index
    units, or None if the climb has no whole turn or the estimate is above MAX_WIND. Heading gaps (no heading) cut the climb."""
    if len(pos) < MIN_CLIMB_S:
        return None
    idx, h = headings(pos)
    if len(idx) < 2:
        return None
    cut = np.flatnonzero(np.diff(idx) != 1) + 1
    best = None
    for part in np.split(np.arange(len(idx)), cut):
        if len(part) < 2:
            continue
        got = whole_turns(idx[part], np.unwrap(h[part]))
        if got and (best is None or got[1] - got[0] > best[1] - best[0]):
            best = got
    if best is None:
        return None
    a, b, k = best
    w = (at(pos, b) - at(pos, a)) / (b - a)
    if np.hypot(*w) > MAX_WIND:
        return None
    return dict(wx=float(w[0]), wy=float(w[1]), dur=float(b - a), k=int(k), t_mid=float((a + b) / 2))


def climb_runs(st, min_len=MIN_CLIMB_S):
    """Index ranges (start, stop) of the runs of state 2 (climb) at least min_len seconds long."""
    on = np.concatenate([[0], (st == 2).astype(int), [0]])
    d = np.diff(on)
    return [(a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= min_len]


# ---- glide circle ----

def glide_blocks(pos, st, grid):
    """10 s blocks inside the glide runs (state 0): arrays (t_mid, vx, vy), the mean ground velocity of each block."""
    t, vx, vy = [], [], []
    on = np.concatenate([[0], (st == 0).astype(int), [0]])
    d = np.diff(on)
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        for r in range(a, b - BLOCK_S + 1, BLOCK_S):
            if r + BLOCK_S >= len(pos):
                break
            v = (pos[r + BLOCK_S] - pos[r]) / BLOCK_S
            t.append(grid[r] + BLOCK_S / 2)
            vx.append(v[0])
            vy.append(v[1])
    return np.array(t), np.array(vx), np.array(vy)


def circle_fit(vx, vy, steps=8):
    """Circle through the points (vx, vy): Kasa algebraic fit, then Gauss-Newton on the geometric residual.
    Returns (cx, cy, r) or None."""
    x, y = np.asarray(vx, float), np.asarray(vy, float)
    if len(x) < 3:
        return None
    mx, my = x.mean(), y.mean()
    u, v = x - mx, y - my
    A = np.column_stack([u, v, np.ones_like(u)])
    try:
        sol = np.linalg.lstsq(A, -(u * u + v * v), rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    a, b = -sol[0] / 2, -sol[1] / 2
    r2 = a * a + b * b - sol[2]
    if not np.isfinite(r2) or r2 <= 0:
        return None
    r = np.sqrt(r2)
    for _ in range(steps):
        dx, dy = u - a, v - b
        d = np.hypot(dx, dy)
        if (d < 1e-9).any():
            break
        J = np.column_stack([-dx / d, -dy / d, -np.ones_like(d)])
        step = np.linalg.lstsq(J, -(d - r), rcond=None)[0]
        a, b, r = a + step[0], b + step[1], r + step[2]
        if np.abs(step).max() < 1e-6:
            break
    if not (np.isfinite([a, b, r]).all() and r > 0):
        return None
    return float(a + mx), float(b + my), float(r)


def resultant(vx, vy):
    """Mean resultant length of the heading unit vectors of the velocities (1: all alike, 0: spread evenly)."""
    n = np.hypot(vx, vy)
    ok = n > 0
    if not ok.any():
        return 1.0
    return float(np.hypot((vx[ok] / n[ok]).mean(), (vy[ok] / n[ok]).mean()))


def window_glide(vx, vy):
    """Glide estimate of one window from its blocks: dict(wx, wy, va, R, n, va_ok) or None when there are fewer than
    MIN_BLOCKS blocks, the headings are too alike (resultant length above MAX_RESULTANT) or the fit fails."""
    if len(vx) < MIN_BLOCKS:
        return None
    R = resultant(vx, vy)
    if R > MAX_RESULTANT:
        return None
    fit = circle_fit(vx, vy)
    if fit is None:
        return None
    cx, cy, r = fit
    return dict(wx=cx, wy=cy, va=r, R=R, n=int(len(vx)), va_ok=bool(VA_RANGE[0] <= r <= VA_RANGE[1]))


# ---- one flight ----

def flight_estimates(pieces):
    """`pieces`: list of (grid, pos, st) of one flight (grid in seconds from the first fix). Returns (climbs, windows):
    climbs: list of dict(t_mid, wx, wy, dur, k); windows: dict window index -> dict(glide=window_glide result or None,
    climbs=list of the climbs of that window)."""
    climbs, blocks = [], [[], [], []]
    for grid, pos, st in pieces:
        for a, b in climb_runs(st):
            c = climb_wind(pos[a:b])
            if c:
                c["t_mid"] = float(grid[a] + c["t_mid"])
                climbs.append(c)
        t, vx, vy = glide_blocks(pos, st, grid)
        for lst, arr in zip(blocks, (t, vx, vy)):
            lst.append(arr)
    t, vx, vy = (np.concatenate(b) if b else np.zeros(0) for b in blocks)
    win = {}
    for w in np.unique((t // WINDOW_S).astype(int)) if len(t) else []:
        m = (t // WINDOW_S) == w
        win[int(w)] = dict(glide=window_glide(vx[m], vy[m]), climbs=[])
    for c in climbs:
        w = int(c["t_mid"] // WINDOW_S)
        win.setdefault(w, dict(glide=None, climbs=[]))["climbs"].append(c)
    return climbs, win


# ---- agreement ----

def angle_deg(ax, ay, bx, by):
    """Unsigned angle between two vectors, degrees."""
    return np.degrees(np.abs(np.arctan2(ax * by - ay * bx, ax * bx + ay * by)))


def agreement(cx, cy, gx, gy):
    """Agreement of paired climb (cx, cy) and glide (gx, gy) estimates (equal-length arrays): median |dW|, median |W_climb|,
    median |dW| / |W_climb|, median angle where both |W| >= MIN_WIND_FOR_ANGLE, correlation of the east and north components."""
    cx, cy, gx, gy = (np.asarray(a, float) for a in (cx, cy, gx, gy))
    n = len(cx)
    if n == 0:
        return dict(n=0)
    dw = np.hypot(cx - gx, cy - gy)
    wc = np.hypot(cx, cy)
    big = (wc >= MIN_WIND_FOR_ANGLE) & (np.hypot(gx, gy) >= MIN_WIND_FOR_ANGLE)
    out = dict(n=int(n), median_dw=float(np.median(dw)), median_wclimb=float(np.median(wc)),
               median_ratio=float(np.median(dw[wc > 0] / wc[wc > 0])) if (wc > 0).any() else None,
               n_angle=int(big.sum()), median_angle=float(np.median(angle_deg(cx[big], cy[big], gx[big], gy[big]))) if big.any() else None)
    for name, a, b in (("east", cx, gx), ("north", cy, gy)):
        out[f"corr_{name}"] = float(np.corrcoef(a, b)[0, 1]) if n >= 3 and a.std() > 0 and b.std() > 0 else None
    return out
