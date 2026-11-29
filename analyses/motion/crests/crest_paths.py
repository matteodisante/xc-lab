"""Crest paths: the main-branch decomposition of the divide network, smoothed and resampled every STEP_M of arc length.

The selected segments of the whole network (d_d at least DD_MIN_M and HR at least HR_MIN_M, `select`) form a graph whose edges
are chains, the maximal runs of sides between two junctions or endpoints. A cycle is cut at its shortest chain (a maximum
spanning forest by length; the cut chains become paths of their own). In each tree the first path is the longest one, from
one end of the diameter to the other; every branch that hangs off a path becomes a path of its own, which starts at the
attachment node and follows, at each junction, the child with the greatest height (the longest distance to an endpoint
downstream), to an endpoint; and so on. Every chain is in exactly one path, and a path follows the trunk of its divide. A path
is split where it turns by more than TURN_DEG over DIRECTION_M, and the paths shorter than MIN_PATH_M after the smoothing are
dropped (`run_paths.py`). The smoothing spline of `curves.smooth_resample` minimises the
squared distance to the vertices plus LAMBDA times the integral of the squared second derivative, per coordinate against arc
length, with LAMBDA = (SMOOTH_M / 2 pi)^4: for the vertices every 25 m of a path its gain is 0.5 at a wavelength of about
225 m and 0.04 at 100 m. Paths are in Lambert-93 m.
"""

from types import SimpleNamespace

import numpy as np
from scipy.interpolate import make_smoothing_spline

from analyses.motion.crests import curves, divides, ridges

DD_MIN_M, HR_MIN_M = divides.DD_MIN_M, divides.HR_MIN_M  # the selection of segments
TURN_DEG = 135.0  # why: a path that turns back on itself over DIRECTION_M is two crests (a U-turn at a summit)
DIRECTION_M = 500.0  # why: the 25 m staircase of the cell sides turns every branch by tens of degrees over 100 m; 500 m is 20 sides
MIN_PATH_M = 2000.0  # why: shorter pieces are joins between trunks, not crests; the OSM scoring uses crests of at least 2 km
SMOOTH_M = curves.SMOOTH_M  # why: the old crest curves; the scale below which the shape is set by the grid
STEP_M = 10.0  # why: the plan, the same step as the routes


def paths_folder():
    """Cache folder of the crest paths, named by its constants after the network folder."""
    return divides.network_folder().with_name(f"{divides.network_folder().name}_dd{DD_MIN_M:g}_hr{HR_MIN_M:g}_mainbranch"
                                             f"_turn{TURN_DEG:g}-{DIRECTION_M:g}_min{MIN_PATH_M:g}_smooth{SMOOTH_M:g}_step{STEP_M:g}")


def corner_xy(v, w, x0, y0, cell=ridges.CELL):
    """Lambert-93 (x, y) of the corners v of a grid of width w whose cell (0, 0) has its centre at (x0, y0)."""
    v = np.asarray(v, np.int64)
    return np.c_[x0 - cell / 2 + cell * (v % (w + 1)), y0 + cell / 2 - cell * (v // (w + 1))]


def select(dd, hr):
    """The segments (arrays of d_d and median HR per segment) kept: d_d at least DD_MIN_M and HR at least HR_MIN_M."""
    return (dd >= DD_MIN_M) & (hr >= HR_MIN_M)


# --- the decomposition ----------------------------------------------------------------------------------------

def spanning(u, w, length, m):
    """Which edges (u, w) of a graph of m nodes are in a maximum spanning forest by length: the longest edges that close no
    cycle, so each cycle loses its shortest edge. A loop (u == w) and a parallel edge are never kept."""
    root = list(range(m))

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    keep, u, w = np.zeros(len(u), bool), u.tolist(), w.tolist()
    for k in np.argsort(-np.asarray(length), kind="stable"):
        a, b = find(u[k]), find(w[k])
        if a != b:
            root[a] = b
            keep[k] = True
    return keep


def main_branches(u, w, length, tree, m):
    """The paths of a forest, as lists of (edge, forward): the edges (u, w) of `tree` over m nodes. In each tree, rooted at one end
    of its diameter, a node continues its path along the child of greatest height (the longest distance down to a leaf); the
    other children start paths of their own."""
    adj = [[] for _ in range(m)]
    for k in np.flatnonzero(tree):
        adj[u[k]].append((w[k], k))
        adj[w[k]].append((u[k], k))
    far, par, via, height, heavy = [-1.0] * m, [-2] * m, [-1] * m, [0.0] * m, [-1] * m
    length, ends, paths = np.asarray(length, float).tolist(), (u.tolist(), w.tolist()), []
    for s in range(m):
        if far[s] >= 0 or not adj[s]:
            continue
        far[s], order = 0.0, [s]
        for x in order:  # the first sweep finds the node farthest from s: one end of the diameter
            for y, k in adj[x]:
                if far[y] < 0:
                    far[y] = far[x] + length[k]
                    order.append(y)
        a = max(order, key=far.__getitem__)
        par[a], order = -1, [a]
        for x in order:  # the second sweep roots the tree at a
            for y, k in adj[x]:
                if par[y] == -2:
                    par[y], via[y] = x, k
                    order.append(y)
        for x in reversed(order):
            if par[x] >= 0:
                v = height[x] + length[via[x]]
                if heavy[par[x]] < 0 or v > height[par[x]]:
                    height[par[x]], heavy[par[x]] = v, x
        for x in order[1:]:
            if par[x] == a or heavy[par[x]] != x:  # the root continues along its one branch, the others start a path
                path, cur, k = [(via[x], ends[0][via[x]] == par[x])], x, None
                while heavy[cur] >= 0:
                    nxt = heavy[cur]
                    path.append((via[nxt], ends[0][via[nxt]] == cur))
                    cur = nxt
                paths.append(path)
    return paths


def turn_points(p, stretch=DIRECTION_M, turn=TURN_DEG, cell=ridges.CELL):
    """Indices of the vertices of the path p (n, 2), spaced `cell` m, where it turns by more than `turn` degrees between the
    `stretch` m before and the `stretch` m after: one vertex, the sharpest, for each run of such vertices."""
    k = int(round(stretch / cell))
    if len(p) < 2 * k + 1:
        return []
    a, b = p[k:-k] - p[:-2 * k], p[2 * k:] - p[k:-k]
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (a * b).sum(1) / (np.hypot(*a.T) * np.hypot(*b.T))
    bad = np.flatnonzero(c < np.cos(np.radians(turn)))
    if not len(bad):
        return []
    runs = np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1)
    return [k + int(r[np.argmin(c[r])]) for r in runs]


def decompose(e, w, x0, y0):
    """The paths of the network with sides e (corner pairs of a grid of width w, cell (0, 0) centred at (x0, y0)): a Namespace with
    xy (Lambert-93 of the nodes), nodes (corner ids), inv (the two nodes of each side), vertices and offsets of the paths, the
    number of paths before the split at the turns, and the number of chains cut as cycle closers."""
    nodes, inv = np.unique(e, return_inverse=True)
    inv = inv.reshape(-1, 2)
    cv, off, lv, lo = curves.chains_of(inv[:, 0], inv[:, 1], len(nodes))
    ends = np.r_[cv[off[:-1]], cv[off[1:] - 1]].reshape(2, -1)  # the two end nodes of each chain
    ends_node, ends_new = np.unique(ends, return_inverse=True)
    u, v = ends_new.reshape(2, -1)
    length = np.diff(off) - 1
    tree = spanning(u, v, length, len(ends_node))
    xy = corner_xy(nodes, w, x0, y0)
    pieces = []  # node sequences before the split
    for path in main_branches(u, v, length, tree, len(ends_node)):
        parts = [cv[off[k]:off[k + 1]][:: 1 if fwd else -1] for k, fwd in path]
        pieces.append(np.concatenate([parts[0]] + [q[1:] for q in parts[1:]]))
    cut = np.flatnonzero(~tree)
    pieces += [cv[off[k]:off[k + 1]] for k in cut]
    loops = [lv[a:b] for a, b in zip(lo[:-1], lo[1:])]
    splits, out = 0, []
    for q in pieces:
        t = turn_points(xy[q])
        splits += len(t)
        bound = [0] + t + [len(q) - 1]
        out += [q[a:b + 1] for a, b in zip(bound[:-1], bound[1:])]
    out += loops
    return SimpleNamespace(nodes=nodes, inv=inv, xy=xy, vertices=np.concatenate(out), offsets=np.r_[0, np.cumsum([len(q) for q in out])],
                           paths_before_split=len(pieces) + len(loops), splits=splits, cycle_chains=len(cut), loops=len(loops), chains=len(length))


def spline_gain(wavelength, spacing=ridges.CELL, smooth_m=SMOOTH_M):
    """Gain of the smoothing spline on a sinusoid of the given wavelength (m) sampled every `spacing` m: the amplitude that
    survives, between 0 and 1."""
    t = np.arange(0.0, 200 * wavelength, spacing)
    y = np.sin(2 * np.pi * t / wavelength)
    f = make_smoothing_spline(t, y, lam=(smooth_m / (2 * np.pi)) ** 4)(t)
    return float(2 * np.mean(f * y))


def smooth(d):
    """The paths of `decompose` as smoothed polylines every STEP_M of arc length: a list of (n, 2) arrays."""
    return [curves.smooth_resample(d.xy[d.vertices[a:b]], STEP_M, SMOOTH_M) for a, b in zip(d.offsets[:-1], d.offsets[1:])]


def length(p):
    """Arc length of a path resampled every STEP_M: (n - 1) STEP_M."""
    return (len(p) - 1) * STEP_M


def opening(p):
    """Net displacement over arc length: 1 for a straight path, 0 for a closed one."""
    return float(np.hypot(*(p[-1] - p[0])) / length(p))
