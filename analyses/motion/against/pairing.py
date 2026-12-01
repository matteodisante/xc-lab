"""The pairing of a route with the crest paths of its range, and the statistics of one route that the aggregation pools.

Each point of a route (every STEP_M of arc length) is paired with the nearest point of the crest paths: its signed horizontal distance
d (positive on the left of the direction of the crest path) and the path. A route gives a row of COLUMNS numbers:
  hist    counts of |d| on D_EDGES;
  hold    counts of the complete holds (below) on HOLD_EDGES;
  scalars the number of points, the number of points whose nearest path is at least LONG_PATH_M long, the length held in the first
          and last run (m);
  pull_n, pull_sum   per bin of PULL_EDGES of |d(s)|: the number of origins s and the sum of |d(s + PULL_DS_M)| - |d(s)|.
  head    per bin of PULL_EDGES of |d(s)|, counts of cos phi = -(|d(s + STEP_M)| - |d(s)|) / STEP_M on COS_EDGES: phi is the angle between
          the route and the direction to the nearest crest point (|d| changes by at most the step, so -1 <= cos phi <= 1).
  head_sum  per bin of PULL_EDGES of |d(s)|, the sum of cos phi.
A hold is a run of points with the same nearest path; a run shorter than HOLD_MIN_M is a switch that is ignored, it joins the run before.
The first and the last run end at the ends of the route, not at a switch: they are not holds.
"""

import numpy as np

from analyses.motion.against.crest_set import STEP_M
from analyses.motion.decomposition import selection

D_EDGES = np.unique(np.r_[0, 10 ** np.arange(1, 5.0001, 1 / 30), 250, 500, 1000])  # m; 30 bins per decade from 10 m to 100 km, and the thresholds read
HOLD_EDGES = 10 ** np.arange(2, 6.0001, 1 / 20)  # m; 20 bins per decade from 100 m to 1000 km
PULL_EDGES = np.array([0, 100, 200, 400, 700, 1000, 1500, 2000, 3000, 5000, np.inf])  # m; why: bins of |d| the pull is read on, finer near the crest where the origins are many; above 5 km a bin holds under 0.1% of them
COS_EDGES = np.linspace(-1, 1, 21)  # why: bins of 0.1, the size of the mean tilt the pull suggests (about 100 m per km)
PULL_DS_M = 1000.0  # m; why: the plan, the change of |d| over 1 km of route
HOLD_MIN_M = 200.0  # m; why: a switch of nearest path shorter than this is two paths of nearly equal distance, not a change of crest (a crest spline smooths below 100 m)
LONG_PATH_M = 32000.0  # m; why: the crests of at least 32 km of the earlier ridges study
MIN_MASK = selection.MIN_MASK
MAX_TRIES = 100  # why: a route that fits the mask in 1 try in 100 is a route that no random place suits; it gets no null
SUB = 10  # points; why: the fit to the mask is read every 100 m, the cells are 1 km
N_D, N_H, N_P, N_C = len(D_EDGES) - 1, len(HOLD_EDGES) - 1, len(PULL_EDGES) - 1, len(COS_EDGES) - 1
COLUMNS = N_D + N_H + 3 + 3 * N_P + N_P * N_C
SLICE = {"hist": slice(0, N_D), "hold": slice(N_D, N_D + N_H), "scalars": slice(N_D + N_H, N_D + N_H + 3),
         "pull_n": slice(N_D + N_H + 3, N_D + N_H + 3 + N_P), "pull_sum": slice(N_D + N_H + 3 + N_P, N_D + N_H + 3 + 2 * N_P),
         "head": slice(N_D + N_H + 3 + 2 * N_P, N_D + N_H + 3 + 2 * N_P + N_P * N_C), "head_sum": slice(COLUMNS - N_P, COLUMNS)}


def counts(x, edges):
    """The number of values of x in each bin of `edges` (the end bins hold what lies beyond)."""
    return np.bincount(np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2), minlength=len(edges) - 1)


def pair(crests, route):
    """(d, path): the signed distance of each point of `route` (n, 2) to the nearest point of the crest paths, and the path of that point."""
    dist, j = crests.tree.query(route)
    r = route - crests.xy[j]
    side = np.where(crests.tangent[j, 0] * r[:, 1] - crests.tangent[j, 1] * r[:, 0] < 0, -1.0, 1.0)
    return side * dist, crests.path[j]


def holds(path, min_points):
    """The lengths (in points) of the runs of equal values of `path`, a run shorter than `min_points` joining the run before it."""
    start = np.r_[0, np.flatnonzero(np.diff(path)) + 1]
    size, label = np.diff(np.r_[start, len(path)]), path[start]
    out_size, out_label = [size[0]], [label[0]]
    for s, p in zip(size[1:], label[1:]):
        if p == out_label[-1] or s < min_points:
            out_size[-1] += s
        else:
            out_size.append(s)
            out_label.append(p)
    return np.array(out_size)


def route_row(crests, route):
    """The COLUMNS numbers of a route (n, 2), a row of the pairing cache."""
    d, path = pair(crests, route)
    a, n = np.abs(d), len(d)
    k = round(PULL_DS_M / STEP_M)
    runs = holds(path, round(HOLD_MIN_M / STEP_M)) * STEP_M
    complete = runs[1:-1]
    held = runs[0] + runs[-1] if len(runs) > 1 else runs[0]
    which = np.digitize(a[:-k], PULL_EDGES) - 1 if n > k else np.zeros(0, int)
    cos = -np.diff(a) / STEP_M
    at = np.digitize(a[:-1], PULL_EDGES) - 1
    cell = at * N_C + np.clip(np.digitize(cos, COS_EDGES) - 1, 0, N_C - 1)
    return np.concatenate([
        counts(a, D_EDGES), counts(complete, HOLD_EDGES),
        [n, (crests.length[path] >= LONG_PATH_M).sum(), held],
        np.bincount(which, minlength=N_P), np.bincount(which, a[k:] - a[:-k], minlength=N_P),
        np.bincount(cell, minlength=N_P * N_C), np.bincount(at, cos, minlength=N_P)]).astype(np.float64)


class Mask:
    """A mountain mask (selection.load_masks: 1 km cells in Lambert-93) with its cells, to place a route at random."""

    def __init__(self, mask, left, top, cell):
        self.grid, self.cells = (mask, left, top, cell), np.argwhere(mask)

    def point(self, rng):
        """A point uniform in a uniformly chosen cell of the mask."""
        i, j = self.cells[rng.integers(len(self.cells))]
        _, left, top, cell = self.grid
        return np.array([left + (j + rng.random()) * cell, top - (i + rng.random()) * cell])

    def share(self, route):
        """The share of the length of the polyline `route` inside the mask."""
        return selection.route_share({"mask": self.grid}, route)["mask"]


def null_route(route, mask, rng):
    """The route turned by a random angle about its centroid and moved so that its centroid is a random point of the mask, or None if no
    place keeps MIN_MASK of it inside the mask in MAX_TRIES tries."""
    c, sub = route.mean(0), route[::SUB]
    for _ in range(MAX_TRIES):
        a = rng.random() * 2 * np.pi
        turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        centre = mask.point(rng)
        if mask.share((sub - c) @ turn + centre) >= MIN_MASK:
            return (route - c) @ turn + centre
    return None
