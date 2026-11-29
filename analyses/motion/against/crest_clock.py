"""The object crest + clock: X_c(t) = P(S(t)), the clock S(t) of a piece (decomposition/objects.py) applied to a crest path P of the same
range that is at least as long as the route of the piece, L = S(T).

A draw is a path chosen uniformly among the paths of at least L, a start a uniform on [0, length - L], and a direction: the piece
runs over P(a + S(t)), or over P(a + L - S(t)) against the direction of the path.
"""

import numpy as np

from analyses.motion.against.crest_set import STEP_M

DRAWS = 20  # why: the plan, 20 draws of (path, start, direction) per piece


def draw(crests, length, rng, n=DRAWS):
    """n draws (path, start, forward) for a route of `length` m, or None if no path is that long. Path uniform among those of at least
    `length` (so a 600 km trunk weighs as a 3 km path), start uniform where the remaining length is at least `length`."""
    paths = crests.at_least(length)
    if not len(paths):
        return None
    path = paths[rng.integers(len(paths), size=n)]
    return path, rng.random(n) * (crests.length[path] - length), rng.random(n) < 0.5


def along(crests, path, u):
    """Points of the paths `path` (n,) at the arc lengths u (n, T), linear between the points of the path."""
    k = np.clip(np.floor(u / STEP_M).astype(np.int64), 0, (crests.off[path + 1] - crests.off[path] - 2)[:, None])
    f = (u / STEP_M - k)[..., None]
    i = crests.off[path][:, None] + k
    return crests.xy[i] * (1 - f) + crests.xy[i + 1] * f


def crest_clock(crests, clock, rng, n=DRAWS):
    """(n, T + 1, 2) positions of the clock S(t) (`clock`, (T + 1,), m) on n draws of a crest path, or None if no path is as long as
    the route."""
    length = clock[-1]
    got = draw(crests, length, rng, n)
    if got is None:
        return None
    path, start, forward = got
    return along(crests, path, start[:, None] + np.where(forward[:, None], clock, length - clock))
