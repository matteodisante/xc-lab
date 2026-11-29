"""The crest paths of one range as a flat set: the points of every path one after the other (Lambert-93 m, one every
STEP_M of arc length), the length of each path, and, on demand, the path of each point, its unit tangent and a KD-tree.
"""

from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree

from analyses.motion.crests import crest_paths as cp

STEP_M = cp.STEP_M


class Crests:
    """`xy` (N, 2) points, `off` start of each path in them (one more at the end), `length` (m), `by_length` the paths from the
    shortest to the longest; `path` (N,) the path of each point, `tangent` (N, 2) the unit direction of the path at each point
    (central difference, one-sided at the ends), `tree` a KD-tree on the points."""

    def __init__(self, region, folder=None):
        z = np.load((folder or cp.paths_folder()) / f"paths_{region}.npz")
        self.xy = z["xy"].astype(np.float64) + z["origin"]
        self.off, self.length = z["off"], z["length"]
        self.by_length = np.argsort(self.length, kind="stable")
        self._sorted = self.length[self.by_length]

    @cached_property
    def path(self):
        return np.repeat(np.arange(len(self.length), dtype=np.int32), np.diff(self.off))

    @cached_property
    def tangent(self):
        i = np.arange(len(self.xy))
        t = self.xy[np.minimum(i + 1, self.off[self.path + 1] - 1)] - self.xy[np.maximum(i - 1, self.off[self.path])]
        return (t / np.hypot(t[:, 0], t[:, 1])[:, None]).astype(np.float32)

    @cached_property
    def tree(self):
        return cKDTree(self.xy)

    def at_least(self, length):
        """The paths of at least `length` m."""
        return self.by_length[np.searchsorted(self._sorted, length, side="left"):]
