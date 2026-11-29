"""Geometry in arc length of the routes against the crest paths: alpha*(s) and the direction memory C(u), and the share of the
bend that the crests explain, (1 - alpha*_crest) / (1 - alpha*_route).

A piece (a route, or a crest path) is a set of per-lag columns (`columns`): the sums of the chained MSD* of aggregate.py and of the mean
of t_i . t_(i+k). The draws weight the pieces (`Draws`): routes by the pilot x block counts of twoway.py (3 x N_BOOT rows), crest
paths by resampling with replacement (N_BOOT rows). Every estimate is then a weighted sum of the columns, one row per draw, row 0 the data.
The share is made draw by draw: the draw i of the routes with the draw i mod N_BOOT of the crests, so that the stacked draws carry the
variance of both (twoway.variance).
"""

import numpy as np

from analyses.motion.crests import crest_geometry as cg
from analyses.motion.decomposition import twoway

N_BOOT = cg.N_BOOT
MIN_ENTER = cg.MIN_PATHS  # pieces a lag must keep; why: as the decomposition, 100 flights (routes) or paths (crests)
SHARE_AT_M = (1000.0, 3000.0, 10000.0)  # scales of the share explained in the macros; why: the plan, 1, 3 and 10 km


class Draws:
    """The weights of the pieces in each draw: row 0 the data (all ones), then the draws. `counts` (draws, cells) the times each cell is drawn,
    `cell` the cell of each piece; `stacked`: the rows are the three one-way bootstraps of twoway.py."""

    def __init__(self, counts, cell, stacked):
        self.counts, self.cell, self.stacked = counts, np.asarray(cell), stacked

    def chunks(self, sel=slice(None)):
        """The weights (rows, pieces of sel) in chunks of rows, row 0 first."""
        c = self.cell[sel]
        yield np.ones((1, len(c)))
        for a in range(0, len(self.counts), twoway.CHUNK):
            yield self.counts[a:a + twoway.CHUNK][:, c].astype(float)

    def sums(self, X, sel=slice(None)):
        """The weighted sums of the rows of X (pieces, columns) over the pieces of sel: (rows, columns)."""
        return np.vstack([W @ X[sel] for W in self.chunks(sel)])

    def quote(self, x):
        """Row 0 of x with its 90% band from the other rows: {"value", "band": [lo, hi]}."""
        return twoway.quote(x) if self.stacked else cg.band(x)


def crest_draws(n, seed=cg.SEED):
    """The draws of n crest paths: each path its own cell."""
    return Draws(twoway.draw(n, np.random.default_rng(seed), N_BOOT), np.arange(n), False)


def route_draws(cell, pilot, block, seed=twoway.SEED):
    """The draws of the routes by pilot x block: `cell` the cell of each piece, `pilot`, `block` those of each cell."""
    return Draws(twoway.counts(pilot, block, np.random.default_rng(seed), N_BOOT), cell, True)


def columns(msd, cos, ok):
    """(pieces, 4K): per piece F and N0 (its MSD at the first lag and 1), the MSD at lag k (A) and k + 1 (B) on the lags k + 1 it enters,
    and its mean of t_i . t_(i+k) and 1 (Cn, Cd) on the lags it enters. `msd`, `cos` (pieces, K), `ok` (pieces, K) the lags it enters."""
    m, c = np.where(ok, msd, 0.0), np.where(ok, cos, 0.0)
    return np.hstack([m[:, :1], ok[:, :1], m[:, :-1] * ok[:, 1:], m[:, 1:] * ok[:, 1:], c, ok]).astype(float)


def estimates(R, s, n_keep):
    """alpha*(s) and C(u) of the sums R (rows, 4K) of `columns` at the lags s (m), on the first n_keep lags: (rows, n_keep) each."""
    K = len(s)
    F, N0, A, B, Cn, Cd = R[:, 0], R[:, 1], R[:, 2:K + 1], R[:, K + 1:2 * K], R[:, 2 * K:3 * K], R[:, 3 * K:]
    with np.errstate(divide="ignore", invalid="ignore"):
        log_msd = np.cumsum(np.column_stack([np.log10(F / N0), np.log10(B / A)]), axis=1)[:, :n_keep]
        return 0.5 * log_msd @ cg.local_weights(s[:n_keep]).T, (Cn / Cd)[:, :n_keep]


def n_keep(enter):
    """Lags kept: those up to the first that fewer than MIN_ENTER pieces (or flights) enter; `enter` the number entering each lag."""
    enter = np.asarray(enter)
    return len(enter) if (enter >= MIN_ENTER).all() else int(np.argmin(enter >= MIN_ENTER))


def flights_entering(flight, ok):
    """The number of different flights among the pieces that enter each lag: `flight` (pieces,), `ok` (pieces, K)."""
    return np.array([np.unique(flight[ok[:, j]]).size for j in range(ok.shape[1])])


def share(alpha_crest, alpha_route):
    """Stacked draws of (1 - alpha*_crest) / (1 - alpha*_route): the route draw i with the crest draw i mod N_BOOT; row 0 the data."""
    pair = np.r_[0, 1 + np.arange(len(alpha_route) - 1) % N_BOOT]
    with np.errstate(divide="ignore", invalid="ignore"):
        return (1 - alpha_crest[pair]) / (1 - alpha_route)
